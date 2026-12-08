# Usage: python3 scripts/qwen4/pin_micro_vision.py <out dir>
# Needs transformers 5.26.0, torch, and the image processor's own backend (torchvision and Pillow); CPU is enough, the run
# takes seconds. decoder/testdata/qwen4_moe-vl-tiny holds what it writes: config.json, generation_config.json,
# preprocessor_config.json, model.safetensors, image.png, image_large.png and golden.json.gz.
#
# Builds a random-initialized micro Qwen4MoeForConditionalGeneration: the text model is pin_micro.py's (QSA on two layers
# with a three-block index budget, the 4-stream hyper-connections, the n-gram PLE on decoder layer 2) and the vision tower
# is a two-block qwen4_moe_vision (hidden 32, two heads, patch 16, a 2x2 merge to the text width, a 4x4 learned position
# grid). Weights are stored bf16 and run in float32, every parameter redrawn after init (see pin_micro.py for why).
#
# image.png is 128x96 and grid-aligned, so the processor's resize is the identity and pixel_values are exact; image_large.png
# is 300x200 and over the pixel budget, so it checks the resize. The prompt is 10 text tokens, <|vision_start|>, 12 image
# pads (an 8x6 patch grid merged to 4x3), <|vision_end|> and 18 text tokens with one EOS in them: 42 tokens, so the indexer
# chooses, a compression group straddles each edge of the image block, and text after the image runs at a rope position 8
# below its index.
#
# The golden:
#   pixel_values, grid_thw               the processor's output for image.png (torchvision backend, the checkpoint's own)
#   large_pixel_values, large_grid_thw   the same for image_large.png; large_pixel_values_pil is the Pillow backend's
#   vision_hidden[k][...]                the tower's last block output (before the merger) at patch rows vision_rows[k]
#   image_features[r][...]               the merger's output, one row per image token
#   position_ids[c][t], rope_delta       get_rope_index's m-RoPE (t, h, w) per token and the decode offset
#   logits[t][v]                         full-sequence logits of the prompt
#   layers[l]["collapsed"][k][...]       decoder layer l's output averaged over the streams, at positions[k]
#   indexer[q]                           per QSA layer: blocks[t] and tail[t], as in pin_micro.py
#   continuation, continuation_logits    8 greedy tokens from transformers' own cached decode, and the logits each came from
#   cached_max_abs_diff                  that cached decode against one uncached forward over prompt + continuation
import gzip, json, math, os, struct, sys

import numpy as np
import torch
import transformers
from PIL import Image
from transformers import AutoImageProcessor, Qwen4MoeConfig, Qwen4MoeForConditionalGeneration
from transformers.models.qwen4_moe import modeling_qwen4_moe as M

assert transformers.__version__.startswith("5.26."), transformers.__version__
torch.manual_seed(4321)
out_dir = sys.argv[1]
os.makedirs(out_dir, exist_ok=True)

VOCAB, EOS, HIDDEN, HC = 256, 255, 64, 4
VS, VE, IMG, VID = 248, 249, 250, 251
text_cfg = dict(
    vocab_size=VOCAB, hidden_size=HIDDEN, num_hidden_layers=8,
    layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 2,
    num_attention_heads=4, num_key_value_heads=2, head_dim=32,
    rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25,
                     "mrope_section": [2, 1, 1], "mrope_interleaved": True},
    linear_conv_kernel_dim=4, linear_key_head_dim=16, linear_value_head_dim=16,
    linear_num_key_heads=2, linear_num_value_heads=4, output_gate_type="sigmoid",
    num_experts=4, num_experts_per_tok=2, moe_intermediate_size=16, shared_expert_intermediate_size=16,
    hc_count=HC, hc_lowrank=8,
    ple_layer_ids=[2], ple_embed_dim=HIDDEN, ple_conv_kernel_size=4, ngram_size=3, heads_per_ngram=2,
    ngram_vocab_size_base=300, make_ngram_vocab_size_divisible_by=64, split_ngram_parts=2, seed=1234,
    indexer_n_heads=4, indexer_kv_heads=1, indexer_head_dim=16, indexer_budget=12, indexer_compress_ratio=4,
    max_position_embeddings=512, rms_norm_eps=1e-6, tie_word_embeddings=False,
    eos_token_id=EOS, bos_token_id=None, pad_token_id=None,
)
vision_cfg = dict(
    depth=2, hidden_size=32, hidden_act="gelu_pytorch_tanh", intermediate_size=48, num_heads=2, in_channels=3,
    patch_size=16, spatial_merge_size=2, temporal_patch_size=2, out_hidden_size=HIDDEN, num_position_embeddings=16,
    deepstack_visual_indexes=[],
)
cfg = Qwen4MoeConfig(text_config=text_cfg, vision_config=vision_cfg, image_token_id=IMG, video_token_id=VID,
                     vision_start_token_id=VS, vision_end_token_id=VE, tie_word_embeddings=False)
cfg._attn_implementation = "eager"
cfg.text_config._attn_implementation = "eager"
cfg.vision_config._attn_implementation = "eager"
model = Qwen4MoeForConditionalGeneration(cfg).float().eval()

g = torch.Generator().manual_seed(77)
with torch.no_grad():
    for name, p in model.named_parameters():
        if ".visual." in name or name.startswith("visual."):
            if name.endswith("norm1.weight") or name.endswith("norm2.weight") or name.endswith("norm.weight"):
                p.copy_(1.0 + 0.2 * torch.randn(p.shape, generator=g))  # LayerNorm multiplies by w
            elif name.endswith(".bias"):
                p.copy_(0.1 * torch.randn(p.shape, generator=g))
            elif name.endswith("pos_embed.weight"):
                p.copy_(0.5 * torch.randn(p.shape, generator=g))
            else:
                fan = p[0].numel()
                p.copy_(torch.randn(p.shape, generator=g) / math.sqrt(fan))
        elif name.endswith("A_log"):
            p.copy_(torch.empty(p.shape).uniform_(0.5, 4.0, generator=g).log())
        elif name.endswith("dt_bias"):
            p.copy_(1.0 + 0.3 * torch.randn(p.shape, generator=g))
        elif name.endswith("linear_attn.norm.weight"):  # RMSNormGated multiplies by w itself
            p.copy_(1.0 + 0.2 * torch.randn(p.shape, generator=g))
        elif "norm" in name:  # every other text norm is Qwen4MoeTextRMSNorm, which multiplies by (1 + w)
            p.copy_(0.2 * torch.randn(p.shape, generator=g))
        elif name.endswith("embed_tokens.weight") or "ngram_embedding" in name:
            p.copy_(torch.randn(p.shape, generator=g))
        elif "conv1d" in name:
            p.copy_(0.4 * torch.randn(p.shape, generator=g))
        else:
            fan = p.shape[-1]
            p.copy_(torch.randn(p.shape, generator=g) / math.sqrt(fan))
        p.copy_(p.bfloat16().float())

# The checkpoint's preprocessor_config.json with a budget small enough for a micro image.
pp_cfg = {
    "size": {"longest_edge": 16384, "shortest_edge": 4096},
    "patch_size": 16, "temporal_patch_size": 2, "merge_size": 2,
    "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
    "image_processor_type": "Qwen2VLImageProcessorFast",
}
with open(os.path.join(out_dir, "preprocessor_config.json"), "w") as f:
    json.dump(pp_cfg, f, indent=2)
    f.write("\n")


def make_image(w, h, seed):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    base = np.stack([(xx * 255 // max(w - 1, 1)), (yy * 255 // max(h - 1, 1)), ((xx + yy) * 7) % 256], -1)
    noise = rng.integers(-40, 41, size=base.shape)
    return Image.fromarray(np.clip(base + noise, 0, 255).astype(np.uint8), "RGB")


img = make_image(128, 96, 5)
img_large = make_image(300, 200, 6)
img.save(os.path.join(out_dir, "image.png"))
img_large.save(os.path.join(out_dir, "image_large.png"))
proc = AutoImageProcessor.from_pretrained(out_dir)
print("image processor:", type(proc).__name__)
pv_out = proc(images=[img], return_tensors="pt")
pixel_values, grid_thw = pv_out["pixel_values"].float(), pv_out["image_grid_thw"]
assert grid_thw.tolist() == [[1, 6, 8]], grid_thw.tolist()
large = proc(images=[img_large], return_tensors="pt")
pil_cls = getattr(transformers, "Qwen2VLImageProcessorPil", None)
large_pil = None
if pil_cls is not None:
    large_pil = pil_cls(**{k: v for k, v in pp_cfg.items() if k != "image_processor_type"})(images=[img_large], return_tensors="np")

n_img = int(grid_thw.prod()) // 4
ids = torch.tensor([[17, 42, 5, 88, 23, 23, 61, 7, 70, 11, VS] + [IMG] * n_img + [VE] +
                    [54, 3, 200, 131, 9, 64, EOS, 12, 99, 42, 5, 88, 140, 33, 2, 17, 42, 5]])
T = ids.shape[1]
assert T == 42, T
mm = (ids == IMG).int()
img_start = int((ids[0] == IMG).nonzero()[0])
positions = [0, 9, 10, 11, 14, 22, 23, 24, 27, 30, 41]
qsa_layers = [i for i, t in enumerate(cfg.text_config.layer_types) if t == "indexed_attention"]
assert qsa_layers == [3, 7], cfg.text_config.layer_types


def f32(v):
    """The shortest decimal that reads back as the same float32, so the golden stays small and exact."""
    if isinstance(v, list):
        return [f32(x) for x in v]
    if v is None:
        return None
    f = struct.unpack("f", struct.pack("f", v))[0]
    for digits in range(6, 10):
        s = "%.*g" % (digits, f)
        if struct.unpack("f", struct.pack("f", float(s)))[0] == f:
            return float(s)
    return f


lm = model.model.language_model
cap = {"layer": {}, "idx": [], "vis": None}
for i, layer in enumerate(lm.layers):
    layer.register_forward_hook(lambda mod, a, kw, out, i=i: cap["layer"].__setitem__(i, (out[0] if isinstance(out, tuple) else out).detach().clone()), with_kwargs=True)
model.model.visual.blocks[-1].register_forward_hook(lambda mod, a, out: cap.__setitem__("vis", out.detach().clone()))
orig_select = M.select_compression_indices


def select_spy(scores, attention_mask, budget, group_size, include_tail=True):
    out = orig_select(scores, attention_mask, budget, group_size, include_tail=include_tail)
    cap["idx"].append((scores.detach().clone(), out.detach().clone(), budget, group_size))
    return out


M.select_compression_indices = select_spy
with torch.no_grad():
    position_ids, rope_delta = model.model.get_rope_index(ids, mm, image_grid_thw=grid_thw)
    feats = model.model.get_image_features(pixel_values, grid_thw, return_dict=True).pooler_output[0]
    model.model.rope_deltas = None
    logits = model(input_ids=ids, pixel_values=pixel_values, image_grid_thw=grid_thw, mm_token_type_ids=mm,
                   use_cache=False).logits[0]
M.select_compression_indices = orig_select
assert len(cap["idx"]) == len(qsa_layers), len(cap["idx"])

indexer = []
for li, (scores, sel, budget, gs) in zip(qsa_layers, cap["idx"]):
    bl, tl = [], []
    for t in range(T):
        row = sel[0, t].tolist()
        bl.append(sorted({j // gs for j in row[:budget] if j >= 0}))
        tl.append(sorted(j for j in row[budget:] if j >= 0))
    indexer.append({"layer": li, "budget": budget, "compress_ratio": gs, "blocks": bl, "tail": tl})

layers = []
for i in range(cfg.text_config.num_hidden_layers):
    s = cap["layer"][i]
    layers.append({"type": cfg.text_config.layer_types[i],
                   "collapsed": f32(s.unflatten(-1, (HC, HIDDEN)).mean(dim=-2)[0, positions].tolist())})
vision_rows = [0, 5, 17, 47]
vision_hidden = f32(cap["vis"][vision_rows].tolist())

# transformers' own cached decode: the prompt in one forward, then one greedy token at a time.
NEW = 8
with torch.no_grad():
    model.model.rope_deltas = None
    o = model(input_ids=ids, pixel_values=pixel_values, image_grid_thw=grid_thw, mm_token_type_ids=mm, use_cache=True)
    cache = o.cache if hasattr(o, "cache") else o.past_key_values
    assert (o.logits[0] - logits).abs().max().item() == 0.0
    step = o.logits[0, -1]
    cont, cont_logits = [], []
    for _ in range(NEW):
        nxt = int(step.argmax())
        cont.append(nxt)
        o = model(input_ids=torch.tensor([[nxt]]), cache=cache, use_cache=True)
        cache = o.cache if hasattr(o, "cache") else o.past_key_values
        step = o.logits[0, -1]
        cont_logits.append(step.clone())
    full = torch.cat([ids, torch.tensor([cont])], dim=1)
    model.model.rope_deltas = None
    ref = model(input_ids=full, pixel_values=pixel_values, image_grid_thw=grid_thw,
                mm_token_type_ids=(full == IMG).int(), use_cache=False).logits[0]
cached_diff = (torch.stack(cont_logits[:-1]) - ref[T:T + NEW - 1]).abs().max().item()
print("cached-vs-full max|diff|", cached_diff)
print("rope_delta", int(rope_delta.item()), "image start", img_start, "tokens", n_img)

model.to(torch.bfloat16).save_pretrained(out_dir, safe_serialization=True)
golden = {
    "note": "random-initialized Qwen4MoeForConditionalGeneration from scripts/qwen4/pin_micro_vision.py: bf16 weights, float32 forward, eager attention; see the script for each field",
    "transformers": transformers.__version__, "torch": torch.__version__.split("+")[0],
    "input_ids": ids[0].tolist(), "image_token_id": IMG, "image_token_start": img_start, "n_image_tokens": n_img,
    "grid_thw": grid_thw.tolist(), "pixel_values": f32(pixel_values.flatten().tolist()),
    "large_grid_thw": large["image_grid_thw"].tolist(), "large_pixel_values": f32(large["pixel_values"].float().flatten().tolist()),
    "large_pixel_values_pil": None if large_pil is None else f32(np.asarray(large_pil["pixel_values"], dtype=np.float32).flatten().tolist()),
    "vision_rows": vision_rows, "vision_hidden": vision_hidden,
    "image_features": f32(feats.tolist()),
    "position_ids": position_ids[:, 0].tolist(), "rope_delta": int(rope_delta.item()),
    "positions": positions, "logits": f32(logits.tolist()), "layers": layers, "indexer": indexer,
    "continuation": cont, "continuation_logits": f32(torch.stack(cont_logits).tolist()), "cached_max_abs_diff": cached_diff,
}
with gzip.GzipFile(os.path.join(out_dir, "golden.json.gz"), "wb", mtime=0) as f:  # mtime 0: a rerun writes the same bytes
    f.write(json.dumps(golden).encode())
print("prompt argmax", logits[-1].argmax().item(), "continuation", cont)
