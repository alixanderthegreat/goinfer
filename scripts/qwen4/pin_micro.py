# Usage: python3 scripts/qwen4/pin_micro.py <out dir>
# Needs transformers 5.26.0 and torch (CPU is enough; the whole run takes seconds). decoder/testdata/qwen4_moe-tiny holds
# what it writes: config.json, generation_config.json, model.safetensors and golden.json.gz.
#
# Builds a random-initialized micro Qwen4MoeForCausalLM (model_type qwen4_moe_text), stored bf16 and run in float32, with
# every piece the family adds on top of the Qwen3.5 MoE hybrid: Qwen Sparse Attention on two layers with an index budget
# of three blocks (so a 48-token prompt makes the indexer choose), the 4-stream hyper-connection residual, and the hashed
# n-gram embedding (PLE) on decoder layer 2 (one-indexed) with its table split in two shards. MTP is off: transformers' main forward has no MTP path
# (its MtpModel is a separate drafter), so there is no reference for it here. Every parameter is redrawn after init, so
# nothing the zero/one inits leave identically trivial (the (1+w) norms, the n-gram short conv) hides a wrong port.
#
# The golden, for one 48-token prompt with one EOS in it (the n-gram context restarts after an EOS):
#   logits[t][v]                       full-sequence logits
#   layers[l]["streams"][k][...]       decoder layer l's output, the hc_count*hidden residual state, at positions[k]
#   layers[l]["collapsed"][k][...]     its mean over the hc_count streams
#   layers[l]["mixer"][k][...]         the attention or DeltaNet output (before its injection) at positions[k]
#   layers[l]["moe"][k][...]           the MoE block output (before its injection) at positions[k]
#   ple[k][...]                        the PLE layer's output (added to the residual state) at positions[k]
#   final_hidden[k][...]               the final hyper-connection mixer's output (lm_head's input) at positions[k]
#   indexer[q]                         per QSA layer: scores[t][g] (null = not a candidate), blocks[t] (the complete blocks the
#                                      top-k chose) and tail[t] (the unfinished block's token indices, outside the budget)
#   cached_max_abs_diff                transformers' own cached decode (prefill 21, then one token at a time) against the
#                                      full-sequence logits
import gzip, json, math, os, struct, sys

import torch
import transformers
from transformers import Qwen4MoeForCausalLM, Qwen4MoeTextConfig
from transformers.models.qwen4_moe import modeling_qwen4_moe as M

assert transformers.__version__.startswith("5.26."), transformers.__version__
torch.manual_seed(1234)
out_dir = sys.argv[1]
os.makedirs(out_dir, exist_ok=True)

VOCAB, EOS, HIDDEN, HC = 256, 255, 64, 4
cfg = Qwen4MoeTextConfig(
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
cfg._attn_implementation = "eager"
model = Qwen4MoeForCausalLM(cfg).float().eval()

g = torch.Generator().manual_seed(99)
with torch.no_grad():
    for name, p in model.named_parameters():
        if name.endswith("A_log"):
            p.copy_(torch.empty(p.shape).uniform_(0.5, 4.0, generator=g).log())
        elif name.endswith("dt_bias"):
            p.copy_(1.0 + 0.3 * torch.randn(p.shape, generator=g))
        elif name.endswith("linear_attn.norm.weight"):  # RMSNormGated multiplies by w itself
            p.copy_(1.0 + 0.2 * torch.randn(p.shape, generator=g))
        elif "norm" in name:  # every other norm here is Qwen4MoeTextRMSNorm, which multiplies by (1 + w)
            p.copy_(0.2 * torch.randn(p.shape, generator=g))
        elif name.endswith("embed_tokens.weight") or "ngram_embedding" in name:
            p.copy_(torch.randn(p.shape, generator=g))
        elif "conv1d" in name:
            p.copy_(0.4 * torch.randn(p.shape, generator=g))
        else:
            fan = p.shape[-1]
            p.copy_(torch.randn(p.shape, generator=g) / math.sqrt(fan))
        p.copy_(p.bfloat16().float())  # stored bf16 (as the released checkpoint is); the forward runs in float32 on these values

ids = torch.tensor([[17, 42, 5, 88, 23, 23, 61, 7, 70, 11, 54, 3, 200, 131, 9, 64, 64, 64, 12, 99,
                     EOS, 42, 5, 88, 140, 33, 2, 250, 17, 42, 5, 1, 77, 160, 45, 8, 190, 23, 61, 7,
                     118, 3, 3, 222, 15, 96, 54, 31]])
T = ids.shape[1]
positions = [0, 1, 3, 4, 11, 12, 15, 20, 21, 23, 35, 47]
qsa_layers = [i for i, t in enumerate(cfg.layer_types) if t == "indexed_attention"]
assert qsa_layers == [3, 7], cfg.layer_types

cap = {"layer": {}, "mixer": {}, "moe": {}, "ple": None, "idx": []}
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
def at(x):
    return f32(x[0, positions].tolist())
def layer_hook(i):
    def h(mod, args, kwargs, out):
        cap["layer"][i] = (out[0] if isinstance(out, tuple) else out).detach().clone()
    return h
def mixer_hook(i):
    def h(mod, args, out):
        cap["mixer"][i] = (out[0] if isinstance(out, tuple) else out).detach().clone()
    return h
def moe_hook(i):
    def h(mod, args, out):
        cap["moe"][i] = out.detach().clone()
    return h
for i, layer in enumerate(model.model.layers):
    layer.register_forward_hook(layer_hook(i), with_kwargs=True)
    (layer.linear_attn if cfg.layer_types[i] == "linear_attention" else layer.self_attn).register_forward_hook(mixer_hook(i))
    layer.mlp.register_forward_hook(moe_hook(i))
    if layer.ple is not None:
        layer.ple.register_forward_hook(lambda mod, args, out: cap.__setitem__("ple", out.detach().clone()))
final = {}
model.model.hyper_connection_mixer.register_forward_hook(lambda mod, args, out: final.__setitem__("h", out.detach().clone()))

orig_select = M.select_compression_indices
def select_spy(scores, attention_mask, budget, group_size, include_tail=True):
    out = orig_select(scores, attention_mask, budget, group_size, include_tail=include_tail)
    cap["idx"].append((scores.detach().clone(), out.detach().clone(), budget, group_size))
    return out
M.select_compression_indices = select_spy

with torch.no_grad():
    logits = model(input_ids=ids, use_cache=False).logits[0]
M.select_compression_indices = orig_select
assert len(cap["idx"]) == len(qsa_layers), len(cap["idx"])

indexer = []
own_block_dropped = []
for li, (scores, sel, budget, gs) in zip(qsa_layers, cap["idx"]):
    sc, bl, tl = [], [], []
    for t in range(T):
        s = scores[0, t]
        sc.append(f32([None if math.isinf(v) else v for v in s.tolist()]))
        row = sel[0, t].tolist()
        blocks = sorted({j // gs for j in row[:budget] if j >= 0})
        tail = sorted(j for j in row[budget:] if j >= 0)
        bl.append(blocks)
        tl.append(tail)
        complete = (t + 1) // gs
        assert tail == list(range(complete * gs, t + 1)), (t, tail)
        if complete <= budget // gs:
            assert blocks == list(range(complete)), (li, t, blocks)  # under the budget: every complete block, i.e. dense causal
        if (t + 1) % gs == 0 and complete - 1 not in blocks:
            own_block_dropped.append((li, t))
    indexer.append({"layer": li, "budget": budget, "compress_ratio": gs, "scores": sc, "blocks": bl, "tail": tl})
print("positions whose just-completed own block lost the top-k (layer, t):", own_block_dropped)

layers = []
for i in range(cfg.num_hidden_layers):
    s = cap["layer"][i]
    layers.append({
        "type": cfg.layer_types[i],
        "streams": at(s),
        "collapsed": at(s.unflatten(-1, (HC, HIDDEN)).mean(dim=-2)),
        "mixer": at(cap["mixer"][i]),
        "moe": at(cap["moe"][i]),
    })
ple_at, final_at = at(cap["ple"]), at(final["h"])

# transformers' own cached path: prefill 21, then one token at a time.
with torch.no_grad():
    o = model(input_ids=ids[:, :21], use_cache=True)
    cache = o.cache if hasattr(o, "cache") else o.past_key_values
    rows = [o.logits[0, t] for t in range(21)]
    for t in range(21, T):
        o = model(input_ids=ids[:, t:t + 1], cache=cache, use_cache=True)
        cache = o.cache if hasattr(o, "cache") else o.past_key_values
        rows.append(o.logits[0, 0])
cached_diff = (torch.stack(rows) - logits).abs().max().item()
print("cached-vs-full max|diff|", cached_diff)

model.to(torch.bfloat16).save_pretrained(out_dir, safe_serialization=True)
golden = {
    "note": "random-initialized Qwen4MoeForCausalLM from scripts/qwen4/pin_micro.py: bf16 weights, float32 forward, eager attention; see the script for each field",
    "transformers": transformers.__version__, "torch": torch.__version__.split("+")[0],
    "input_ids": ids[0].tolist(), "positions": positions, "logits": f32(logits.tolist()), "layers": layers,
    "ple": ple_at, "ple_layer": cfg.ple_layer_ids[0] - 1, "final_hidden": final_at,
    "indexer": indexer, "cached_max_abs_diff": cached_diff,
}
with gzip.GzipFile(os.path.join(out_dir, "golden.json.gz"), "wb", mtime=0) as f:  # mtime 0: a rerun writes the same bytes
    f.write(json.dumps(golden).encode())
print("logits argmax", logits.argmax(-1).tolist())
