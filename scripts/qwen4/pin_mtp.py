# Usage: python3 scripts/qwen4/pin_mtp.py <micro fixture dir> <out dir>
# Needs numpy only. decoder/testdata/qwen4_moe-mtp-tiny holds what it writes from decoder/testdata/qwen4_moe-tiny.
#
# The micro Qwen4-MoE fixture (pin_micro.py) with an MTP head added: the checkpoint's mtp.* tensors, in the layout the released
# Qwen4-35B-A3B checkpoint stores them (the routed experts packed as experts.gate_up_proj and experts.down_proj), and the config's
# mtp_num_hidden_layers. transformers has no MTP forward for this family (it ignores mtp.* on load), so the head's reference is
# llama.cpp's qwen4exp graph_mtp; the trunk is the micro fixture's, byte for byte.
#
# Every head tensor is drawn with a fixed seed at the mean and spread of its trunk counterpart (a full-attention layer's for the
# layer, the final mixer's for the head mixer, a norm's for the two input norms), so the head is as far from trivial as the trunk.
import json, os, shutil, struct, sys

import numpy as np

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(160)


def read(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        body = f.read()
    tensors, raw = {}, {}
    for k, v in header.items():
        if k == "__metadata__":
            continue
        a, b = v["data_offsets"]
        if v["dtype"] != "BF16":  # the n-gram hash constants (I64): carried through as stored
            raw[k] = (v["dtype"], v["shape"], body[a:b])
            continue
        u16 = np.frombuffer(body[a:b], dtype=np.uint16).astype(np.uint32) << 16
        tensors[k] = u16.view(np.float32).reshape(v["shape"])
    return tensors, raw


def bf16(x):
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)  # round to nearest even


def write(path, tensors, raw):
    header, blobs, off = {}, [], 0
    for k in sorted([*tensors, *raw]):
        if k in raw:
            dtype, shape, b = raw[k]
        else:
            dtype, shape, b = "BF16", list(tensors[k].shape), bf16(tensors[k]).tobytes()
        header[k] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    h = json.dumps(header, separators=(",", ":")).encode()
    h += b" " * (-len(h) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h + b"".join(blobs))


def like(t, shape=None):
    return rng.normal(float(t.mean()), float(t.std()) or 0.02, shape if shape is not None else t.shape).astype(np.float32)


cfg = json.load(open(os.path.join(src, "config.json")))
w, raw = read(os.path.join(src, "model.safetensors"))
qsa = cfg["layer_types"].index("full_attention") if "full_attention" in cfg["layer_types"] else cfg["layer_types"].index("indexed_attention")
L = f"model.layers.{qsa}."
H, E, I = cfg["hidden_size"], cfg["num_experts"], cfg["moe_intermediate_size"]

mtp = {}
for k, t in w.items():
    if k.startswith(L) and ".mlp.experts." not in k:
        mtp["mtp.layers.0." + k[len(L):]] = like(t)
gate = w[L + "mlp.experts.0.gate_proj.weight"]
down = w[L + "mlp.experts.0.down_proj.weight"]
mtp["mtp.layers.0.mlp.experts.gate_up_proj"] = like(gate, (E, 2 * I, H))
mtp["mtp.layers.0.mlp.experts.down_proj"] = like(down, (E, H, I))
for part in ("hc_norm.weight", "input_mix_weight_down.weight", "input_mix_weight_up.weight"):
    mtp["mtp.hyper_connection_mixer." + part] = like(w["model.hyper_connection_mixer." + part])
norm = w[L + "self_attn.q_norm.weight"]
mtp["mtp.pre_fc_norm_embedding.weight"] = like(norm, (H,))
mtp["mtp.pre_fc_norm_hidden.weight"] = like(norm, (cfg["hc_count"] * H,))
proj = w[L + "self_attn.k_proj.weight"]
mtp["mtp.fc_embedding.weight"] = like(proj, (H, H))
mtp["mtp.fc_hidden.weight"] = like(proj, (H, H))

write(os.path.join(out, "model.safetensors"), {**w, **mtp}, raw)
cfg["mtp_num_hidden_layers"] = 1
with open(os.path.join(out, "config.json"), "w") as f:
    json.dump(cfg, f, indent=2)
    f.write("\n")
for name in ("generation_config.json",):
    if os.path.exists(os.path.join(src, name)):
        shutil.copy(os.path.join(src, name), out)
print(f"{len(mtp)} mtp tensors added to {len(w) + len(raw)}")
