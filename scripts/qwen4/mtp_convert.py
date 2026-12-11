# Usage: python3 scripts/qwen4/mtp_convert.py FIXTURE_DIR LLAMA_CPP_DIR OUT.gguf
# Needs torch, numpy and safetensors (llama.cpp's converter); writes an f32 GGUF with the MTP head for mtp_oracle.
#
# llama.cpp converts this family as qwen4exp (conversion/qwen4exp.py), the same architecture (Gated DeltaNet, QSA, hc streams, the
# PLE n-gram table, the MTP head) under its preview name. Two things differ for a micro fixture, and both are bridged here without
# touching llama.cpp:
#   - the config: the architecture is named Qwen4ExpForCausalLM, and a QSA layer is "full_attention" (transformers saves
#     "indexed_attention"), in a temporary copy beside symlinks to the weights, under a model_type transformers does not know
#     (with qwen4_moe_text, the converter loads the config through transformers, which names the QSA layers back);
#   - the vocabulary: a micro fixture has no tokenizer, and the converter identifies one by hashing its pre-tokenizer. The oracle
#     feeds token ids, so the GGUF gets 256 placeholder tokens and one placeholder merge.
import json, os, sys, tempfile

fixture, llama, out = (os.path.abspath(a) for a in sys.argv[1:4])
sys.path[:0] = [llama, os.path.join(llama, "gguf-py")]

import gguf  # noqa: E402
import convert_hf_to_gguf  # noqa: E402
from conversion import qwen4exp  # noqa: E402


def byte_vocab(self):
    cfg = self.hparams
    n = cfg["vocab_size"]
    self.gguf_writer.add_tokenizer_model("gpt2")
    self.gguf_writer.add_tokenizer_pre("default")
    self.gguf_writer.add_token_list([f"<{i}>" for i in range(n)])
    self.gguf_writer.add_token_types([gguf.TokenType.NORMAL] * n)
    self.gguf_writer.add_token_merges(["<0> <1>"])  # one placeholder: an empty list is not written, and the loader wants the key
    self.gguf_writer.add_eos_token_id(int(cfg["eos_token_id"]))


qwen4exp.Qwen4ExpTextModel.set_vocab = byte_vocab

with tempfile.TemporaryDirectory() as tmp:
    cfg = json.load(open(os.path.join(fixture, "config.json")))
    cfg["architectures"] = ["Qwen4ExpForCausalLM"]
    cfg["model_type"] = "qwen4exp_oracle"  # one transformers does not know: the converter then reads this JSON as written
    cfg["layer_types"] = ["full_attention" if t == "indexed_attention" else t for t in cfg["layer_types"]]
    with open(os.path.join(tmp, "config.json"), "w") as f:
        json.dump(cfg, f)
    for name in os.listdir(fixture):
        if name.endswith(".safetensors") or name.endswith(".safetensors.index.json"):
            os.symlink(os.path.join(fixture, name), os.path.join(tmp, name))
    sys.argv = ["convert_hf_to_gguf.py", tmp, "--outfile", out, "--outtype", "f32"]
    convert_hf_to_gguf.main()
