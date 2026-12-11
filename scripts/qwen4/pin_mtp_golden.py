# Usage: LLAMACPP_DIR=<llama.cpp checkout> python3 scripts/qwen4/pin_mtp_golden.py <mtp-oracle binary> <out.json.gz>
# Needs torch and numpy (llama.cpp's converter). Writes decoder/testdata/qwen4_moe-mtp-tiny/mtp_golden.json.gz, the reference
# for TestQwen4MTP_parity. Read at llama.cpp 7d7f02875 (conversion/qwen4exp.py, src/models/qwen4exp.cpp).
#
# transformers has no MTP forward for qwen4_moe, so the head's reference is llama.cpp, which converts this family as qwen4exp.
# The fixture converts with three changes, made in a temporary copy of its config: the architecture's name; QSA layers named
# "full_attention", as qwen4exp calls them; and a model_type transformers does not know, so the converter reads the JSON as
# written (with qwen4_moe_text it loads the config through transformers, which names the QSA layers back, and they convert
# dense). The fixture has no tokenizer: the oracle feeds ids, so the GGUF gets a stub vocabulary, as inkling2/convert_tiny.py's.
#
# The oracle (mtp_oracle.cpp) runs the micro golden's 48 ids; this script stores its output with the ids.
import gzip, json, os, subprocess, sys, tempfile

LL = os.environ["LLAMACPP_DIR"]
sys.path[:0] = [LL, os.path.join(LL, "gguf-py")]
import convert_hf_to_gguf as C  # noqa: E402
import gguf  # noqa: E402
from conversion import qwen4exp  # noqa: E402

here = os.path.dirname(os.path.abspath(__file__))
fixture = os.path.join(here, "../../decoder/testdata/qwen4_moe-mtp-tiny")
oracle, out = sys.argv[1], sys.argv[2]


def set_vocab(self):
    n = self.hparams["vocab_size"]
    w = self.gguf_writer
    w.add_tokenizer_model("gpt2"); w.add_tokenizer_pre("default")
    w.add_token_list([f"<t{i}>" for i in range(n)])
    w.add_token_types([gguf.TokenType.NORMAL] * n)
    w.add_token_merges(["<t1> <t2>"])  # the loader needs the key, and an empty list writes none
    w.add_eos_token_id(self.hparams["eos_token_id"])


qwen4exp.Qwen4ExpTextModel.set_vocab = set_vocab

with tempfile.TemporaryDirectory() as tmp:
    cfg = json.load(open(os.path.join(fixture, "config.json")))
    cfg["architectures"] = ["Qwen4ExpForCausalLM"]
    cfg["model_type"] = "qwen4exp_oracle"
    cfg["layer_types"] = ["full_attention" if t == "indexed_attention" else t for t in cfg["layer_types"]]
    json.dump(cfg, open(os.path.join(tmp, "config.json"), "w"))
    os.symlink(os.path.abspath(os.path.join(fixture, "model.safetensors")), os.path.join(tmp, "model.safetensors"))
    model = os.path.join(tmp, "mtp-tiny.gguf")
    sys.argv = ["convert_hf_to_gguf.py", tmp, "--outtype", "f32", "--outfile", model]
    C.main()

    ids = json.load(gzip.open(os.path.join(here, "../../decoder/testdata/qwen4_moe-tiny/golden.json.gz"), "rt"))["input_ids"]
    ids = ids[0] if isinstance(ids[0], list) else ids
    res = json.loads(subprocess.run([oracle, model, *map(str, ids)], check=True, capture_output=True, text=True).stdout)

golden = {"input_ids": ids, **{k: res[k] for k in ("target_logits", "target_h", "mtp_logits", "mtp_h")}}
with gzip.open(out, "wt") as f:
    json.dump(golden, f)
