- **A Qwen4-MoE safetensors directory always loads directly, keeping its n-gram table paged from the checkpoint.**
  `goinfer-serve`, `goinfer-chat` and `fit` no longer plan a `.giw` sidecar for a `qwen4_moe` directory: its per-layer
  n-gram table pages from the source safetensors, and a `.giw` carries only a table copied into memory. Writing a bundle
  from a paged table (`goinfer prequant` on such a checkpoint) is refused by name, a `.giw` that lacks the table is
  refused at load, and an explicit transcode of a `qwen4_moe` directory now builds the bundle resident instead of
  writing an empty file. A directory with no root `tokenizer.json` loads the Hugging Face tokenizer, its config and
  chat template from `tokenizer-compat/`, the layout the Qwen4 release uses.
