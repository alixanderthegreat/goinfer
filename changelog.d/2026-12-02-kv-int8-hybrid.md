- **CUDA: int8 KV for the dense Qwen3.5/3.8 hybrid (#54).** `--kv i8` (`KVPrecision: "i8"`) is now delivered on CUDA for `qwen3_5`.
  Its Gated DeltaNet layers hold no KV, and its gated-attention layers read and write the cache through the int8-built kernels the
  dense families use, head dim 256 included. `rope_mrope_prefill.cu` gains an int8 build, so the hybrid's image prefill and rope shift run
  on an int8 cache. `UploadKV` quantizes host rows through `kv8_store` instead of refusing an int8 cache. MoE, MLA, pairwise-RoPE and
  the other hybrids still refuse.
