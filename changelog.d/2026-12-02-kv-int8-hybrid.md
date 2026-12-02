- **CUDA: int8 KV for the dense Qwen3.5/3.8 hybrid (#54).** `--kv i8` (`KVPrecision: "i8"`) is now delivered on CUDA for
  `qwen3_5`. Its Gated DeltaNet layers hold no KV, and its gated-attention layers read and write the cache through the int8-built
  kernels the dense families use, head dim 256 included. MoE, MLA, pairwise-RoPE and the other hybrids still refuse.
- **CUDA: images and the CPU-prefill upload on an int8 KV cache (#54).** `rope_mrope_prefill.cu` has an int8 build
  (`rope_mrope_prefill_kv8.ptx`): it rotates in place, and `kv8_store` quantizes after it, as for the text rope kernels. So a hybrid's
  image prefill, `PrefillMRoPELast` and the rope shift run on an int8 cache. `UploadKV` no longer refuses an int8 cache: it stages the
  host rows on the device and quantizes them through `kv8_store`, so an uploaded row holds what a device-written one does.
