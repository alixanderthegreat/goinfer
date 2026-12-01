- **NVFP4 GGUF per-tensor scale under llama.cpp's name (#29).** llama.cpp names an NVFP4 weight's F32 scale by swapping
  `.weight` for `.scale` (`blk.0.attn_q.weight` -> `blk.0.attn_q.scale`); goinfer appended it instead
  (`blk.0.attn_q.weight.scale`), in both the reader and `cmd/nvfp4gguf`. So goinfer loaded NVFP4 GGUFs made by llama.cpp
  without their per-tensor scale, without any error, and llama.cpp refused the files nvfp4gguf wrote ("wrong number of
  tensors"). Both now use `decoder/quant.NVFP4ScaleName`. The reader still accepts the appended name, so files already
  written load, and under llama.cpp's name it takes only a `[1]` tensor, leaving gemma4's router and per-expert vectors
  at `<base>.scale` to its own builder. Per-expert NVFP4 scales (`[n_expert]` on stacked expert tensors) are still not
  applied.
