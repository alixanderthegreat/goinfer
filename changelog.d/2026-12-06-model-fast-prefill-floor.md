- **`serve`: a per-model `fast-prefill-floor=` key.** `--model name=FILE,fast-prefill-floor=N` moves that model's
  fast-prefill floor (CUDA 512, Metal 16 prompt tokens; 0 = none), so a model read for one distribution, a reranker,
  can take the fast kernels on its short prompts while a model beside it in the process keeps the default. On an
  RTX 3050, Qwen3-Reranker-0.6B at int4 scored 20 passages in about 375 ms against 900 at `fast-prefill-floor=0`, its
  relevance as close to an f32 run as on the exact kernels.
