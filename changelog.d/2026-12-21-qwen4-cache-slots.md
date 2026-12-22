- **Qwen4-MoE keeps several KV slots under the expert cache.** `--moe-cache-experts` held every CUDA resident to one KV slot.
  Qwen4-MoE's cache reads nothing per sequence and each slot binds its own state, so an explicit `--kv-sessions` now keeps its
  slots (a default request still keeps one, and other families still keep one under the cache). The slots are allocated before
  the cache sizes itself from free VRAM, so they take room from the cache, not from a request. With
  `GOINFER_RESIDENT_INTERLEAVE=1`, a cached Qwen4 seat serves several generations at once: Qwen4-35B-A3B int4 on an 8 GB card
  (42 cache slots a layer, host-computed misses), two 200-token replies took 22.7 s together (17.6 tok/s in all, 8.8 each)
  against 18-21 tok/s for one alone. The startup line says the tokens are taken in turns, not batched.
