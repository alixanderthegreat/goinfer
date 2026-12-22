- **Qwen4-MoE prefills in batches under the expert cache.** With `--moe-cache-experts` a Qwen4 prompt was read one token at a
  time, because the batched pass's expert kernels read the whole expert stack. The pass now takes its grouped path under the
  cache: every row is routed, then each distinct expert is admitted to a slot (copied in on a miss, overlapping the copy with the
  launches already queued) and run over all its rows. The tensor-core and pairs expert paths stay off under the cache. The prompt's
  last logits, the state it leaves and 24 decoded tokens match the per-token path bit for bit on both tiny Qwen4 fixtures, at 2 and
  3 of 4 slots, in passes of 64 and 12 rows (`TestQwen4_cachePrefillMatchesSequential`). Qwen4-35B-A3B at int4 on an RTX 3050 8 GB
  with its experts unpinned now reads a 5,541-token prompt at 146-200 tok/s, up from about 16.
