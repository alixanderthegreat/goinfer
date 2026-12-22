- **Qwen4-MoE runs on the CUDA resident with the expert cache (`--moe-cache-experts`).** The Qwen4 decoder refused the
  cache, so a card too small for the routed experts fell back to the CPU. Its routed experts now read through the slot
  cache the generic MoE layer uses: the router's picks are read back, misses are copied in (or, with `--moe-cpu-misses`,
  computed on the CPU), and the three expert launches name each expert by its slot. Logits match the fully resident path
  bit for bit on both tiny Qwen4 fixtures, at 2 and 3 of 4 slots (`TestQwen4_cacheExpertsBitExact`). Under the cache
  CUDA graphs stay off and prefill runs one token at a time; the batched prefill says why it declined. Qwen4-35B-A3B at
  int4, its experts unpinned and its vision tower on the CPU (`-vision-device cpu`), decodes at 17 tok/s on an RTX 3050
  8 GB with 20 of 64 slots a layer, 3.6 GB of the card, a 54% hit rate and the misses on the CPU.
