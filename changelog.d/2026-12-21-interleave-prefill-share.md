- **Under `GOINFER_RESIDENT_INTERLEAVE`, a long prompt no longer holds the GPU for its whole prefill.** Before, a prompt
  prefilled in chunks only when another generation was already decoding as it started. An agent's 35k-token prompt that
  started alone held the resident for all of its 15.7 s, and a short question arriving 2 s in waited 13.9 s for its first
  token. Under the interleaver, every long prompt now prefills in `-prefill-chunk` chunks. A newcomer waits at most one
  chunk, and exclusive sections run in the order they asked, so the chunking prompt no longer cuts back in ahead of it.
  Between chunks the generations decoding get as long as the chunk took, not one token. The replies are unchanged: Qwen4's
  CUDA prefill gives the same tokens whole or in chunks (`TestQwen4Interleave_generationsMatchAlone`).
