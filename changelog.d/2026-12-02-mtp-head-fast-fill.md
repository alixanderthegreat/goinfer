- **CUDA: the MTP head's prompt fill takes the fast prefill levers (#71).** The head's one-layer block was built without the
  operator's knobs, so `GOINFER_CUDA_Q4K_TC` and `GOINFER_CUDA_G32_FAST_ATTN` never reached it, and its K/V fill over a prompt
  (`ResidualAll`) took the exact class a verify keeps. The head now reads its target's knobs, and a fill of 64 rows or more takes the
  ordinary prompt class. On a 27B hybrid split over two 16 GB cards, the block-spec path's cold prefill goes from 103.7 to 57.8 s at 45k
  tokens (plain prefill: 50.5 s) and from 14.3 to 10.8 s at 10k. A round's few verified rows stay exact; drafts are as accepted as before
  (block-spec decode 18.5 / 18.6 / 45.0 against 18.5 / 18.4 / 45.3 tok/s on three prompts). Output is unchanged: the target's verify decides
  every token.
