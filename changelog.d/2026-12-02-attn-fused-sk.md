- **CUDA: hd256 fused prefill attention split across keys (#67).** `attn_fused_sk.cu` is the hd256 fused attention with vectorised
  K/V staging and each tile's keys split across up to 8 blocks, folded by `attn_sk_combine`; a pass of more than 512 rows runs one split,
  normalised in place. It replaces `attn_fused_hd256` wherever that ran, so only the fast prefill levers (`GOINFER_CUDA_G32_FAST_ATTN`, the
  fast prefill) are affected. At 24 heads x hd 256 over an int8 cache it is 3-13x faster per launch (48 rows at 45k keys: 67.8 to 5.0 ms;
  256 rows: 135 to 17 ms), one split bit-identical to `attn_fused_hd256` and eight within 5e-5 of max |V| of it. On a 27B hybrid split over
  two 16 GB cards, a cold 45k-token prefill goes from 132 to 51 s and a 500-token continuation of it from 7.3 to 1.3 s; KL against BF16
  unchanged.
