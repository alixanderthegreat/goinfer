- **cuda: a short Qwen4-MoE suffix is prefilled in one pass (goinfer #159).** A prompt that reuses all but a few cached tokens
  decoded a suffix under 8 tokens one token at a time. A resident now reports the shortest suffix its batched pass is worth
  (`ResidentCaps.OfferMinRows`), and Qwen4-MoE on CUDA, whole or split over cards, reports 2. On Qwen4-35B-A3B over two cards, 3 new
  tokens take 21 ms instead of 29, and 6 take 27 instead of 55. The output is bit-identical, and every other family keeps 8.
