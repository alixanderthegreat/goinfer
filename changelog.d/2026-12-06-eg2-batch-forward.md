- **EmbeddingGemma 2 embeds a request's inputs in one forward.** `EncodeBatch`, `EncodeTasks` and
  `EncodeTasksTruncated` tokenize every input, then run them together in calls of at most `SetMaxBatchTokens` ids
  (4,096 by default): packed on the CPU, and through the new optional `embeddinggemma2.BatchAccelerator` on CUDA.
  Attention and RoPE positions stay within each input, so each vector is the one the input gets alone (bit for bit on
  the real checkpoint on CUDA) and token counts are unchanged. On an RTX 5060 Ti, 32 passages of 4 to 400 tokens
  (57 on average), half queries and half documents, embed at 131 inputs/s in one request against 50 one at a time
  (2.6x). The gain shrinks as passages grow (1.06x at 513 tokens): the forward's float32 attention at head dims 256 and
  512 costs the same batched or not.
