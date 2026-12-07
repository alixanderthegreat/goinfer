- **Qwen4-MoE runs on the CPU.** A `qwen4_moe` safetensors checkpoint now loads and generates on the CPU instead of
  declining. The forward covers the 4-stream hyper-connection residual and its final mixer (in place of the final norm),
  the Gated DeltaNet with its sigmoid output gate, the MoE, the hashed n-gram block (its table read row by row, never
  loaded whole), and Qwen Sparse Attention with its block indexer. On the micro checkpoint it matches transformers'
  forward within 1e-5 per layer and in the logits, and makes the same block choices, which differ only where scores tie
  exactly. CUDA and Metal still decline the family, and a `.giw` refuses it.
