- **goinfer-kl: KL divergence against a llama.cpp BF16 base (#31).** `cmd/kl` (CPU) and `backend/cuda/cmd/kl` load a model
  as a server would (`-backend`, `-quant`, `-kv-precision`, the environment's `GOINFER_*` knobs) and score it against a
  `llama-perplexity --kl-divergence-base` file, printing what `llama-perplexity --kl-divergence` prints: mean KLD and its
  percentiles, same top token, Δp, PPL(Q) against PPL(base). One BF16 reference serves both runtimes. Underneath:
  `internal/kld` (the base-file format and llama.cpp's statistics) and a new public `decoder.Model.Score`, which runs a
  prompt once (whole-sequence on a resident backend) and hands back the next-token logits at every position from a
  given one.
