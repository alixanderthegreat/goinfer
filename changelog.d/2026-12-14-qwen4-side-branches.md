- **Qwen4-MoE decode runs more of each layer side by side (CUDA).** A decoded token's shared expert already ran on a second
  stream beside the routed experts. The block indexer now runs there beside the attention's projections, a DeltaNet layer's
  output gate beside its recurrence, and every mixer's inject gate beside its sublayer. The output is bit-identical.
