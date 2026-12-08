- **Qwen4-MoE takes images on the CPU forward.** `-vision DIR` on a qwen4_moe checkpoint attaches its tower (the Qwen3.5
  tower: the same tensors and forward) and the CPU forward runs the image turn: m-RoPE positions on the attention and the
  QSA indexer (a compressed key turns at its group's first position), the placeholder id hashed by the n-gram layers on
  image rows, and decode past the image at index + delta. A qwen4_moe directory takes its tower only when `-vision` names
  it. The resident CUDA path still declines image turns.
