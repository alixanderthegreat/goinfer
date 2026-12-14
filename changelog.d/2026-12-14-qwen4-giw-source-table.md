- **A Qwen4-MoE safetensors directory takes a `.giw` sidecar, like any other.** Its n-gram table stays in the checkpoint:
  the bundle names the table's blocks and a load maps them from the directory beside it, refusing one that is missing or
  has changed. The first load of such a directory now writes the sidecar once, and later ones skip quantizing the
  weights; `-direct-load` keeps the old path. An older build refuses the bundle by its encoding.
