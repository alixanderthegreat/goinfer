- **CUDA: a layer split serves `PromptHiddenAll` on the devices (#50).** The split now implements `ResidualAll`: every range
  runs its layers' exact kernels and hands the rows on, and the last range returns them all. Before, the split reported no
  every-row path and `PromptHiddenAll` ran the whole model on the CPU, silently. The rows are bit for bit the whole model's on
  one device.
