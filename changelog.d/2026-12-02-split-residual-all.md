- **CUDA: a layer split serves `PromptHiddenAll` and `PromptHidden` on the devices (#50).** The split now implements
  `ResidualAll` and `HiddenLast`. Every range runs its layers on the exact kernels and hands the rows on; the last range
  returns them all, or the final row's hidden state. Before, the split reported neither path, and both calls ran the whole
  model on the CPU without a word. The rows are bit for bit the whole model's on one device. A range that fails now logs
  a warning before the decoder falls back.
