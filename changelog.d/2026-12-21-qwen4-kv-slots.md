- **Qwen4-MoE keeps several KV slots on CUDA.** A Qwen4-MoE resident held one sequence, because its token history, indexer block
  triples, compressed indexer keys and tails, and n-gram rings were kept once. Every slot past the first now holds its own copies,
  and `UseKVSlot` switches them with the DeltaNet windows and states, so `--kv-sessions` keeps several conversations' prefixes on
  the card at once. The extra slots' keys are priced with the K/V pools and their tails and rings with the per-slot state. CUDA
  graphs stay off with more than one slot, a split across devices keeps its one slot, and the expert cache still keeps one. Two
  conversations, each a batched prompt then decoded tokens, run in alternation on two slots equal each run alone, every logit, on
  both tiny Qwen4 fixtures (`TestQwen4Slots_conversationsKeepTheirOwnState`); with the state left unswitched, or with the keys,
  tails and rings shared, they do not.
