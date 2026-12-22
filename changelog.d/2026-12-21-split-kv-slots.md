- **A CUDA layer split keeps several KV slots.** A split served one slot: its ranges could allocate more, but nothing bound them.
  `splitKVSub` now binds a slot on every range (`UseKVSlot`), marks it busy on every range, and answers with what every range
  holds (the fewest slots, the shortest reusable prefix). Each range keeps its own layers' half of each slot: K/V, recurrent state
  and Qwen4-MoE state. A Qwen4-MoE split asks for its slots like a whole-model build, so `--kv-sessions` keeps that many
  conversations on a split, each with its own prefix, and `GOINFER_RESIDENT_INTERLEAVE=1` serves several at once.
  `TestQwen4SplitSlots_conversationsKeepTheirOwnState`: two conversations alternating on a three-way split's two slots equal
  their solo runs, every logit of every turn; with only the first range bound, they differ.
