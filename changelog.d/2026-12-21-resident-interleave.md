- **`GOINFER_RESIDENT_INTERLEAVE=1` serves several generations at once on a resident without a multi-sequence step.** A GPU
  resident ran one generation at a time unless it could batch decode tokens into one step, which the dense families can and the
  recurrent and MoE families (Qwen4-MoE among them) cannot. With the knob and two or more KV slots (`--kv-sessions`), up to
  `-max-concurrent` generations take turns: the batcher's runs never reach a step, so each decode token runs through its own
  generation's forward on its own slot, and a newcomer's prefill runs between turns. Off by default. On the tiny Qwen4 fixture
  with two slots, two concurrent greedy generations of 120 tokens alternate token by token and each equals its reply generated
  alone (`TestQwen4Interleave_generationsMatchAlone`).
