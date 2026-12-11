- **cuda: a short Qwen4-MoE pass keeps its scratch (goinfer #160).** Every pass allocated and freed about 60 device buffers. A pass
  of up to 8 rows (a speculative verify, a short continuation) now cuts them from one block held between passes; a longer pass
  releases the block first, so the memory reserved beside the context covers it. Output is bit-identical.
