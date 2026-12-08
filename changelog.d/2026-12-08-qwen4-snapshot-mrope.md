- **A Qwen4-MoE conversation restored from a prefix snapshot right after an image conversation answers as a fresh server does.**
  The QSA indexer rotates each compressed key at the m-RoPE triple of its block's first row, and the CUDA resident keeps those
  triples per slot. A restore kept the triples of whichever conversation used the slot last, so a text conversation returning right
  after an image one compressed its new blocks at the image conversation's positions and streamed a different reply, with no error.
  A Qwen4-MoE snapshot now carries its own conversation's triples (none for a text one) and the restore puts them back.
