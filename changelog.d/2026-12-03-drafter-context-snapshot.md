- **The MTP drafter keeps its own context per prompt (#68).** A block-spec generation for another request refills the drafter's K/V, which
  the target's snapshots do not hold, so on a model with recurrent state the conversation's next turn restored the target's snapshot and
  then prefilled the whole prompt cold anyway. The drafter now keeps its context as it stood at each prompt's end (`resident.DrafterSnapshotter`:
  on CUDA the MTP head's K/V rows and the hidden state before them, up to 512 MiB), and `AcquireSpec` restores it beside the target's. On a
  27B hybrid split over two 16 GB cards, a 30k conversation's turn after another request goes from a cold prefill (reused 0, 37.2 s) to
  reusing 30,272 rows (1.56 s); its ordinary warm turns are unchanged (1.25 s).
