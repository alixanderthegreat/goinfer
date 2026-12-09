- **cuda: CUDA graphs for Qwen4-MoE decode (`GOINFER_CUDA_GRAPHS`, goinfer #150).** Qwen4-MoE was excluded from graphs; it now
  captures each run of static steps (the hyper-connection mixers, the Gated-DeltaNet layers, the QSA projections, the MoE),
  across layer boundaries, as one graph, and runs the steps bound to the token (the n-gram block, each QSA layer's rotation,
  indexer and attention) live between them; the final mixer and LM head are one more graph. Each layer-split range captures its
  own. A tiny model's split token goes from 322 launches to 22 plus seven replays, bit-identical to live on every decode path.
  Opt-in, behind the same tenancy gate and startup self-test as every family. Off, the launches are the same, the indexer's
  query projection issued before the rotation instead of after it (it shares no buffer with it: no bit changes).
