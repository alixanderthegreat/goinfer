- **A Qwen4-MoE load holds far less host memory.** The weight build collects each layer's f32 widening before the next
  layer, so the heap no longer climbs to about twice the finished weights; a CUDA build plans the routed experts and
  streams them to the device in staging blocks instead of packing a host copy of each range's experts first; and
  `GOINFER_RESIDENT_RELEASE_HOST` now covers Qwen4-MoE, dropping the host copy of its experts and projections once the
  device holds them (the n-gram table, embedding and LM head stay).
