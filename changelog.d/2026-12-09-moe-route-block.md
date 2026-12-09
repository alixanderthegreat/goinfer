- **CUDA: the MoE router runs on a block.** `moe_route` and the Qwen4 prefill's `q4_route_rows` route on 256 threads
  with their scratch in shared memory, bit-identical to the one-thread router they replace: `moe_route` at 256 experts,
  top 8, takes ~11 µs a call against ~30 µs, once a layer each decode step. A MoE model other than gpt-oss no longer
  reserves the router's local-memory pool (132 MiB on an RTX 2070 SUPER, 178 MiB on an RTX 5060 Ti) before its
  plan, so that memory goes to the context and the expert cache.
