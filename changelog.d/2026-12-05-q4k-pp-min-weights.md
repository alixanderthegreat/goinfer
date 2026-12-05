- **CUDA: `GOINFER_CUDA_Q4K_PP_MIN_WEIGHTS` sets the persistent q4k verify shape's weight floor.** A 1 to 4 row pass of the
  per-32 q4k rows GEMV runs the persistent shape (`pp_r2m4`) on a weight of at least this many weights (N·K), the prefetching
  shape below it; the default stays 2²⁶. `=0` gives every 1 to 4 row pass the persistent shape. Every shape is bit-identical to
  decode, so only speed changes. On a 27B q4k hybrid with a 3-token MTP drafter, `=0` decoded 400 tokens in 9.29-9.33 s
  against 9.46-9.47 s at the default, output byte-identical.
