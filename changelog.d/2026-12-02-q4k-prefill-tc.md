- **CUDA: q4k prompt prefill on the tensor cores (#51).** `GOINFER_CUDA_Q4K_TC=1` runs an ordinary prompt's prefill weight GEMMs on
  `gemm_q4k_tc80` (sm_80 and newer): one exact m16n8k32 int8 dot per 32-group, folded with the rows GEMV's per-group formula. On a
  27B q4k split, a 2900-token prefill goes from 224 to 461 tok/s, and KL against BF16 is unchanged (ratio 0.995–1.004 at 512 and
  4096 tokens). Verify, HiddenLast and every other decode-identical pass keep the exact rows GEMVs. `=all` also covers those, for
  measurement only. Exact passes of more than 8 rows take the rows GEMV's 16-row activation tiles, bit-identical and ~10% faster.
