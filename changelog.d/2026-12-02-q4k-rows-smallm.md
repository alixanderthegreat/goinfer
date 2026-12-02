- **CUDA: per-32 q4k row GEMVs pick their shape by row count.** The batched q4k kernel ran two output rows a warp and eight
  activation rows a block at every width. It now runs one row a warp at 1-3 rows, four at 4, and four with eight-row blocks above.
  The lane map is decode's, so every output stays bit-identical. At a 27B's FFN shapes on 16 GB sm_120 cards: a single row runs at
  decode speed (it was ~1.4x slower), 4 rows ~18-27% faster, 16 rows ~37-39% faster.
