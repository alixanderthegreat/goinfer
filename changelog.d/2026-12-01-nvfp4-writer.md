- **An NVFP4 writer.** `decoder/quant` now encodes NVFP4 as well as reading it: `F32ToFP8E4M3` and `NVFP4F32ToE2M1`
  (round to nearest, ties to even, saturating), `NVFP4QuantizeRow` and `NVFP4QuantizeMatrix`, whose output loads through
  `NVFP4RowReader2D` unchanged. Without importance it is the standard recipe exactly. Given per-column importance (an
  imatrix's mean x²), it searches each block's E4M3 scale for the lowest weighted error, never worse than the standard
  scale. Writing a checkpoint file and a command around it come next.
