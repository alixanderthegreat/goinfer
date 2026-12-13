- **Qwen4-MoE decode reads a token's n-gram rows together (CUDA).** A released checkpoint's n-gram table stays mapped from its
  file, and a decode step took its rows not yet in memory as one page fault after another. It now asks the kernel for all of
  the token's rows before reading the first. The values are the same.
