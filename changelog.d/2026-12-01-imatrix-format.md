- **Importance matrices, read and written in Go.** `internal/runtime/imatrix` reads and writes llama.cpp's GGUF imatrix
  format (`in_sum2`, `counts`, `in_sum`, the per-tensor statistics and their schema). A file `llama-imatrix` wrote
  comes back byte-for-byte when this package writes it. `cmd/imatrix` summarizes one (`stat`), exports each weight's
  per-column profile in bins as JSON (`export`), compares two (`diff`), and copies one through the writer (`copy`). It is
  the first part of importance-matrix support; collecting a matrix in goinfer's forward pass and using one when
  quantizing come next.
