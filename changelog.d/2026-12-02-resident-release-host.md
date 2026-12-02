- **CUDA: `GOINFER_RESIDENT_RELEASE_HOST` drops a resident model's host layer matrices (#48).** A direct load reads every
  tensor into the Go heap, and the resident build uploads its own device copy, so the host matrices were kept only for a CPU
  fallback (~16 GB on a 27B q4k). With the knob, a successful CUDA build drops them (`internal/runtime/hostrelease`); the
  embedding, LM head, MTP head and norms stay, and a CPU forward fails with `hostrelease.ErrReleased` instead of running.
  Dense and Qwen3.5/3.8 hybrid layers only; experts and other mixers keep their host copy.
