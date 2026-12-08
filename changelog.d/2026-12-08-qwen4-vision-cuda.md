- **Qwen4-MoE image turns run on the resident CUDA path.** The image prompt's m-RoPE prefill goes through the Qwen4-MoE
  batched pass (whole or chunked, and on a layer split), and decode past the image rotates at index + delta: the QSA
  indexer's query and compressed keys take the m-RoPE triples (a key at its block's first row's), and image rows carry
  their placeholder id for the n-gram layers. Text turns are unchanged.
