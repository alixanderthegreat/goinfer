- **Tools beside an image, and an image turn that resumes (Qwen4-MoE).** `/v1/chat/completions` takes `tools` with an image
  instead of answering 400: the declarations render as on a text turn, so the prompt before the image is the conversation's,
  and the reply's calls are parsed and constrained as usual. `/v1/responses` and `/v1/messages` still refuse the pair. A
  recurrent model whose prefix snapshots carry its state (Qwen4-MoE) now resumes an image turn from the snapshot of the text
  before the image, where it prefilled the whole prompt.
