- **`/v1/systemone` takes a `rerank` question.** A Qwen3-Reranker-style model scores a passage against the request's
  `state` as the query: the reranker's own prompt (its system message, then `<Instruct>`, `<Query>`, `<Document>`) in
  the model's chat template with thinking off, read at the `no`/`yes` tokens in one prefill, no decode. `instructions`
  is the passage, the optional `criteria` the task; the answer is `relevance`, P(yes). A search's candidates go as one
  request, so they share the query's prefix. A tokenizer without single-token `yes`/`no` refuses only `rerank`.
