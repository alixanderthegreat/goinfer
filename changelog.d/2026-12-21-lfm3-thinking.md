- **serve: LFM3's thinking is recognised: its reasoning reaches `reasoning_content`, and `enable_thinking: false` turns it off.** LFM3's
  template writes the switch differently from Qwen3's (on by default; a bare `<think>` or an empty `<think></think>` ends the prompt), so
  it loaded as "thinking: unmanaged": the model's `<think>…</think>` came back inside the answer, and no request could turn it off. An
  earlier answer in a conversation is still rendered without the empty `<think></think>` LFM3's template puts before it.
