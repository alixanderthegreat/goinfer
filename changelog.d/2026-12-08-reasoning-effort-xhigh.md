- **`reasoning_effort: "xhigh"` is accepted.** Qwen4 writes it on its effort line, Inkling 2 takes it as its highest
  level (0.99), and gpt-oss maps it to its highest, `high`. On every other model it changes nothing, as any effort does;
  an unrecognised value is still ignored, never a 400. `goinfer-chat --reasoning-effort` and `/effort` take it too.
