- **A tool request keeps its thinking unless its call is constrained from the first token.** Serve renders a tool turn
  with thinking off only when a tool-call grammar governs its first token: `tool_choice` names a function or is
  `required` (Anthropic `tool` / `any`) on a family with a JSON call form. A family whose calls are parsed only (Qwen4,
  Gemma 4, gpt-oss, a ChatML model under `-tool-format template`) keeps its thinking under every `tool_choice`; a
  `required` turn there is still post-checked. With one tool and `tool_choice` auto or absent, the call is forced from
  the first token only on a turn that does not think; a turn that may think gets `auto`'s constraint from the call
  opener instead, so an agent client that sends one tool no longer loses its reasoning.
