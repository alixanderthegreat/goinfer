package chat

import (
	"strings"

	"github.com/townsendmerino/goinfer/internal/chat/reasoning"
	"github.com/townsendmerino/goinfer/internal/chat/toolwire"
)

// qwen4Fingerprint is the line the Qwen4 chat template (and its reference encoder) opens every prompt with.
const qwen4Fingerprint = "Reasoning effort is set to "

// Qwen4 is the Qwen4 chat protocol (Qwen4-35B-A3B; toolwire.RenderQwen4): ChatML turns, a system turn that always states
// the reasoning effort and carries the tool declarations, a tight think block on every assistant turn, tool results as
// "tool" turns, and Qwen3.5's XML tool calls. Thinking is on at the "high" effort unless asked otherwise. A reply ends at
// <|im_end|> or <|endoftext|> (generation_config's eos_token_id).
func Qwen4() *Template {
	t := newTemplate("qwen4", []string{"<|im_end|>", "<|endoftext|>"}, nil)
	t.reason = wrapReasoning(reasoning.NewQwen4Spec())
	t.nativeTools, t.nativeByDefault = true, true
	return t.qwen4With("", ThinkTemplate)
}

// qwen4With is t with reasoning effort effort ("" for the template's default) and thinking mode m. ThinkAsIs is the
// template's own rendering: the protocol has no prompt without an effort line and a think block.
func (t *Template) qwen4With(effort string, m ThinkMode) *Template {
	if m == ThinkAsIs {
		m = ThinkTemplate
	}
	c := *t
	c.effort, c.think = effort, m
	cp := &c
	cp.render = func(system string, turns []Turn) []Segment { return cp.qwen4Segments(system, turns, nil) }
	return cp
}

// qwen4Effort is the effort the prompt states: "off" when thinking is off, else the requested one, else "high".
func (t *Template) qwen4Effort() string {
	if on, _ := t.reason.EffectiveOn(t.think); !on {
		return "off"
	}
	if t.effort != "" {
		return t.effort
	}
	return "high"
}

// qwen4EffortFor maps an OpenAI reasoning effort (NormalizeReasoningEffort's) to Qwen4's levels, which have no "medium":
// it is the template's default, "high".
func qwen4EffortFor(effort string) (string, bool) {
	switch e, _ := NormalizeReasoningEffort(effort); e {
	case "low":
		return "low", true
	case "medium", "high":
		return "high", true
	case "xhigh":
		return "xhigh", true
	}
	return "", false
}

func (t *Template) qwen4Segments(system string, turns []Turn, tools []Tool) []Segment {
	return toolwire.RenderQwen4(t.qwen4Effort(), system, toCoreTurns(turns), toCoreTools(tools))
}

// isQwen4Template reports whether a chat template is Qwen4's: ChatML markers and the effort line it opens with.
func isQwen4Template(tmpl string) bool {
	return strings.Contains(tmpl, qwen4Fingerprint) && strings.Contains(tmpl, "<|im_start|>")
}
