package toolwire

import (
	"slices"
	"strings"
	"unicode"

	"github.com/townsendmerino/goinfer/internal/chat/chatcore"
)

// Qwen4 control markers.
const (
	q4Start = "<|im_start|>"
	q4End   = "<|im_end|>"
)

// Qwen4Efforts are the reasoning efforts the Qwen4 chat encoder writes into its system turn ("Reasoning effort is set to
// <effort>."); "off" is thinking off.
var Qwen4Efforts = []string{"xhigh", "high", "low", "off"}

// RenderQwen4 renders a conversation in the Qwen4 chat protocol, segment for segment as the checkpoint's reference encoder
// (encoding_qwen4.py, Qwen4ChatEncoder.encode) builds it: a Special segment is one it tokenizes with control tokens
// recognised, a plain one is data. Tokenizing each segment on its own (tokenizer.EncodeSegments) gives the encoder's ids,
// which a whole-string tokenization of the compatibility Jinja template does not always reproduce. Concatenated, the
// segments are that template's string.
//
// effort is one of Qwen4Efforts. The effort line opens a system turn that also carries the tool declarations; a caller's
// system prompt is a system turn of its own after it. Every assistant turn of the history keeps its reasoning (the
// encoder's preserve_thinking default) in a tight <think>…</think> block, both stripped; tool calls follow the content
// directly. A run of tool results is put in the order of the calls it answers when every result names a call of the
// preceding assistant turn (Turn.ToolCallID), and left as given otherwise. The generation prompt ends inside an open think
// block, or with an empty closed one when effort is "off".
func RenderQwen4(effort, system string, turns []chatcore.Turn, tools []chatcore.Tool) []chatcore.Segment {
	var b chatcore.SegBuf
	sp := func(s string) { b.Sp(s) }
	dt := func(s string) { b.Ct(s) }

	sp(q4Start + "system\n")
	dt("Reasoning effort is set to " + effort + ".")
	if len(tools) > 0 {
		sp("\n\n")
		sp("# Tools\n\nYou may call one or more functions to assist with the user query.\n\n" +
			"You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n")
		for _, tl := range tools {
			dt(qwenToolJSON(tl))
			sp("\n")
		}
		sp("</tools>\n\nIf you choose to call a function, use exactly this format:\n")
		sp("<tool_call>\n")
		dt("<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n")
		sp("</tool_call>")
	}
	sp(q4End + "\n")
	if system != "" {
		sp(q4Start + "system\n")
		dt(system)
		sp(q4End + "\n")
	}
	for _, m := range qwen4OrderToolResults(turns) {
		switch m.Role {
		case "assistant":
			sp(q4Start + "assistant\n")
			sp("<think>")
			dt(pyStrip(m.Reasoning))
			sp("</think>")
			dt(pyStrip(m.Content))
			for _, c := range m.ToolCalls {
				sp("<tool_call>\n")
				dt(qwen4CallBody(c))
				sp("</tool_call>")
			}
			sp(q4End)
			sp("\n")
		case "tool":
			sp(q4Start + "tool\n")
			dt(m.Content)
			sp("\n" + q4End + "\n")
		case "system", "developer":
			sp(q4Start + "system\n")
			dt(m.Content)
			sp(q4End + "\n")
		default:
			sp(q4Start + "user\n")
			dt(m.Content)
			sp(q4End + "\n")
		}
	}
	sp(q4Start + "assistant\n")
	sp("<think>")
	if effort == "off" {
		sp("</think>")
	}
	return b.Segs
}

// qwen4CallBody is the text between a call's <tool_call> and </tool_call>: the function, then each argument as a
// <parameter=…> block, a string value raw and any other value as Python's json.dumps writes it. Arguments may be a JSON
// object, a JSON string holding one (the OpenAI wire form), or a list of objects whose keys are taken in order.
func qwen4CallBody(c chatcore.ToolCall) string {
	var b strings.Builder
	b.WriteString("<function=" + c.Name + ">\n")
	for _, kv := range qwen4Args(c.Arguments) {
		b.WriteString("<parameter=" + kv.key + ">\n")
		if kv.val.Kind == chatcore.JStr {
			b.WriteString(kv.val.S)
		} else {
			b.WriteString(chatcore.PyDumps(kv.val))
		}
		b.WriteString("\n</parameter>\n")
	}
	b.WriteString("</function>\n")
	return b.String()
}

type qwen4Arg struct {
	key string
	val chatcore.JV
}

func qwen4Args(raw []byte) []qwen4Arg {
	v, err := chatcore.ParseJV(raw)
	if err != nil {
		return nil
	}
	if v.Kind == chatcore.JStr {
		if strings.TrimSpace(v.S) == "" {
			return nil
		}
		if v, err = chatcore.ParseJV([]byte(v.S)); err != nil {
			return nil
		}
	}
	var out []qwen4Arg
	add := func(o chatcore.JV) {
		for _, k := range o.Keys {
			out = append(out, qwen4Arg{k, o.Vals[k]})
		}
	}
	switch v.Kind {
	case chatcore.JObj:
		add(v)
	case chatcore.JArr:
		for _, el := range v.Arr {
			if el.Kind == chatcore.JObj {
				add(el)
			}
		}
	}
	return out
}

// qwen4OrderToolResults reorders each run of consecutive tool turns into the order of the preceding assistant turn's calls,
// matched by call id, when every turn of the run names one of them (the first call with an id wins); a run with a missing
// or unknown id keeps its order. The sort is stable, so two results for one call keep theirs.
func qwen4OrderToolResults(turns []chatcore.Turn) []chatcore.Turn {
	out := make([]chatcore.Turn, 0, len(turns))
	var ids map[string]int
	for i := 0; i < len(turns); {
		m := turns[i]
		if m.Role != "tool" {
			if m.Role == "assistant" {
				ids = map[string]int{}
				for pos, c := range m.ToolCalls {
					if _, dup := ids[c.ID]; c.ID != "" && !dup {
						ids[c.ID] = pos
					}
				}
			}
			out = append(out, m)
			i++
			continue
		}
		j := i
		for j < len(turns) && turns[j].Role == "tool" {
			j++
		}
		run := slices.Clone(turns[i:j])
		resolved := true
		for _, t := range run {
			if _, ok := ids[t.ToolCallID]; !ok || t.ToolCallID == "" {
				resolved = false
			}
		}
		if resolved {
			slices.SortStableFunc(run, func(a, b chatcore.Turn) int { return ids[a.ToolCallID] - ids[b.ToolCallID] })
		}
		out = append(out, run...)
		i = j
	}
	return out
}

// pyStrip is Python's str.strip(): unicode.IsSpace, and the \x1c-\x1f separators Go's does not count.
func pyStrip(s string) string {
	return strings.TrimFunc(s, func(r rune) bool { return unicode.IsSpace(r) || (r >= 0x1c && r <= 0x1f) })
}
