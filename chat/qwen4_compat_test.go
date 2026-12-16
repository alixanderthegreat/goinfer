package chat

import (
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

type qwen4Golden struct {
	ChatTemplate string `json:"chat_template"`
	Cases        []struct {
		Name   string `json:"name"`
		Kwargs struct {
			EnableThinking  *bool  `json:"enable_thinking"`
			ReasoningEffort string `json:"reasoning_effort"`
		} `json:"kwargs"`
		Messages []struct {
			Role       string `json:"role"`
			Content    string `json:"content"`
			Reasoning  string `json:"reasoning_content"`
			ToolCallID string `json:"tool_call_id"`
			ToolCalls  []struct {
				ID       string `json:"id"`
				Function struct {
					Name      string          `json:"name"`
					Arguments json.RawMessage `json:"arguments"`
				} `json:"function"`
			} `json:"tool_calls"`
		} `json:"messages"`
		Tools []struct {
			Function struct {
				Name        string          `json:"name"`
				Description string          `json:"description"`
				Parameters  json.RawMessage `json:"parameters"`
			} `json:"function"`
		} `json:"tools"`
		Prompt   string `json:"prompt"`
		Segments []struct {
			Text    string `json:"text"`
			Special bool   `json:"special"`
		} `json:"segments"`
	} `json:"cases"`
}

func loadQwen4Golden(t *testing.T) qwen4Golden {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join("..", "testdata", "chat_think_goldens", "qwen4.json"))
	if err != nil {
		t.Fatal(err)
	}
	var g qwen4Golden
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatal(err)
	}
	return g
}

// TestQwen4_matchesCompatTemplate pins the Qwen4 renderer to the checkpoint's two references (scripts/qwen4/chat_goldens.py):
// the compatibility Jinja template's string, byte for byte, and the reference encoder's segments, each with its
// control-token flag, so EncodeSegments tokenizes a prompt as the encoder does. The cases reach every branch: the effort
// line in each thinking mode and effort, a caller's system turn, tool declarations, history reasoning and its stripping,
// calls with every argument type, tool results in call order and an unresolved run left as given, and marker text in user
// content (a data segment, never a control token).
func TestQwen4_matchesCompatTemplate(t *testing.T) {
	g := loadQwen4Golden(t)
	base, err := Detect(Meta{ChatTemplate: g.ChatTemplate})
	if err != nil || base.Name() != "qwen4" {
		t.Fatalf("Detect on Qwen4's template: %v, %v", nameOf(base), err)
	}
	if len(g.Cases) < 14 {
		t.Fatalf("only %d golden cases", len(g.Cases))
	}
	for _, c := range g.Cases {
		tm := base
		if on := c.Kwargs.EnableThinking; on != nil {
			tm = tm.WithThinking(map[bool]ThinkMode{true: ThinkOn, false: ThinkOff}[*on])
		}
		if e := c.Kwargs.ReasoningEffort; e != "" {
			tm = tm.WithReasoningEffort(e)
		}
		system, turns := "", []Turn(nil)
		for i, m := range c.Messages {
			switch m.Role {
			case "system":
				if i != 0 {
					t.Fatalf("%s: a system message past the first", c.Name)
				}
				system = m.Content
			case "assistant":
				tu := Turn{Role: "assistant", Content: m.Content, Reasoning: m.Reasoning}
				for _, tc := range m.ToolCalls {
					tu.ToolCalls = append(tu.ToolCalls, ToolCall{ID: tc.ID, Name: tc.Function.Name, Arguments: tc.Function.Arguments})
				}
				turns = append(turns, tu)
			default:
				turns = append(turns, Turn{Role: m.Role, Content: m.Content, ToolCallID: m.ToolCallID})
			}
		}
		var tools []Tool
		for _, tl := range c.Tools {
			tools = append(tools, Tool{Name: tl.Function.Name, Description: tl.Function.Description, Parameters: tl.Function.Parameters})
		}
		segs := tm.RenderToolsSegments(system, turns, tools)
		var got strings.Builder
		for _, s := range segs {
			got.WriteString(s.Text)
		}
		if got.String() != c.Prompt {
			t.Errorf("%s: string differs from the template's\n got  %q\n want %q", c.Name, got.String(), c.Prompt)
			continue
		}
		var want []Segment
		for _, s := range c.Segments {
			if s.Text != "" { // the encoder keeps a data segment its stripping emptied; it tokenizes to nothing
				want = append(want, Segment{Text: s.Text, Special: s.Special})
			}
		}
		if !slices.Equal(coalesceSpecial(segs), coalesceSpecial(want)) {
			t.Errorf("%s: segments differ from the encoder's\n got  %+v\n want %+v", c.Name, segs, want)
		}
	}
}

// "medium", a level the reference encoder lacks, renders as "high"; thinking off wins over any effort; a reply may end at
// either of generation_config's eos tokens.
func TestQwen4_effortsAndStops(t *testing.T) {
	line := func(tm *Template) string {
		_, after, _ := strings.Cut(tm.Render("", []Turn{{Role: "user", Content: "q"}}), "Reasoning effort is set to ")
		eff, _, _ := strings.Cut(after, ".")
		return eff
	}
	tm := Qwen4()
	for effort, want := range map[string]string{"": "high", "low": "low", "medium": "high", "high": "high", "xhigh": "xhigh", "XHIGH": "xhigh", "bogus": "high"} {
		if got := line(tm.WithReasoningEffort(effort)); got != want {
			t.Errorf("effort %q: prompt says %q, want %q", effort, got, want)
		}
	}
	if err := tm.CheckReasoningEffort("medium"); err != nil {
		t.Errorf("medium refused: %v", err)
	}
	if got := line(tm.WithReasoningEffort("xhigh").WithThinking(ThinkOff)); got != "off" {
		t.Errorf("thinking off over effort xhigh: %q", got)
	}
	if got := tm.Stops().Strings; !slices.Contains(got, "<|im_end|>") || !slices.Contains(got, "<|endoftext|>") {
		t.Errorf("stops %q", got)
	}
	if tm.WithToolFormat(ToolFormatHermes) != tm {
		t.Error("qwen4 has one tool form: -tool-format must not change it")
	}
}
