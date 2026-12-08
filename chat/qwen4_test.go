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

// TestQwen4_matchesReferences pins the Qwen4 renderer to the checkpoint's two references (scripts/qwen4/chat_goldens.py):
// the compatibility Jinja template's string, byte for byte, and the reference encoder's segments, each with its
// control-token flag, so EncodeSegments tokenizes a prompt as the encoder does. The cases reach every branch: the effort
// line in each thinking mode and effort, a caller's system turn, tool declarations, history reasoning and its stripping,
// calls with every argument type, tool results in call order and an unresolved run left as given, and marker text in user
// content (a data segment, never a control token).
func TestQwen4_matchesReferences(t *testing.T) {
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
		if e := c.Kwargs.ReasoningEffort; e == "xhigh" {
			tm = tm.qwen4With(e, tm.think) // no OpenAI effort maps to it
		} else if e != "" {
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
		if !slices.Equal(segs, want) {
			t.Errorf("%s: segments differ from the encoder's\n got  %+v\n want %+v", c.Name, segs, want)
		}
	}
}

// An OpenAI client sends a call's arguments as a JSON string; the encoder parses it, so it renders as the object does.
func TestQwen4_stringArgumentsRenderAsObject(t *testing.T) {
	obj := json.RawMessage(`{"city":"Paris","days":3}`)
	str, _ := json.Marshal(string(obj))
	render := func(args json.RawMessage) string {
		turns := []Turn{{Role: "user", Content: "q"}, {Role: "assistant", ToolCalls: []ToolCall{{ID: "c", Name: "w", Arguments: args}}}}
		return Qwen4().Render("", turns)
	}
	got, want := render(str), render(obj)
	if got != want || !strings.Contains(want, "<parameter=days>\n3\n</parameter>") {
		t.Errorf("string arguments:\n%q\nobject arguments:\n%q", got, want)
	}
}

// A Qwen4 reply is read back as serve reads it: reasoning up to </think> (the prompt opens the block), then the answer,
// then XML tool calls typed by the declared schema; with thinking off the prompt closes the block and nothing is reasoning.
func TestQwen4_replyParsing(t *testing.T) {
	tm := Qwen4()
	if !tm.SupportsTools() || !tm.UsesNativeTools() || !tm.PromptOpensThink() || !tm.ThinkingPossible() {
		t.Fatalf("qwen4: tools %v native %v opens %v thinking %v", tm.SupportsTools(), tm.UsesNativeTools(), tm.PromptOpensThink(), tm.ThinkingPossible())
	}
	if tm.WithToolFormat(ToolFormatHermes) != tm {
		t.Error("qwen4 has one tool form: -tool-format must not change it")
	}
	reply := "The user wants weather.</think>Checking.<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n" +
		"<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>"
	reasoning, content := tm.SplitThink(reply)
	if reasoning != "The user wants weather." || !strings.HasPrefix(content, "Checking.<tool_call>") {
		t.Fatalf("split: %q / %q", reasoning, content)
	}
	tools := []Tool{{Name: "get_weather", Parameters: json.RawMessage(`{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}}}`)}}
	calls, lead := tm.ParseToolCallsFor(content, tools)
	if len(calls) != 1 || calls[0].Name != "get_weather" || string(calls[0].Arguments) != `{"city":"Paris","days":3}` || lead != "Checking." {
		t.Fatalf("calls %+v lead %q", calls, lead)
	}
	if opener, ok := tm.ToolCallOpener(); !ok || opener != "<tool_call>" {
		t.Errorf("opener %q %v", opener, ok)
	}
	off := tm.WithThinking(ThinkOff)
	if off.PromptOpensThink() || off.ThinkingPossible() || !strings.HasSuffix(off.Render("", []Turn{{Role: "user", Content: "q"}}), "<think></think>") {
		t.Error("thinking off: the prompt closes the think block and no reply text is reasoning")
	}
	if r, c := off.SplitThink("plain answer"); r != "" || c != "plain answer" {
		t.Errorf("off split: %q / %q", r, c)
	}
	if !slices.Contains(tm.Stops().Strings, "<|im_end|>") || !slices.Contains(tm.Stops().Strings, "<|endoftext|>") {
		t.Errorf("stops %q", tm.Stops().Strings)
	}
}

// An OpenAI reasoning_effort maps to Qwen4's levels (no medium: the template default, high), and "asis" thinking renders the
// template's own prompt, since the protocol has no prompt without an effort line.
func TestQwen4_effortAndModes(t *testing.T) {
	line := func(tm *Template) string {
		p := tm.Render("", []Turn{{Role: "user", Content: "q"}})
		_, after, _ := strings.Cut(p, qwen4Fingerprint)
		eff, _, _ := strings.Cut(after, ".")
		return eff
	}
	tm := Qwen4()
	for effort, want := range map[string]string{"": "high", "low": "low", "medium": "high", "high": "high", "xhigh": "xhigh", "XHIGH": "xhigh", "bogus": "high"} {
		if got := line(tm.WithReasoningEffort(effort)); got != want {
			t.Errorf("effort %q: prompt says %q, want %q", effort, got, want)
		}
	}
	if got := line(tm.WithReasoningEffort("xhigh").WithThinking(ThinkOff)); got != "off" {
		t.Errorf("thinking off over effort xhigh: %q", got)
	}
	if got := line(tm.WithReasoningEffort("low").WithThinking(ThinkOff)); got != "off" {
		t.Errorf("thinking off over effort low: %q", got)
	}
	if got := line(tm.WithThinking(ThinkOff).WithThinking(ThinkOn).WithReasoningEffort("low")); got != "low" {
		t.Errorf("on then low: %q", got)
	}
	if asis := tm.WithThinking(ThinkAsIs); asis.ThinkMode() != ThinkTemplate || line(asis) != "high" {
		t.Errorf("asis: mode %v, effort %q", asis.ThinkMode(), line(asis))
	}
}
