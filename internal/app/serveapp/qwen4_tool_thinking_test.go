package serveapp

import (
	"encoding/json"
	"io"
	"net/http"
	"slices"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/chat"
)

// qwen4Script makes lm answer every request with text (control tokens included) and returns the prompts it was served.
func qwen4Script(t *testing.T, lm *loadedModel, text string) *[][]int {
	t.Helper()
	ids, err := lm.tk.EncodeSegments([]chat.Segment{{Text: text, Special: true}}, false)
	if err != nil {
		t.Fatal(err)
	}
	var prompts [][]int
	lm.onScripted = func(p []int) { prompts = append(prompts, slices.Clone(p)) }
	lm.fakeEngine = scriptedEngine{lm}
	lm.scripted = ids
	return &prompts
}

// One tool, as an agent client sends it, through the real handlers on the tiny Qwen4-MoE model. Qwen4's XML call form has no
// grammar, so nothing constrains the reply's first token whatever tool_choice says: under no tool_choice, auto and required
// the turn keeps its thinking. The prompt served is the Qwen4 rendering at the default effort with its open think block, not
// the effort-off one, and the reply's reasoning comes back as reasoning_content beside the call. A request that turns
// thinking off still gets the effort-off prompt.
func TestServe_qwen4LoneToolKeepsThinking(t *testing.T) {
	url, lm, _ := qwen4Serve(t, qwen4ServeCheckpoint(t, true))
	tool := map[string]any{"type": "function", "function": map[string]any{"name": "get_weather", "description": "Weather for a city",
		"parameters": map[string]any{"type": "object", "properties": map[string]any{"city": map[string]any{"type": "string"}}, "required": []string{"city"}}}}
	chatTools := []chat.Tool{{Name: "get_weather", Description: "Weather for a city",
		Parameters: json.RawMessage(`{"properties":{"city":{"type":"string"}},"required":["city"],"type":"object"}`)}}
	chatTools[0].Definition, _ = json.Marshal(tool["function"]) // declared as the client sent it, key order included
	userTurn := []chat.Turn{{Role: "user", Content: "Weather in Paris?"}}
	render := func(tm *chat.Template) []int {
		ids, err := lm.tk.EncodeSegments(tm.RenderToolsSegments("", userTurn, chatTools), false)
		if err != nil {
			t.Fatal(err)
		}
		return ids
	}
	thinking, thinkingOff := render(chat.Qwen4()), render(chat.Qwen4().WithThinking(chat.ThinkOff))
	if slices.Equal(thinking, thinkingOff) {
		t.Fatal("setup: the thinking and effort-off renderings are equal")
	}
	prompts := qwen4Script(t, lm, "The user wants weather.</think><tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call><|im_end|>")
	body := func(choice any, extra map[string]any) map[string]any {
		b := map[string]any{"model": "tiny", "max_tokens": 200, "temperature": 0, "tools": []any{tool},
			"messages": []any{map[string]any{"role": "user", "content": "Weather in Paris?"}}}
		if choice != nil {
			b["tool_choice"] = choice
		}
		for k, v := range extra {
			b[k] = v
		}
		return b
	}

	for _, choice := range []any{nil, "auto", "required"} {
		*prompts = nil
		c, msg := choice0(t, qwen4Post(t, url, body(choice, nil))[0])
		calls, _ := msg["tool_calls"].([]any)
		if len(*prompts) != 1 || !slices.Equal((*prompts)[0], thinking) {
			got := ""
			if len(*prompts) == 1 {
				got, _ = lm.tk.Decode((*prompts)[0])
			}
			t.Errorf("tool_choice %v: served prompt\n%q\nwant the thinking rendering", choice, got)
		}
		if len(calls) != 1 || c["finish_reason"] != "tool_calls" || msg["reasoning_content"] != "The user wants weather." {
			t.Errorf("tool_choice %v: reply %v; want the call and its reasoning", choice, c)
		}
	}

	*prompts = nil
	qwen4Post(t, url, body("auto", map[string]any{"chat_template_kwargs": map[string]any{"enable_thinking": false}}))
	if len(*prompts) != 1 || !slices.Equal((*prompts)[0], thinkingOff) {
		t.Error("a request that turns thinking off must get the effort-off rendering")
	}
}

// reasoning_effort "xhigh" reaches Qwen4's effort line through the real handlers, on chat completions (with and without tools)
// and as reasoning.effort on /v1/responses; the efforts Qwen4 has no level for map as before.
func TestServe_qwen4ReasoningEffortXhigh(t *testing.T) {
	url, lm, _ := qwen4Serve(t, qwen4ServeCheckpoint(t, true))
	prompts := qwen4Script(t, lm, "Thinking.</think>Hello.<|im_end|>")
	line := func() string {
		t.Helper()
		if len(*prompts) != 1 {
			t.Fatalf("%d prompts served, want 1", len(*prompts))
		}
		p, _ := lm.tk.Decode((*prompts)[0])
		_, after, ok := strings.Cut(p, "Reasoning effort is set to ")
		eff, _, _ := strings.Cut(after, ".")
		if !ok {
			t.Fatalf("no effort line in %q", p)
		}
		return eff
	}
	user := []any{map[string]any{"role": "user", "content": "hi"}}
	tool := map[string]any{"type": "function", "function": map[string]any{"name": "search", "parameters": map[string]any{"type": "object"}}}
	for _, c := range []struct {
		effort, want string
		tools        bool
	}{
		{"xhigh", "xhigh", false}, {"XHIGH", "xhigh", false}, {"xhigh", "xhigh", true},
		{"high", "high", false}, {"medium", "high", false}, {"low", "low", false}, {"bogus", "high", false},
	} {
		*prompts = nil
		b := map[string]any{"model": "tiny", "max_tokens": 200, "temperature": 0, "reasoning_effort": c.effort, "messages": user}
		if c.tools {
			b["tools"] = []any{tool}
		}
		_, msg := choice0(t, qwen4Post(t, url, b)[0])
		if got := line(); got != c.want || msg["reasoning_content"] != "Thinking." {
			t.Errorf("reasoning_effort %q (tools %v): effort line %q, reasoning %v; want %q", c.effort, c.tools, got, msg["reasoning_content"], c.want)
		}
	}

	*prompts = nil
	raw, _ := json.Marshal(map[string]any{"model": "tiny", "max_output_tokens": 200, "input": "hi", "reasoning": map[string]any{"effort": "xhigh"}})
	resp, err := http.Post(url+"/v1/responses", "application/json", strings.NewReader(string(raw)))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(resp.Body)
		t.Fatalf("/v1/responses: %d %s", resp.StatusCode, b)
	}
	if got := line(); got != "xhigh" {
		t.Errorf("/v1/responses reasoning.effort xhigh: effort line %q", got)
	}
}
