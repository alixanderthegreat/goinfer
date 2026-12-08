package serveapp

import (
	"encoding/json"
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/chat"
	"github.com/townsendmerino/goinfer/tokenizer"
)

// A tool request is rendered with thinking off only when a tool grammar governs the reply from token 1: tool_choice names a
// function or is required, on a template whose call form is constrainable (or one tool under auto on a turn that does not
// think). A template with no constrainable form (Qwen4, a Qwen3.5 under -tool-format template) post-checks a must-call turn
// and keeps its thinking; a lone tool under auto on a turn that may think gets auto's lazy union and keeps it too.
func TestOpenAIToolTurn_thinkingOffOnlyWhenTheCallIsConstrained(t *testing.T) {
	one := slices.Clone(qwenToolsForTest)
	two := append(slices.Clone(one), chat.Tool{Name: "search", Parameters: json.RawMessage(`{"type":"object"}`)})
	nine := templateFromGolden(t, "qwen3.5-9b").WithThinking(chat.ThinkTemplate)
	models := map[string]*loadedModel{
		"qwen3.5 hermes":   {modelIdentity: modelIdentity{tmpl: nine.WithToolFormat(chat.ToolFormatHermes)}},
		"qwen3.5 template": {modelIdentity: modelIdentity{tmpl: nine.WithToolFormat(chat.ToolFormatTemplate)}},
		"qwen4":            {modelIdentity: modelIdentity{tmpl: chat.Qwen4()}},
		"chatml, no think": {modelIdentity: modelIdentity{tmpl: chat.ChatML()}},
	}
	for name, lm := range models {
		if lm.templateFor(thinkSettings{}).PromptOpensThink() != (name != "chatml, no think") {
			t.Fatalf("setup: %s opens a think block: %v", name, lm.templateFor(thinkSettings{}).PromptOpensThink())
		}
	}
	named := `{"type":"function","function":{"name":"get_weather"}}`
	off := thinkSettings{Explicit: true, Mode: chat.ThinkOff}
	cases := []struct {
		model, choice string
		ts            thinkSettings
		tools         []chat.Tool
		thinks        bool   // the prompt the turn is rendered with opens a think block
		forced        string // wirecore.ForcedTool's pick, "" for none
	}{
		// A constrainable template: a must-call choice is a grammar from token 1, so thinking is off; auto keeps it.
		{"qwen3.5 hermes", ``, thinkSettings{}, one, true, ""},
		{"qwen3.5 hermes", `"auto"`, thinkSettings{}, one, true, ""},
		{"qwen3.5 hermes", `"auto"`, thinkSettings{}, two, true, ""},
		{"qwen3.5 hermes", `"required"`, thinkSettings{}, one, false, "get_weather"},
		{"qwen3.5 hermes", `"required"`, thinkSettings{}, two, false, ""},
		{"qwen3.5 hermes", named, thinkSettings{}, two, false, "get_weather"},
		// A turn the request already turned thinking off for keeps the lone-tool convenience.
		{"qwen3.5 hermes", `"auto"`, off, one, false, "get_weather"},
		// No constrainable form: nothing governs token 1, so every choice keeps its thinking.
		{"qwen3.5 template", `"auto"`, thinkSettings{}, one, true, ""},
		{"qwen3.5 template", `"required"`, thinkSettings{}, one, true, "get_weather"},
		{"qwen3.5 template", `"required"`, thinkSettings{}, two, true, ""},
		{"qwen4", ``, thinkSettings{}, one, true, ""},
		{"qwen4", `"auto"`, thinkSettings{}, one, true, ""},
		{"qwen4", `"required"`, thinkSettings{}, one, true, "get_weather"},
		{"qwen4", `"required"`, thinkSettings{}, two, true, ""},
		// A model that does not think keeps the lone-tool convenience, as before.
		{"chatml, no think", `"auto"`, thinkSettings{}, one, false, "get_weather"},
	}
	for _, c := range cases {
		var choice json.RawMessage
		if c.choice != "" {
			choice = json.RawMessage(c.choice)
		}
		turns := []chat.Turn{{Role: "user", Content: "Weather in Paris?"}}
		tm, tc := models[c.model].openAIToolTurn(c.ts, choice, c.tools, turns)
		forced := ""
		if tc.forced != nil {
			forced = tc.forced.Name
		}
		if tm.PromptOpensThink() != c.thinks || forced != c.forced {
			t.Errorf("%s, tool_choice %s, %d tool(s), %+v: thinks %v forced %q; want thinks %v forced %q",
				c.model, c.choice, len(c.tools), c.ts, tm.PromptOpensThink(), forced, c.thinks, c.forced)
		}
	}
}

// The decode side of the same rule on a constrainable template: a lone tool under auto on a thinking turn is not a grammar
// from token 1 but auto's lazy union, armed at the call opener, so the reasoning before it is decoded freely.
func TestOpenAIToolTurn_loneToolOnAThinkingTurnArmsTheLazyUnion(t *testing.T) {
	prevE, prevA := toolUnionEnabled, toolUnionAuto
	toolUnionEnabled, toolUnionAuto = true, true
	t.Cleanup(func() { toolUnionEnabled, toolUnionAuto = prevE, prevA })
	lm := &loadedModel{modelIdentity: modelIdentity{tmpl: templateFromGolden(t, "qwen3.5-9b").WithThinking(chat.ThinkTemplate),
		vocab: 32, tk: &tokenizer.Tokenizer{}}}
	turns := []chat.Turn{{Role: "user", Content: "Weather in Paris?"}}
	_, tc := lm.openAIToolTurn(thinkSettings{}, json.RawMessage(`"auto"`), qwenToolsForTest, turns)
	var gr genRequest
	if err := constrainForcedTool(lm, &gr, tc.forced, tc.named, tc.union, qwenToolsForTest); err != nil {
		t.Fatal(err)
	}
	if gr.masker != nil || gr.sp.LogitProcessor == nil || gr.sp.LogitProcessorGate == nil {
		t.Errorf("lone tool under auto on a thinking turn: masker %v, lazy processor %v; want the lazy union only", gr.masker != nil, gr.sp.LogitProcessor != nil)
	}
}
