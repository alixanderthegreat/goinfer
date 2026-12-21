package chat

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func loadLFM3(t *testing.T) (*Template, thinkGolden) {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join("..", "testdata", "chat_think_goldens", "lfm3.json"))
	if err != nil {
		t.Fatal(err)
	}
	var g thinkGolden
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatal(err)
	}
	tmpl, err := Detect(Meta{ChatTemplate: g.ChatTemplate, HasToken: func(s string) bool { return s == "<|startoftext|>" }})
	if err != nil {
		t.Fatalf("Detect: %v", err)
	}
	return tmpl, g
}

// TestLFM3_matchesTemplate: LFM3's thinking control is recognised from its real template (enable_thinking defaults on,
// and the generation prompt opens a bare "<think>" or writes "<think></think>"), and each setting renders what the
// template renders (scripts/lfm3/chat_goldens.py). One departure is pinned: the template writes an empty "<think></think>"
// before each earlier answer, which goinfer's ChatML history does not yet.
func TestLFM3_matchesTemplate(t *testing.T) {
	tmpl, g := loadLFM3(t)
	r := tmpl.Reasoning()
	if r == nil || !r.DefaultOn() {
		t.Fatalf("thinking control not recognised (or not default-on) from LFM3's template: %+v", r)
	}
	ran := 0
	for _, c := range g.Cases {
		system, turns := convTurns(c.Conv)
		got, want := tmpl.WithThinking(goldenMode[c.Mode]).Render(system, turns), c.Prompt
		if c.Conv == "multi" {
			want = strings.Replace(want, "assistant\n<think></think>Hello!", "assistant\nHello!", 1)
		}
		ran++
		if got != want {
			t.Errorf("%s enable_thinking=%s:\n got %q\nwant %q", c.Conv, c.Mode, got, want)
		}
	}
	if ran != 9 {
		t.Fatalf("ran %d cases, want 9", ran)
	}
}

// TestLFM3_splitsReasoning: the prompt opens the think block, so a reply is reasoning up to "</think>" and the answer
// after it; with thinking off the prompt closes the block, and the reply is all answer.
func TestLFM3_splitsReasoning(t *testing.T) {
	tmpl, _ := loadLFM3(t)
	if rs, c := tmpl.WithThinking(ThinkTemplate).SplitThink("The user greets me.</think>Hello there!"); rs != "The user greets me." || c != "Hello there!" {
		t.Errorf("thinking on: reasoning %q, content %q", rs, c)
	}
	if rs, c := tmpl.WithThinking(ThinkOff).SplitThink("Hello there!"); rs != "" || c != "Hello there!" {
		t.Errorf("thinking off: reasoning %q, content %q", rs, c)
	}
}
