package serveapp

import (
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/chat"
	"github.com/townsendmerino/goinfer/decoder"
)

// TestMTPDepth_validate: a negative -mtp-depth and -mtp-depth beside -drafter are startup errors; 0 (off) and a positive
// depth on their own pass, and -drafter alone is untouched by the new checks.
func TestMTPDepth_validate(t *testing.T) {
	for _, c := range []struct {
		depth   int
		drafter string
		ok      bool
	}{
		{0, "", true}, {1, "", true}, {3, "", true}, {-1, "", false},
		{3, "d", false}, {0, "d", true},
	} {
		// A bare config fails other required flags; only whether an -mtp-depth refusal appears is this test's.
		err := (&config{mtpDepth: c.depth, drafter: c.drafter}).validate()
		if refused := err != nil && strings.Contains(err.Error(), "-mtp-depth"); refused == c.ok {
			t.Errorf("-mtp-depth %d -drafter %q: err %v, want an -mtp-depth refusal %v", c.depth, c.drafter, err, !c.ok)
		}
	}
}

// TestAttachMTPHead_declinesWithoutResident: -mtp-depth on a model with no resident GPU path fails startup and names
// why, and leaves the model without a drafter, as --drafter does. Serving at 1x without a word is the outcome to avoid:
// drafting is lossless, so nothing in the replies would show it never engaged.
func TestAttachMTPHead_declinesWithoutResident(t *testing.T) {
	lm := &loadedModel{modelIdentity: modelIdentity{name: "test"}} // no model: not block-spec capable
	err := attachMTPHead(lm, 3)
	if err == nil {
		t.Fatal("attachMTPHead succeeded with no resident model: it must decline")
	}
	if !strings.Contains(err.Error(), "resident") {
		t.Errorf("decline should name the resident requirement, got: %v", err)
	}
	if lm.blockSpec != nil || lm.mtpDepth != 0 {
		t.Errorf("declined attach left blockSpec %v, mtpDepth %d", lm.blockSpec, lm.mtpDepth)
	}
}

// TestWarnThinkingTemplate_notForTheModelsOwnHead: the thinking warning is about pretrained drafters, which learned from
// non-thinking output. The model's own MTP head learned from the model, thinking included, so it does not warn. The
// control is the same model and template with a pretrained drafter, which does.
func TestWarnThinkingTemplate_notForTheModelsOwnHead(t *testing.T) {
	nine := templateFromGolden(t, "qwen3.5-9b")
	tmpl := nine.WithThinking(chat.ThinkOn)
	pretrained := &loadedModel{modelIdentity: modelIdentity{name: "x", tmpl: tmpl}, modelSpecConfig: modelSpecConfig{blockSpec: &fakeDrafter{}}}
	if !warnThinkingTemplate(pretrained) {
		t.Fatal("control: a pretrained drafter beside a thinking template no longer warns")
	}
	own := &loadedModel{modelIdentity: modelIdentity{name: "x", tmpl: tmpl}, modelSpecConfig: modelSpecConfig{blockSpec: &fakeDrafter{}, mtpDepth: 3}}
	if warnThinkingTemplate(own) {
		t.Error("the model's own MTP head warned about thinking")
	}
}

// TestWithKnob_copies: -mtp-depth sets GOINFER_MTP on one model's load options without writing into the Knobs a server
// may share across the models it loads.
func TestWithKnob_copies(t *testing.T) {
	shared := &decoder.Knobs{"GOINFER_PREFILL_CHUNK": "256"}
	got := withKnob(shared, "GOINFER_MTP", "1")
	if (*got)["GOINFER_MTP"] != "1" || (*got)["GOINFER_PREFILL_CHUNK"] != "256" {
		t.Errorf("withKnob: got %v, want the shared knobs plus GOINFER_MTP=1", *got)
	}
	if _, set := (*shared)["GOINFER_MTP"]; set || len(*shared) != 1 {
		t.Errorf("withKnob wrote into the shared knobs: %v", *shared)
	}
	if fresh := withKnob(nil, "GOINFER_MTP", "1"); len(*fresh) != 1 || (*fresh)["GOINFER_MTP"] != "1" {
		t.Errorf("withKnob(nil): got %v, want only GOINFER_MTP=1", *fresh)
	}
}
