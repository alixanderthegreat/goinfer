package serveapp

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// TestLoadVisionTower_speechModelsDontCount: a Whisper directory served beside one chat model doesn't count against
// -vision's one-model rule, since a tower can't attach to a speech model. -vision then fails past the count check
// (the empty vision dir loads nothing) with a different error. The control serves two chat models and is refused.
func TestLoadVisionTower_speechModelsDontCount(t *testing.T) {
	whisper := t.TempDir()
	if err := os.WriteFile(filepath.Join(whisper, "config.json"), []byte(`{"model_type":"whisper"}`), 0o644); err != nil {
		t.Fatal(err)
	}
	if !isWhisperDir(whisper) {
		t.Fatal("test setup: the fixture isn't recognised as a Whisper directory")
	}
	chat := filepath.Join(t.TempDir(), "chat.gguf")
	for _, c := range []struct {
		name    string
		models  modelFlag
		refused bool
	}{
		{"one chat model and Whisper", modelFlag{{name: "chat", path: chat}, {name: "small.en", path: whisper}}, false},
		{"two chat models (control)", modelFlag{{name: "a", path: chat}, {name: "b", path: chat}}, true},
	} {
		err := (&server{}).loadVisionTower(config{models: c.models, visionPath: t.TempDir()})
		if err == nil {
			t.Errorf("%s: an empty vision dir loaded", c.name)
			continue
		}
		if refused := strings.Contains(err.Error(), "needs exactly one --model"); refused != c.refused {
			t.Errorf("%s: refused by the count %v, want %v: %v", c.name, refused, c.refused, err)
		}
	}
}
