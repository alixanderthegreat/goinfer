package decoder

import (
	"os"
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/cpuengine"
	"github.com/townsendmerino/goinfer/tokenizer"
)

// TestMTPHead_acceptance measures a checkpoint's MTP draft head offline, on the CPU: for each prompt the target generates a greedy
// continuation, PromptHiddenAll gives its final-normed hidden state at every position, and the head replays the sequence in its
// training pairing, (h at p, token at p+1), predicting the token at p+2. The rate at which that prediction equals the target's own
// greedy token over the continuation is the head's one-step acceptance. A head wired wrong (the hidden before the final norm, a
// norm with the wrong offset, the concat swapped) scores near zero; a working one scores well above half.
//
//	GOINFER_MTP_TEST_MODEL=qwen3.5-0.8b-q8_0.gguf go test -run MTPHead_acceptance -v ./decoder
func TestMTPHead_acceptance(t *testing.T) {
	path := os.Getenv("GOINFER_MTP_TEST_MODEL")
	if path == "" {
		t.Skip("GOINFER_MTP_TEST_MODEL is not set")
	}
	m, err := Load(path, Options{DirectLoad: true, Knobs: &Knobs{knobMTP: "1"}})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	defer m.Close()
	tok, err := tokenizer.LoadGGUF(path)
	if err != nil {
		t.Fatal(err)
	}

	var hits, total int
	for _, text := range []string{
		"The history of the printing press begins in",
		"func reverse(s string) string {\n\trunes := []rune(s)\n",
		"Photosynthesis is the process by which plants",
		"List three reasons to learn a second language:\n1.",
	} {
		prompt, err := tok.Encode(text, false)
		if err != nil {
			t.Fatal(err)
		}
		var gen []int
		ch, g := m.Generate(t.Context(), prompt, 40, SamplingParams{})
		for id := range ch {
			gen = append(gen, id)
		}
		if err := g.Err(); err != nil {
			t.Fatalf("generate: %v", err)
		}
		seq := slices.Concat(prompt, gen)
		hs, err := m.PromptHiddenAll(t.Context(), seq)
		if err != nil {
			t.Fatalf("hidden states: %v", err)
		}

		eng := m.cpuEngine()
		head, err := cpuengine.NewMTPHead(&eng, len(seq))
		if err != nil {
			t.Fatal(err)
		}
		h, n := 0, 0
		for p := 0; p+2 < len(seq); p++ {
			_, logits, err := head.Step(seq[p+1], hs[p])
			if err != nil {
				t.Fatalf("step %d: %v", p, err)
			}
			if p+2 < len(prompt) {
				continue // the head still reads the prompt into its K/V; only the continuation is scored
			}
			n++
			if argmax(logits) == seq[p+2] {
				h++
			}
		}
		out, _ := tok.Decode(gen)
		t.Logf("%.40q... -> %.50q...: %d of %d drafts match (%.0f%%)", text, out, h, n, 100*float64(h)/float64(max(n, 1)))
		hits, total = hits+h, total+n
	}

	rate := float64(hits) / float64(total)
	t.Logf("one-step acceptance over %d positions: %.1f%%", total, 100*rate)
	if rate < 0.5 {
		t.Errorf("one-step acceptance %.1f%% is below half: the head is wired wrong", 100*rate)
	}
}

func argmax(v []float32) int {
	best := 0
	for i, x := range v {
		if x > v[best] {
			best = i
		}
	}
	return best
}
