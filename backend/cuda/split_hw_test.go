//go:build cuda && goinfer_testhooks

package cuda

import (
	"math"
	"os"
	"testing"

	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/tokenizer"
)

// TestSplitResident_matchesSingleDevice loads one model whole on device 0 and split over every visible device, and requires the
// split's greedy tokens and log-probabilities to be identical: each range runs the single-device kernels on its own layers in the
// same order, and the residual row crosses between devices exactly, so nothing may differ. Needs two or more devices and a model
// that fits on device 0 alone:
//
//	GOINFER_SPLIT_TEST_MODEL=model.gguf [GOINFER_SPLIT_TEST_QUANT=int4] go test -tags cuda -run SplitResident .
func TestSplitResident_matchesSingleDevice(t *testing.T) {
	path := os.Getenv("GOINFER_SPLIT_TEST_MODEL")
	if path == "" {
		t.Skip("GOINFER_SPLIT_TEST_MODEL is not set")
	}
	if n, err := DeviceCount(); err != nil || n < 2 {
		t.Skipf("a split needs two CUDA devices: %d visible (%v)", n, err)
	}
	quant := os.Getenv("GOINFER_SPLIT_TEST_QUANT")

	load := func(knobs *decoder.Knobs) *decoder.Model {
		t.Helper()
		m, err := decoder.Load(path, decoder.Options{Backend: "cuda", Quant: quant, RequireBackend: true, DirectLoad: true, Knobs: knobs})
		if err != nil {
			t.Fatalf("load: %v", err)
		}
		t.Cleanup(func() { m.Close() })
		return m
	}

	whole := load(nil)
	if _, ok := whole.ResidentForwardForTest().(*cudaResident); !ok {
		t.Fatalf("the whole model isn't CUDA-resident: %s", whole.ResidentDecline())
	}

	split := load(&decoder.Knobs{"GOINFER_CUDA_SPLIT": "even"})
	sr, ok := split.ResidentForwardForTest().(*splitResident)
	if !ok {
		t.Fatalf("GOINFER_CUDA_SPLIT=even didn't build a split resident (%T): %s", split.ResidentForwardForTest(), split.ResidentDecline())
	}
	for i, p := range sr.parts {
		t.Logf("range %d: layers %d-%d on device %d (%s), context %d", i, p.part.lo, p.part.hi-1, p.part.dev, p.dev.Name(), p.ContextCap())
		if p.part.dev != i {
			t.Errorf("range %d is on device %d", i, p.part.dev)
		}
	}

	tok, err := tokenizer.LoadGGUF(path)
	if err != nil {
		t.Fatal(err)
	}

	for _, text := range []string{
		"The quick brown fox jumps over the lazy dog. Then it",
		"In 1969, the first humans to walk on the Moon were",
	} {
		ids, err := tok.Encode(text, false)
		if err != nil {
			t.Fatal(err)
		}
		sp := decoder.SamplingParams{Logprobs: true, TopLogprobs: 5}

		run := func(m *decoder.Model) []decoder.SampleInfo {
			ch, gen := m.Generate(t.Context(), ids, 24, sp)
			for range ch {
			}
			if err := gen.Err(); err != nil {
				t.Fatalf("generate: %v", err)
			}
			return gen.Logprobs
		}

		want, got := run(whole), run(split)
		if len(got) != len(want) {
			t.Errorf("%q: split generated %d tokens, whole %d", text, len(got), len(want))
		}
		maxDiff := 0.0
		for i := range min(len(got), len(want)) {
			if got[i].ID != want[i].ID {
				t.Errorf("%q: token %d is %d split, %d whole", text, i, got[i].ID, want[i].ID)
				break
			}
			maxDiff = max(maxDiff, math.Abs(got[i].Logprob-want[i].Logprob))
			for j := range min(len(got[i].Top), len(want[i].Top)) {
				maxDiff = max(maxDiff, math.Abs(got[i].Top[j].Logprob-want[i].Top[j].Logprob))
			}
		}
		out, _ := tok.Decode(sampledIDs(got))
		t.Logf("%q -> %q (max |logprob diff| %g)", text, out, maxDiff)
		if maxDiff != 0 {
			t.Errorf("%q: log-probabilities differ between the split and the whole model by up to %g", text, maxDiff)
		}
	}
}

func sampledIDs(s []decoder.SampleInfo) []int {
	ids := make([]int, len(s))
	for i := range s {
		ids[i] = s[i].ID
	}
	return ids
}
