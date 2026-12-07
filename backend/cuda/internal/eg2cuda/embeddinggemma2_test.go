//go:build cuda

package eg2cuda

import (
	"math"
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/embeddinggemma2"
)

// TestTiny_matchesCPU: the CUDA accelerator's forward on the tiny EmbeddingGemma 2 (4 heads over 2 kv heads,
// sliding window 3) equals the CPU's, layer by layer, for every input the window covers (up to 4 rows), so the GQA
// widening, the per-head norms, both RoPE thetas, the MLP and the PLE block are each checked. An input past the window
// runs the CPU forward itself, bit for bit.
func TestTiny_matchesCPU(t *testing.T) {
	m, err := embeddinggemma2.Load("../../../../testdata/embeddinggemma2-tiny")
	if err != nil {
		t.Skipf("no tiny fixture: %v", err)
	}
	requireDevice(t)
	acc, err := New(m, testPTX(t))
	if err != nil {
		t.Fatalf("the cuda accelerator: %v", err)
	}
	defer acc.Close()
	vocab := m.Config().VocabSize
	for T := 1; T <= 4; T++ {
		ids := make([]int, T)
		for i := range ids {
			ids[i] = (i*37 + 11) % vocab
		}
		x, err := m.EmbedTokens(ids)
		if err != nil {
			t.Fatal(err)
		}
		want, wantL, err := m.ForwardEmbedsCPU(x, T, true)
		if err != nil {
			t.Fatal(err)
		}
		got, gotL, err := acc.ForwardEmbeds(x, T, true)
		if err != nil {
			t.Fatalf("T=%d: %v", T, err)
		}
		if len(gotL) != len(wantL) {
			t.Fatalf("T=%d: %d layer states, the CPU has %d", T, len(gotL), len(wantL))
		}
		for li := range wantL {
			if c := eg2Cos(gotL[li], wantL[li]); c < 0.99999 {
				t.Errorf("T=%d: layer %d's input cosine %.7f", T, li, c)
			}
		}
		if c := eg2Cos(got, want); c < 0.99999 {
			t.Errorf("T=%d: output cosine %.7f", T, c)
		}
	}
	// Past the window: the CPU forward, exactly.
	ids := make([]int, 9)
	for i := range ids {
		ids[i] = (i*53 + 5) % vocab
	}
	x, _ := m.EmbedTokens(ids)
	want, _, _ := m.ForwardEmbedsCPU(x, len(ids), false)
	got, _, err := acc.ForwardEmbeds(x, len(ids), false)
	if err != nil || !slices.Equal(got, want) {
		t.Errorf("an input past the window: %v, equal to the CPU's %v", err, slices.Equal(got, want))
	}
}

func eg2MaxDiff(a, b []float32) float64 {
	d := 0.0
	for i := range a {
		d = math.Max(d, math.Abs(float64(a[i])-float64(b[i])))
	}
	return d
}

func eg2Cos(a, b []float32) float64 {
	var dot, na, nb float64
	for i := range a {
		dot += float64(a[i]) * float64(b[i])
		na += float64(a[i]) * float64(a[i])
		nb += float64(b[i]) * float64(b[i])
	}
	return dot / (math.Sqrt(na)*math.Sqrt(nb) + 1e-30)
}
