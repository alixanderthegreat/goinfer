package decoder

import (
	"context"
	"errors"
	"math"
	"slices"
	"testing"
)

// TestScore_matchesTokenByToken: Score's logits at every scored position are the logits a token-by-token forward gives
// at that position, f32 to 1e-5 relative; at int4 the batched and per-token kernels may tip an int8 activation code, so
// the bar is the median position (TestPromptHiddenAll_batchedMatchesSequential's reasoning) plus the same argmax at
// nearly every position.
func TestScore_matchesTokenByToken(t *testing.T) {
	for _, tc := range []struct {
		ckpt, quant string
		tol         float64
	}{{"qwen3_5-tiny-normw", "", 1e-5}, {"qwen3_5-tiny-normw", "int4", 1e-3}} {
		t.Run(tc.ckpt+"/"+tc.quant, func(t *testing.T) {
			m := loadFixtureModel(t, tc.ckpt, tc.quant)
			const n, from = 40, 17
			ids := make([]int, n)
			for i := range ids {
				ids[i] = (i*37 + 11) % m.w.Arch.VocabSize
			}
			cache := m.NewCache(n)
			want := make([][]float32, n)
			for p, id := range ids {
				lg, err := m.forward(id, cache)
				if err != nil {
					t.Fatal(err)
				}
				want[p] = slices.Clone(lg)
			}
			var seen []int
			var rels []float64
			sameTop := 0
			err := m.Score(context.Background(), ids, from, func(pos int, lg []float32) error {
				seen = append(seen, pos)
				if len(lg) != m.w.Arch.VocabSize {
					t.Fatalf("pos %d: %d logits, vocabulary %d", pos, len(lg), m.w.Arch.VocabSize)
				}
				var ne, nb float64
				for j := range lg {
					d := float64(lg[j]) - float64(want[pos][j])
					ne, nb = ne+d*d, nb+float64(want[pos][j])*float64(want[pos][j])
				}
				rels = append(rels, math.Sqrt(ne/nb))
				if argmax(lg) == argmax(want[pos]) {
					sameTop++
				}
				return nil
			})
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(seen, func() []int {
				var w []int
				for p := from; p < n; p++ {
					w = append(w, p)
				}
				return w
			}()) {
				t.Fatalf("positions %v, want %d..%d in order", seen, from, n-1)
			}
			if med := medianOf(rels); med > tc.tol {
				t.Errorf("median relative difference %g over %d positions, want <= %g (worst %g)", med, len(rels), tc.tol, slices.Max(rels))
			}
			if tc.quant == "" && slices.Max(rels) > tc.tol {
				t.Errorf("f32: worst position %g, want every one <= %g", slices.Max(rels), tc.tol)
			}
			if sameTop < len(rels)-1 {
				t.Errorf("same argmax at %d of %d positions", sameTop, len(rels))
			}
		})
	}
}

// TestScore_refusals: a start outside the prompt, an empty prompt and no callback are errors before anything runs; the
// callback's error stops the scoring and comes back; a cancelled context comes back as the context's error.
func TestScore_refusals(t *testing.T) {
	m := loadFixtureModel(t, "qwen3_5-tiny-normw", "")
	ids := []int{1, 2, 3, 4, 5, 6}
	ok := func(int, []float32) error { return nil }
	for name, err := range map[string]error{
		"from past the end": m.Score(context.Background(), ids, len(ids), ok),
		"negative from":     m.Score(context.Background(), ids, -1, ok),
		"empty prompt":      m.Score(context.Background(), nil, 0, ok),
		"no callback":       m.Score(context.Background(), ids, 0, nil),
	} {
		if err == nil {
			t.Errorf("%s: no error", name)
		}
	}
	stop := errors.New("enough")
	calls := 0
	if err := m.Score(context.Background(), ids, 1, func(int, []float32) error { calls++; return stop }); !errors.Is(err, stop) || calls != 1 {
		t.Errorf("callback error: %v after %d calls, want it back after 1", err, calls)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if err := m.Score(ctx, ids, 0, ok); !errors.Is(err, context.Canceled) {
		t.Errorf("cancelled: %v", err)
	}
}
