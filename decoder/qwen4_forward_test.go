package decoder

import (
	"context"
	"fmt"
	"math"
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/qwen4"
)

// qwen4Worst tracks the largest absolute difference seen per named quantity, and where.
type qwen4Worst struct {
	max   map[string]float64
	where map[string]string
	ties  int // positions whose selection differs from transformers' only among equal scores

	// the parity record's metrics over every position's logits, the tied ones included
	argmaxHits     int
	cosMin, cosSum float64
	positions      int
}

// qwen4SameUpToTies reports whether two top-k block choices of equal size differ only among blocks whose transformers scores
// are exactly equal to the lowest chosen score. transformers selects with torch.topk, which leaves the order of equal scores
// unspecified; indexer scores tie exactly when a block's dots are negative for every head (relu makes them 0), so ties
// are common and neither choice is wrong.
func qwen4SameUpToTies(got, want []int, scores []*float32) bool {
	if len(got) != len(want) || len(want) == 0 {
		return false
	}
	score := func(b int) (float32, bool) {
		if b < 0 || b >= len(scores) || scores[b] == nil {
			return 0, false
		}
		return *scores[b], true
	}
	kth := float32(math.Inf(1))
	for _, b := range want {
		s, ok := score(b)
		if !ok {
			return false
		}
		kth = min(kth, s)
	}
	// every chosen block, either side, scores at least the k-th, and a block only one side chose scores exactly it
	ok := func(set, other []int) bool {
		for _, b := range set {
			s, known := score(b)
			if !known || s < kth || !slices.Contains(other, b) && s != kth {
				return false
			}
		}
		return true
	}
	return ok(got, want) && ok(want, got)
}

func (w *qwen4Worst) see(t *testing.T, name, at string, got, want []float32) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s at %s: %d values, want %d", name, at, len(got), len(want))
	}
	for i := range got {
		if d := math.Abs(float64(got[i]) - float64(want[i])); d > w.max[name] || math.IsNaN(d) {
			w.max[name], w.where[name] = d, fmt.Sprintf("%s[%d]", at, i)
		}
	}
}

// qwen4Captured is one position's captures: the streams after each layer, each mixer's and MoE's output before injection,
// each layer's n-gram contribution, and qwen4.Capture's selections and final mixer output.
type qwen4Captured struct {
	Out, Attn, MLP, PLE [][]float32
	Q4                  *qwen4.Capture
}

// qwen4ForwardCapture runs one position through the CPU walker with every capture on and returns its logits (a copy) and
// the captures.
func qwen4ForwardCapture(m *Model, id int, cache *KVCache) ([]float32, qwen4Captured, error) {
	nL := m.w.Arch.NumLayers
	all := make([]int, nL)
	for l := range all {
		all[l] = l
	}
	c := &cache.c.CacheDiag
	c.SubCapture = true
	c.SubAttn, c.SubMLP, c.SubMLPPre, c.SubCtx, c.SubPLE = make([][]float32, nL), make([][]float32, nL), make([][]float32, nL), make([][]float32, nL), make([][]float32, nL)
	c.CaptureLayers, c.Captured, c.Q4Cap = all, make([][]float32, nL), &qwen4.Capture{}
	defer func() {
		c.SubCapture, c.SubAttn, c.SubMLP, c.SubMLPPre, c.SubCtx, c.SubPLE = false, nil, nil, nil, nil, nil
		c.CaptureLayers, c.Captured, c.Q4Cap = nil, nil, nil
	}()
	lg, err := m.forward(id, cache)
	if err != nil {
		return nil, qwen4Captured{}, err
	}
	return slices.Clone(lg), qwen4Captured{Out: c.Captured, Attn: c.SubAttn, MLP: c.SubMLP, PLE: c.SubPLE, Q4: c.Q4Cap}, nil
}

// qwen4MicroForward runs the micro golden's prompt through the CPU walker token by token and returns, per quantity, the
// largest difference from transformers' full-sequence forward, after holding every QSA selection (the chosen blocks and
// the unfinished block attended outside the budget) to the golden's exactly.
func qwen4MicroForward(t *testing.T, g *qwen4MicroGolden, m *Model) *qwen4Worst {
	t.Helper()
	a := m.w.Arch
	row := map[int]int{}
	for k, p := range g.Positions {
		row[p] = k
	}
	w := &qwen4Worst{max: map[string]float64{}, where: map[string]string{}, cosMin: 1}
	cache := m.NewCache(len(g.InputIDs))
	for p, id := range g.InputIDs {
		lg, c, err := qwen4ForwardCapture(m, id, cache)
		if err != nil {
			t.Fatalf("position %d: %v", p, err)
		}
		at := fmt.Sprintf("t=%d", p)
		cos := cosine32(lg, g.Logits[p])
		w.cosMin, w.cosSum, w.positions = min(w.cosMin, cos), w.cosSum+cos, w.positions+1
		if argmax32(lg) == argmax32(g.Logits[p]) {
			w.argmaxHits++
		}
		tied := false
		for _, ix := range g.Indexer {
			sel, ok := c.Q4.Sel[ix.Layer]
			if !ok {
				t.Fatalf("position %d: layer %d made no QSA selection", p, ix.Layer)
			}
			var tail []int
			for q := sel.Tail; q <= p; q++ {
				tail = append(tail, q)
			}
			if !slices.Equal(tail, ix.Tail[p]) && len(tail)+len(ix.Tail[p]) > 0 {
				t.Errorf("layer %d position %d: tail %v, transformers attended %v", ix.Layer, p, tail, ix.Tail[p])
			}
			if !slices.Equal(sel.Blocks, ix.Blocks[p]) {
				if !qwen4SameUpToTies(sel.Blocks, ix.Blocks[p], ix.Scores[p]) {
					t.Errorf("layer %d position %d: blocks %v, transformers chose %v (scores %v)", ix.Layer, p, sel.Blocks, ix.Blocks[p], sel.Scores)
				}
				tied = true
				w.ties++
			}
			// transformers scores every block of the whole prompt and masks the incomplete ones inside the selection, so
			// only the complete blocks' scores are this position's.
			want := make([]float32, len(sel.Scores))
			for b := range want {
				if ix.Scores[p][b] == nil {
					t.Fatalf("layer %d position %d: complete block %d has no transformers score", ix.Layer, p, b)
				}
				want[b] = *ix.Scores[p][b]
			}
			w.see(t, "indexer scores", fmt.Sprintf("layer %d t=%d", ix.Layer, p), sel.Scores, want)
		}
		if !tied { // a tie broken the other way attends other keys: this position's logits differ by design
			w.see(t, "logits", at, lg, g.Logits[p])
		}
		r, ok := row[p]
		if !ok || tied {
			continue
		}
		for l, gl := range g.Layers {
			at := fmt.Sprintf("layer %d t=%d", l, p)
			w.see(t, "streams", at, c.Out[l], gl.Streams[r])
			collapsed := make([]float32, a.HiddenDim)
			n := a.Qwen4.HCCount
			for k := range n {
				for j := range collapsed {
					collapsed[j] += c.Out[l][k*a.HiddenDim+j] / float32(n)
				}
			}
			w.see(t, "collapsed", at, collapsed, gl.Collapsed[r])
			w.see(t, "mixer", at, c.Attn[l], gl.Mixer[r])
			w.see(t, "moe", at, c.MLP[l], gl.MoE[r])
		}
		w.see(t, "ple", at, c.PLE[g.PLELayer], g.PLE[r])
		w.see(t, "final hidden", at, c.Q4.Final, g.FinalHidden[r])
	}
	return w
}

// TestQwen4Micro_matchesTransformers loads the micro checkpoint on the CPU and holds its forward, token by token, to
// transformers' float32 forward of the same bf16 weights: every position's logits; at the golden's twelve positions each
// layer's 4-stream state (and its mean), each mixer and MoE output before injection, the n-gram block's output and the final
// mixer's output; and at every position each QSA layer's indexer scores, chosen blocks and unfinished-block tail, the
// selections exactly. The prompt runs past the index budget, so the top-k chooses (and drops a just-completed block), and it
// holds an EOS, after which the n-gram context restarts. A token-by-token forward is also the cached decode transformers
// checks against its full forward (cached_max_abs_diff), so the bar is that check's order.
func TestQwen4Micro_matchesTransformers(t *testing.T) {
	g := readQwen4MicroGolden(t)
	m, err := Load(qwen4MicroDir, Options{Quant: "f32"})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer m.Close()
	w := qwen4MicroForward(t, g, m)
	names := make([]string, 0, len(w.max))
	for n := range w.max {
		names = append(names, n)
	}
	slices.Sort(names)
	t.Logf("logits over %d positions: argmax %.1f%%, cosine min %.5f mean %.5f", w.positions,
		100*float64(w.argmaxHits)/float64(w.positions), w.cosMin, w.cosSum/float64(w.positions))
	t.Logf("%d position(s) chose differently from transformers among tied indexer scores", w.ties)
	if w.ties > 2 {
		t.Errorf("%d positions differ by ties; the micro prompt should exercise the selection, not mostly tie-break", w.ties)
	}
	for _, n := range names {
		t.Logf("%-15s max |Δ| %.3g at %s", n, w.max[n], w.where[n])
		if w.max[n] > 1e-4 || math.IsNaN(w.max[n]) {
			t.Errorf("%s differs from transformers by %.3g at %s, above 1e-4", n, w.max[n], w.where[n])
		}
	}
}

// argmax32 is the index of the largest value, the first on ties.
func argmax32(x []float32) int {
	best := 0
	for i, v := range x {
		if v > x[best] {
			best = i
		}
	}
	return best
}

// qwen4MaxDiff is the largest absolute difference between two rows.
func qwen4MaxDiff(a, b []float32) float64 {
	var d float64
	for i := range a {
		d = max(d, math.Abs(float64(a[i])-float64(b[i])))
	}
	return d
}

// TestQwen4Micro_prefillDecodeReset runs the micro prompt the way generation does, a prefill of its first 40 tokens and
// then one decode step at a time, and holds each step's logits to transformers' full forward; then resets the cache to
// position 0 and replays the whole prompt, which only matches if the reset also emptied the indexer's blocks, the n-gram
// context and its conv window; and finally checks greedy generation picks transformers' next token.
func TestQwen4Micro_prefillDecodeReset(t *testing.T) {
	g := readQwen4MicroGolden(t)
	m, err := Load(qwen4MicroDir, Options{Quant: "f32"})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer m.Close()
	const split = 40
	cache := m.NewCache(len(g.InputIDs))
	for pass := range 2 {
		lg, err := m.prefillLogits(context.Background(), g.InputIDs[:split], cache)
		if err != nil {
			t.Fatalf("pass %d: prefill: %v", pass, err)
		}
		if d := qwen4MaxDiff(lg, g.Logits[split-1]); d > 1e-4 {
			t.Errorf("pass %d: prefill's last logits differ from transformers by %.3g", pass, d)
		}
		for p := split; p < len(g.InputIDs); p++ {
			lg, err := m.forward(g.InputIDs[p], cache)
			if err != nil {
				t.Fatalf("pass %d: decode %d: %v", pass, p, err)
			}
			if d := qwen4MaxDiff(lg, g.Logits[p]); d > 1e-4 {
				t.Errorf("pass %d: decode step at %d differs from transformers by %.3g", pass, p, d)
			}
		}
		cache.TruncateTo(0)
	}

	want := argmax32(g.Logits[len(g.Logits)-1])
	ch, gen := m.Generate(context.Background(), g.InputIDs, 2, SamplingParams{})
	var got []int
	for tok := range ch {
		got = append(got, tok)
	}
	if err := gen.Err(); err != nil {
		t.Fatalf("Generate: %v", err)
	}
	if len(got) == 0 || got[0] != want {
		t.Errorf("greedy generation began %v, want transformers' argmax %d", got, want)
	}
}

// TestQwen4Micro_quantizedLoads runs the micro prompt on each quantized load, whose projections (the attention, DeltaNet,
// MoE, indexer and n-gram ones) are quantized while the hyper-connection mixers and the norms stay f32, and holds its
// logits near transformers' f32 forward: a quantized load must run the same forward, not a broken one. The bars are
// loose on purpose. Each weight's own quantization error here is what qwen3_5_moe's tiny shows (mean relative error about
// 0.05 at int4), but this random micro amplifies it: every sublayer is injected into four streams at up to twice its size,
// and the indexer's top-k flips under the noise (a few positions at int8, most at int4), so int8 lands near 0.97 and
// int4 near 0.67. A forward that dropped or misread a weight lands near 0.
func TestQwen4Micro_quantizedLoads(t *testing.T) {
	g := readQwen4MicroGolden(t)
	for _, c := range []struct {
		quant  string
		cosMin float64
	}{{"int8", 0.95}, {"int8int8", 0.95}, {"int4", 0.5}} {
		m, err := Load(qwen4MicroDir, Options{Quant: c.quant})
		if err != nil {
			t.Fatalf("%s: Load: %v", c.quant, err)
		}
		cache := m.NewCache(len(g.InputIDs))
		worst, hits := 1.0, 0
		for p, id := range g.InputIDs {
			lg, err := m.forward(id, cache)
			if err != nil {
				t.Fatalf("%s position %d: %v", c.quant, p, err)
			}
			worst = min(worst, cosine32(lg, g.Logits[p]))
			if argmax32(lg) == argmax32(g.Logits[p]) {
				hits++
			}
		}
		m.Close()
		t.Logf("%s: logits cosine min %.5f, argmax %d/%d", c.quant, worst, hits, len(g.InputIDs))
		if !(worst >= c.cosMin) {
			t.Errorf("%s: logits cosine min %.5f against transformers' f32 forward, want at least %.2f", c.quant, worst, c.cosMin)
		}
	}
}
