//go:build cuda && goinfer_testhooks

package cuda

import (
	"fmt"
	"math"
	"os"
	"slices"
	"testing"
	"time"

	"github.com/townsendmerino/goinfer/decoder"
)

// qwen4GraphsFixtures are the two tiny Qwen4-MoE fixtures TestQwen4Split_matchesWhole runs, each with a split that cuts it three ways
// (the n-gram block's layer, a range of DeltaNet layers alone, the QSA layer's range).
var qwen4GraphsFixtures = []struct {
	name  string
	eos   int
	micro bool
	split []int
}{
	{"qwen4-moe-tiny", 2, false, []int{1, 2, 1}},
	{"qwen4_moe-tiny", 255, true, []int{3, 3, 2}},
}

// qwen4GraphsHost loads a fixture on the CPU at int4 (the exact prefill class), or skips when it is absent.
func qwen4GraphsHost(t *testing.T, name string, micro bool) *decoder.Model {
	t.Helper()
	src := "../../decoder/testdata/" + name
	if _, err := os.Stat(src + "/model.safetensors"); err != nil {
		t.Skipf("no qwen4_moe fixture at %s: %v", src, err)
	}
	dir := t.TempDir()
	var err error
	if micro {
		err = qwen4RelayoutMicroCUDA(src, dir)
	} else {
		err = os.CopyFS(dir, os.DirFS(src))
	}
	if err != nil {
		t.Fatal(err)
	}
	host, err := decoder.Load(dir, decoder.Options{Backend: "cpu", Quant: "int4", Knobs: &decoder.Knobs{"GOINFER_CUDA_FAST_PREFILL": "0"}})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { host.Close() })
	return host
}

// qwen4GraphsBuild builds the fixture whole (counts nil) or split into counts on device 0, with CUDA graphs asked for or not. Graphs
// asked for must be admitted: this box's compute mode may be DEFAULT, so the tenancy gate is bypassed (GOINFER_CUDA_GRAPHS_UNSAFE) and
// the startup self-test still runs; a range whose graphs were declined fails the test rather than comparing live with live.
func qwen4GraphsBuild(t *testing.T, host *decoder.Model, counts []int, graphs bool) (qwen4SplitRunner, []*cudaResident, func()) {
	t.Helper()
	if graphs {
		t.Setenv("GOINFER_CUDA_GRAPHS", "1")
		t.Setenv("GOINFER_CUDA_GRAPHS_UNSAFE", "1")
	} else {
		t.Setenv("GOINFER_CUDA_GRAPHS", "")
	}
	build := func(p layerPart) *cudaResident {
		s := &buildState{m: host, part: p}
		r, err := s.build(false, nil)
		_ = s.kq.Close()
		if err != nil {
			t.Fatalf("build %+v: %v", p, err)
		}
		if graphs && (!r.graphs || r.q4 == nil || r.q4.graphs == nil) {
			_ = r.Close()
			t.Fatalf("range %d-%d: CUDA graphs were asked for and not admitted (graphs %v)", p.lo, p.hi-1, r.graphs)
		}
		return r
	}
	if counts == nil {
		r := build(layerPart{})
		return qwen4SplitRunner{r.Forward, r.ForwardNoLogits, r.ForwardArgmax, r.ForwardTopK, r.ForwardSample, r.Reset},
			[]*cudaResident{r}, func() { _ = r.Close() }
	}
	sr := &splitResident{}
	lo := 0
	for i, c := range counts {
		sr.parts = append(sr.parts, build(layerPart{lo: lo, hi: lo + c, dev: 0, head: i == len(counts)-1}))
		lo += c
	}
	dec := splitDecodeSub{s: sr}
	return qwen4SplitRunner{sr.Forward, dec.ForwardNoLogits, dec.ForwardArgmax, dec.ForwardTopK, dec.ForwardSample, sr.Reset},
		sr.parts, func() { _ = sr.Close() }
}

// qwen4TracesEqual reports the first difference between two traces' bits, or "".
func qwen4TracesEqual(want, got qwen4SplitTrace) string {
	same := func(a, b float32) bool { return math.Float32bits(a) == math.Float32bits(b) }
	if len(got.rows) != len(want.rows) {
		return fmt.Sprintf("%d logit rows, want %d", len(got.rows), len(want.rows))
	}
	for i := range want.rows {
		if !slices.EqualFunc(want.rows[i], got.rows[i], same) {
			return fmt.Sprintf("logit row %d differs", i)
		}
	}
	if i := firstDiff(want.ids, got.ids); i >= 0 {
		return fmt.Sprintf("greedy id %d differs: %v, want %v", i, got.ids, want.ids)
	}
	if len(got.topk) != len(want.topk) {
		return fmt.Sprintf("%d top-K rows, want %d", len(got.topk), len(want.topk))
	}
	for i := range want.topk {
		w, g := want.topk[i], got.topk[i]
		if !slices.Equal(w.IDs, g.IDs) || !slices.EqualFunc(w.Logits, g.Logits, same) || math.Float64bits(w.Z) != math.Float64bits(g.Z) {
			return fmt.Sprintf("top-K row %d differs: %v %v Z %v, want %v %v Z %v", i, g.IDs, g.Logits, g.Z, w.IDs, w.Logits, w.Z)
		}
	}
	if i := firstDiff(want.sampled, got.sampled); i >= 0 {
		return fmt.Sprintf("device draw %d differs: %v, want %v", i, got.sampled, want.sampled)
	}
	return ""
}

// TestQwen4Graphs_matchLive holds Qwen4-MoE decode under CUDA graphs (qwen4_graphs.go) to the live launches bit for bit, whole and
// split, on both tiny fixtures: every path TestQwen4Split_matchesWhole drives (128 decoded tokens with the end-of-sequence id three
// times, a ForwardNoLogits prefill then decode, greedy through ForwardArgmax, device top-K, device draws), and a 150-token batched
// prefill past the indexer budget then 16 decoded tokens, the graphs reading the state the prefill left.
func TestQwen4Graphs_matchLive(t *testing.T) {
	requireCUDADevice(t)
	for _, fx := range qwen4GraphsFixtures {
		t.Run(fx.name, func(t *testing.T) {
			host := qwen4GraphsHost(t, fx.name, fx.micro)
			var want, wantPF qwen4SplitTrace
			t.Run("live", func(t *testing.T) {
				run, parts, done := qwen4GraphsBuild(t, host, nil, false)
				defer done()
				want = qwen4SplitRun(t, host, fx.eos, run)
				wantPF = qwen4SplitPrefillRun(t, host, fx.eos, parts[0].PrefillLast, run.fwd, run.reset)
			})
			if want.rows == nil {
				t.FailNow()
			}
			for _, counts := range [][]int{nil, fx.split} {
				t.Run(fmt.Sprintf("graphs split %v", counts), func(t *testing.T) {
					run, parts, done := qwen4GraphsBuild(t, host, counts, true)
					defer done()
					for _, p := range parts {
						g := p.q4.graphs
						t.Logf("range %d-%d: %d graphs holding %d launches, %d pieces", p.part.lo, max(p.part.hi, len(p.layers))-1, g.graphs,
							g.launches, len(g.pieces))
					}
					if d := qwen4TracesEqual(want, qwen4SplitRun(t, host, fx.eos, run)); d != "" {
						t.Errorf("decode under graphs: %s", d)
					}
					prefill := parts[0].PrefillLast
					if counts != nil {
						sr := &splitResident{parts: parts}
						prefill = sr.PrefillLast
					}
					if d := qwen4TracesEqual(wantPF, qwen4SplitPrefillRun(t, host, fx.eos, prefill, run.fwd, run.reset)); d != "" {
						t.Errorf("decode after a batched prefill under graphs: %s", d)
					}
				})
			}
		})
	}
}

// TestQwen4Graphs_selfTestCatches holds the startup self-test to its job on a Qwen4-MoE range: a graph that replays a stale step
// (here, the n-gram block's live step dropped from the pieces, so its contribution never lands) must fail it.
func TestQwen4Graphs_selfTestCatches(t *testing.T) {
	requireCUDADevice(t)
	fx := qwen4GraphsFixtures[0]
	host := qwen4GraphsHost(t, fx.name, fx.micro)
	_, parts, done := qwen4GraphsBuild(t, host, nil, true)
	defer done()
	r := parts[0]
	g := r.q4.graphs
	kept := slices.Clone(g.pieces)
	defer func() { g.pieces = kept }()
	// The n-gram block adds into the streams, which the self-test's reset zeroes, so its absence shows. A dropped QSA core would not:
	// the live run before the replay leaves the very context it computes in its scratch.
	i := slices.IndexFunc(g.pieces, func(p qwen4Piece) bool { return p.name == "ngram" })
	if i < 0 {
		t.Fatal("the fixture's graphs have no n-gram piece")
	}
	g.pieces = slices.Delete(slices.Clone(g.pieces), i, i+1)
	if err := r.do(func() error { return r.graphsSelfTest() }); err == nil {
		t.Error("the self-test passed with a live step missing from the graphs")
	}
	g.pieces = kept
	if err := r.do(func() error { return r.graphsSelfTest() }); err != nil {
		t.Errorf("the self-test failed on the intact graphs: %v", err)
	}
}

// TestQwen4Graphs_hostTime logs what graphs save the host on the micro fixture's token: launches issued and wall time per greedy
// step, live and replayed, ABBA. A tiny model's step is all dispatch, so the ratio overstates a real model's, whose GPU work hides
// part of the dispatch; it measures the mechanism, not the real model's speed (which needs the real model on the real split).
func TestQwen4Graphs_hostTime(t *testing.T) {
	requireCUDADevice(t)
	fx := qwen4GraphsFixtures[1]
	host := qwen4GraphsHost(t, fx.name, fx.micro)
	const warm, steps = 16, 200
	measure := func(graphs bool) (perStep time.Duration, launches float64) {
		run, parts, done := qwen4GraphsBuild(t, host, fx.split, graphs)
		defer done()
		run.reset()
		id := 5
		for pos := range warm {
			var err error
			if id, err = run.argmax(host.EmbedResidentForTest(id), pos); err != nil {
				t.Fatal(err)
			}
		}
		count := func() (n int) {
			for _, p := range parts {
				_ = p.do(func() error { n += p.launchN; return nil })
			}
			return n
		}
		n0 := count()
		t0 := time.Now()
		for pos := warm; pos < warm+steps; pos++ {
			var err error
			if id, err = run.argmax(host.EmbedResidentForTest(id), pos); err != nil {
				t.Fatal(err)
			}
		}
		el := time.Since(t0)
		return el / steps, float64(count()-n0) / steps
	}
	var live, rep []time.Duration
	var liveL, repL float64
	for _, graphs := range []bool{false, true, true, false} {
		d, l := measure(graphs)
		if graphs {
			rep, repL = append(rep, d), l
		} else {
			live, liveL = append(live, d), l
		}
	}
	avg := func(ds []time.Duration) time.Duration { return (ds[0] + ds[1]) / 2 }
	t.Logf("micro fixture split %v, greedy step: live %v (%.0f launches), graphs %v (%.0f launches outside the graphs), %.2fx",
		fx.split, avg(live), liveL, avg(rep), repL, float64(avg(live))/float64(avg(rep)))
	if repL >= liveL {
		t.Errorf("graphs issue %.0f launches a step, live %.0f: nothing was replayed", repL, liveL)
	}
}
