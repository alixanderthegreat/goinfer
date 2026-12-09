//go:build cuda && goinfer_testhooks

package cuda

import (
	"math/rand"
	"os"
	"testing"
	"time"

	gc "github.com/eitamring/gocudrv/cuda"
	"github.com/townsendmerino/goinfer/backend/cuda/internal/launchgeom"
	"github.com/townsendmerino/goinfer/decoder"
)

// TestPickCost_timesTheAritmeticArms is the instrument goinfer #148 asks for: what does the on-device pick
// cost, arm against arm, on the SAME logits row. Three arms share one resident and one row already on the
// device, so the number is the pick's shape and nothing else:
//
//	argmax  one launch (argmax_reduce), one stream.Sync, a 4 B readback   — ForwardArgmax, the greedy fast path
//	gumbel  two launches (gumbel_stage1, gumbel_stage2), one Sync, a readback — ForwardSample
//	topk    topkReadback: its own launches, then a Sync                     — ForwardTopK
//
// The claim under test is that gumbel and top-K cost the same extra over argmax, and that the reason is the
// SHAPE of the call — two launches against one, and the syncs either side of them — not the arithmetic.
// A wall clock over N launches gives each arm's per-call cost; PickSyncsForTest reads the sync count rather
// than inferring it, so the count is measured here and not reasoned about.
//
// Run on a card: GOINFER_HEAVY_TESTS=1 go test -tags 'cuda goinfer_testhooks' -run TestPickCost -v ./backend/cuda/
func TestPickCost_timesTheArms(t *testing.T) {
	if os.Getenv("GOINFER_HEAVY_TESTS") == "" {
		t.Skip("set GOINFER_HEAVY_TESTS=1 (loads a 0.5B model for the compiled pick kernels)")
	}
	if err := gc.Init(); err != nil {
		t.Skipf("cuInit: %v", err)
	}
	if _, err := gc.GetDevice(0); err != nil {
		t.Skipf("no device: %v", err)
	}
	path := modelPath("qwen2.5-coder-0.5b-instruct-q4_k_m.gguf")
	if _, err := os.Stat(path); err != nil {
		t.Skipf("no fixture at %s", path)
	}
	mc, err := decoder.Load(path, decoder.Options{Backend: "cuda", Quant: "int4"})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	defer mc.Close()
	rf, ok := mc.ResidentForwardForTest().(*cudaResident)
	if !ok || rf == nil {
		t.Skip("model did not go resident")
	}

	// One row, one rng seed, shared by every arm: the row is what makes the comparison the pick's shape.
	// A normal (continuous) row, as in topk_test.go's timing arm — a flat or quantized row would send
	// topkReadback down its slow ordered-gather path and time that instead.
	rng := rand.New(rand.NewSource(3))
	row := make([]float32, rf.vocab)
	for i := range row {
		row[i] = float32(rng.NormFloat64() * 3)
	}
	// Upload once so r.logits holds the row: the launch-only arms read whatever it holds, and no arm
	// re-uploads, so the H2D is not in any number.
	if _, err := rf.GumbelForTest(row, 1.0, 1, 1); err != nil {
		t.Fatalf("plant the row on the device: %v", err)
	}

	const (
		temperature = 1.0
		seed, draw  = uint64(42), uint64(7)
		wantZ       = true
	)
	arms := []struct {
		kind string
		n    int
	}{
		{"argmax", 500},
		{"gumbel", 500},
		{"topk", 500},
	}
	type result struct {
		kind  string
		ns    float64
		syncs uint64
		id    int
	}
	out := make([]result, 0, len(arms))
	for _, arm := range arms {
		// Warm: the first launch of a pipeline pays its own setup, and one cold call in 500 would put
		// that into the mean rather than out of it.
		if _, err := rf.PickLaunchForTest(arm.kind, rf.vocab, temperature, seed, draw, wantZ); err != nil {
			t.Fatalf("%s: warm-up: %v", arm.kind, err)
		}
		t0 := time.Now()
		var id int
		for range arm.n {
			if id, err = func() (int, error) {
				return rf.PickLaunchForTest(arm.kind, rf.vocab, temperature, seed, draw, wantZ)
			}(); err != nil {
				t.Fatalf("%s: %v", arm.kind, err)
			}
		}
		elapsed := time.Since(t0)
		// The sync count is read off the same launch sequence, once: it is a property of the arm, not of
		// the row, so one replay stands in for all n.
		syncs, err := rf.PickSyncsForTest(arm.kind, rf.vocab, temperature, seed, draw)
		if err != nil {
			t.Fatalf("%s: sync count: %v", arm.kind, err)
		}
		out = append(out, result{kind: arm.kind, ns: float64(elapsed.Nanoseconds()) / float64(arm.n), syncs: syncs, id: id})
	}

	by := func(kind string) result {
		for _, r := range out {
			if r.kind == kind {
				return r
			}
		}
		return result{}
	}
	am := by("argmax")
	for _, r := range out {
		t.Logf("%s: %.1f µs/call over %d, %d sync(s), drew %d", r.kind, r.ns/1000, 500, r.syncs, r.id)
	}
	// The three arms must agree on the token: they are three reductions of one row, and a disagreement
	// means one of them timed a different row than the others (a stale r.logits), which would make every
	// number above meaningless rather than merely slow.
	for _, r := range out {
		if r.id != am.id {
			t.Errorf("%s drew %d, argmax drew %d: the arms are not reading the same row", r.kind, r.id, am.id)
		}
	}
	// The claim: gumbel and topk are both slower than argmax, and the gap is at least the cost of the
	// extra launch + sync. Report the gap; fail only if an arm is FASTER than argmax, which would mean
	// the shape story is wrong (argmax is one launch and one sync; nothing else can beat it).
	for _, r := range []result{by("gumbel"), by("topk")} {
		if r.ns <= am.ns {
			t.Errorf("%s: %.1f µs/call is not slower than argmax's %.1f: the two-launch/two-sync shape is not the cost",
				r.kind, r.ns/1000, am.ns/1000)
		}
		t.Logf("%s over argmax: +%.1f µs/call (+%.0f%%)", r.kind, (r.ns-am.ns)/1000,
			100*(r.ns-am.ns)/am.ns)
	}
	if n := by("gumbel").syncs; n != 1 {
		t.Logf("note: gumbel's launches pass %d sync(s), not the 1 the source shows", n)
	}
	// The grid the gumbel arm launches is the one the ticket's experiment 1 would have to reproduce:
	// logged so a number can be tied back to a launch geometry without a card in the loop.
	t.Logf("gumbel_stage1 at V=%d: %d blocks x %d threads (GumbelBlocks/GumbelThreads)",
		rf.vocab, launchgeom.GumbelBlocks(rf.vocab), launchgeom.GumbelThreads)
}
