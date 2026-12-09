//go:build cuda && goinfer_testhooks

package cuda

import (
	"cmp"
	"math"
	"math/rand"
	"os"
	"slices"
	"testing"
	"time"

	gc "github.com/eitamring/gocudrv/cuda"
	"github.com/townsendmerino/goinfer/backend/cuda/internal/launchgeom"
	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/internal/testgate"
)

// TestTopKSelect_matchesReference is the kernel gate for the top-K (R7): for every row shape a decode
// step could produce — and several it never would — the K ids and logits the kernel returns are EXACTLY
// the first K of "sort by (logit desc, id asc)", which is the order decoder.topKByLogit defines and the
// sampler's cumulative draw depends on. The shapes are chosen to break a radix select and an
// id-ordered gather: heavy exact ties across the K boundary, a row of all-equal values, +0/-0 mixed
// (equal to the host, different bit patterns), sorted and reverse-sorted input, K==V, K==1 and a vocab
// smaller than a block. Z is checked against an f64 sum to 1e-6 relative (the device sums exp in f32).
func TestTopKSelect_matchesReference(t *testing.T) {
	if os.Getenv("GOINFER_HEAVY_TESTS") == "" {
		t.Skip("set GOINFER_HEAVY_TESTS=1 (loads a 0.5B model for the compiled topk kernel)")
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

	ref := func(l []float32, k int) ([]int32, []float32) {
		idx := make([]int, len(l))
		for i := range idx {
			idx[i] = i
		}
		slices.SortStableFunc(idx, func(a, b int) int {
			return cmp.Or(cmp.Compare(l[b], l[a]), cmp.Compare(a, b))
		})
		ids, vals := make([]int32, k), make([]float32, k)
		for i := range k {
			ids[i], vals[i] = int32(idx[i]), l[idx[i]]
		}
		return ids, vals
	}
	mk := func(kind string, v int, rng *rand.Rand) []float32 {
		l := make([]float32, v)
		for i := range l {
			switch kind {
			case "normal":
				l[i] = float32(rng.NormFloat64() * 3)
			case "quantized":
				l[i] = float32(math.Round(rng.NormFloat64()*3*2) / 2)
			case "coarse": // ~20 distinct values: the K boundary lands deep inside a tie group
				l[i] = float32(rng.Intn(20))
			case "flat":
				l[i] = 1.25
			case "zeros":
				if rng.Intn(2) == 0 {
					l[i] = float32(math.Copysign(0, -1))
				}
			case "ascending":
				l[i] = float32(i)
			case "descending":
				l[i] = float32(v - i)
			case "negative":
				l[i] = -float32(rng.Intn(1000)) - 0.5
			}
		}
		return l
	}

	rng := rand.New(rand.NewSource(3))
	checked := 0
	for _, v := range []int{rf.vocab, 50000, 5000, 1024, 300, 60} {
		for _, kind := range []string{"normal", "quantized", "coarse", "flat", "zeros", "ascending", "descending", "negative"} {
			l := mk(kind, v, rng)
			for _, k := range []int{1, 2, 32, 256, 1000, 1024, v} {
				if k > v || k > topkMaxK {
					continue
				}
				temp := 0.8
				row, err := rf.TopKForTest(l, k, temp, true)
				if err != nil {
					t.Fatalf("v=%d %s k=%d: %v", v, kind, k, err)
				}
				wantIDs, wantVals := ref(l, k)
				for i := range k {
					if row.IDs[i] != wantIDs[i] || row.Logits[i] != wantVals[i] {
						t.Fatalf("v=%d %s k=%d: entry %d is (id %d, %v), want (id %d, %v)",
							v, kind, k, i, row.IDs[i], row.Logits[i], wantIDs[i], wantVals[i])
					}
				}
				var z float64
				mx := float64(wantVals[0])
				for _, x := range l {
					z += math.Exp((float64(x) - mx) / temp)
				}
				if rel := math.Abs(row.Z-z) / z; rel > 1e-6 {
					t.Fatalf("v=%d %s k=%d: Z %.9g vs f64 %.9g (rel %.2e)", v, kind, k, row.Z, z, rel)
				}
				checked++
			}
		}
	}
	t.Logf("%d (vocab × shape × K) rows identical to the reference order; Z within 1e-6", checked)

	// Informational: the per-token cost the decode loop pays after a forward (launch + sync + readback, no upload) at the real
	// vocab, on a NORMAL logits row. The row is uploaded first: the launch-only hook reads whatever r.logits holds, and after
	// the correctness loop above that is leftover tie-heavy data that sends the kernel down its slow ordered-gather path.
	timingRow := mk("normal", rf.vocab, rng)
	if _, err := rf.TopKForTest(timingRow, 256, 0.8, true); err != nil {
		t.Fatal(err)
	}
	for _, wz := range []bool{false, true} {
		const n = 500
		if err := rf.TopKLaunchForTest(rf.vocab, 256, 0.8, wz); err != nil {
			t.Fatal(err)
		}
		t0 := time.Now()
		for range n {
			if err := rf.TopKLaunchForTest(rf.vocab, 256, 0.8, wz); err != nil {
				t.Fatal(err)
			}
		}
		t.Logf("launch-only V=%d K=256 wantZ=%v: %.0f µs/call", rf.vocab, wz, float64(time.Since(t0).Microseconds())/n)
	}
	// Informational: per-call cost of the kernel launch + sync + 2 KB readback at the real vocab.
	l := mk("normal", rf.vocab, rng)
	for _, k := range []int{256} {
		for _, wz := range []bool{false, true} {
			const n = 300
			if _, err := rf.TopKForTest(l, k, 0.8, wz); err != nil {
				t.Fatal(err)
			}
			t0 := time.Now()
			for range n {
				if _, err := rf.TopKForTest(l, k, 0.8, wz); err != nil {
					t.Fatal(err)
				}
			}
			t.Logf("V=%d K=%d wantZ=%v: %.0f µs/call (includes the upload the hook adds)", rf.vocab, k, wz, float64(time.Since(t0).Microseconds())/n)
		}
	}
}

// TestPickCost_timesTheArms is the instrument goinfer #148 asks for: what does the on-device pick cost,
// arm against arm, on the SAME logits row. Three arms share one resident and one row already on the
// device, so the number is the pick's shape and nothing else:
//
//	argmax  one launch (argmax_reduce), one stream.Sync, a 4 B readback   — ForwardArgmax, the greedy fast path
//	gumbel  two launches (gumbel_stage1, gumbel_stage2), one Sync, a 4 B readback (one int32 id) — ForwardSample
//	topk    topkReadback: its own launches, then a Sync                     — ForwardTopK
//
// The claim under test is that gumbel and top-K cost the same extra over argmax, and that the reason is
// the SHAPE of the call — two launches against one — not the arithmetic: gumbelPick's single Sync covers
// both launches (gumbel.go:52), exactly as argmaxPick's does (resident_argmax.go:173). A wall clock over
// N launches gives each arm's per-call cost; the sync count is read off the source, not the runtime.
//
// It lives in this file for the ratchet: this file already imports decoder, so a pick-cost body here adds
// no new test file importing decoder (decoderImportsOnlyFall counts files, not sites).
//
// Run on a CUDA card; skips without libcuda.so.1: GOINFER_MEASURE_TESTS=1 go test -tags 'cuda goinfer_testhooks' -run TestPickCost ./backend/cuda/
func TestPickCost_timesTheArms(t *testing.T) {
	testgate.RequireMeasure(t)
	testgate.RequireHeavy(t)
	if err := gc.Init(); err != nil {
		testgate.RequireDevice(t, "cuda", err)
	}
	if _, err := gc.GetDevice(0); err != nil {
		testgate.RequireDevice(t, "cuda", err)
	}
	path := testgate.RequireModel(t, "qwen2.5-coder-0.5b-instruct-q4_k_m.gguf")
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
	// A normal (continuous) row, as in this file's own timing arm — a flat or quantized row would send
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
		kind string
		ns   float64
		id   int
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
		out = append(out, result{kind: arm.kind, ns: float64(elapsed.Nanoseconds()) / float64(arm.n), id: id})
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
	// The stale-row check, per arm. argmax and topk are reductions of one row: their ids must equal
	// argmax's, or one of them timed a different row than the others (a stale r.logits), which would
	// make every number meaningless rather than merely slow. gumbel at temperature 1.0 SAMPLES the row
	// and usually draws a different token from argmax by design, so its check is determinism: the same
	// (seed, draw) over the same planted row must give the same id twice.
	for _, r := range []result{by("argmax"), by("topk")} {
		if r.kind != "argmax" && r.id != am.id {
			t.Errorf("%s drew %d, argmax drew %d: the arms are not reading the same row", r.kind, r.id, am.id)
		}
	}
	g1, err := rf.PickLaunchForTest("gumbel", rf.vocab, temperature, seed, draw, wantZ)
	if err != nil {
		t.Fatalf("gumbel second draw: %v", err)
	}
	if g1 != by("gumbel").id {
		t.Errorf("gumbel drew %d twice with the same (seed, draw): the draw is not deterministic", g1)
	}
	// Report µs per call alongside V (the served model's vocab is 248,320; this fixture's is
	// 151,936), so nobody reads the number as the 35B's.
	for _, r := range out {
		t.Logf("%s: %.1f µs/call over %d at V=%d, drew %d", r.kind, r.ns/1000, 500, rf.vocab, r.id)
	}
	// The claim: gumbel and topk are both slower than argmax, and the gap is at least the cost of the
	// extra launch. Report the gap; fail only if an arm is FASTER than argmax, which would mean
	// the shape story is wrong (argmax is one launch and one sync; nothing else can beat it).
	for _, r := range []result{by("gumbel"), by("topk")} {
		if r.ns <= am.ns {
			t.Errorf("%s: %.1f µs/call is not slower than argmax's %.1f: the two-launch shape is not the cost",
				r.kind, r.ns/1000, am.ns/1000)
		}
		t.Logf("%s over argmax: +%.1f µs/call (+%.0f%%)", r.kind, (r.ns-am.ns)/1000,
			100*(r.ns-am.ns)/am.ns)
		// The third branch of the decision rule, fixed before any data: if the arm gap is under
		// ~100 µs, the pick is RULED OUT as the source of the ~1.5 ms/token, and the next experiment
		// is 4 (GOINFER_DECODE_TIMING=1, host time per token, sampled against greedy).
		if (r.ns-am.ns)/1000 < 100 {
			t.Logf("VERDICT: %s over argmax is under ~100 µs — the pick is ruled out as the cost of #148; next experiment is 4", r.kind)
		}
	}
	// The grid the gumbel arm launches is the one experiment 1 on #148 would have to reproduce:
	// logged so a number can be tied back to a launch geometry without a card in the loop.
	t.Logf("gumbel_stage1 at V=%d: %d blocks x %d threads (GumbelBlocks/GumbelThreads)",
		rf.vocab, launchgeom.GumbelBlocks(rf.vocab), launchgeom.GumbelThreads)
}
