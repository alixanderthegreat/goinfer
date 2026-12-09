//go:build cuda && goinfer_testhooks

package cuda

import (
	"context"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	gc "github.com/eitamring/gocudrv/cuda"
)

// moeRouteCase is one router call: the logits and bias, and the routing shape moe_route takes.
type moeRouteCase struct {
	name              string
	logits, bias      []float32
	k, sigmoid, norm  int
	scale             float32
	nGroup, topkGroup int
}

// moeRouteSerial is moe_route's serial contract in Go: softmax (max-shifted) or sigmoid scores, sel = score + bias, the
// group-limited mask, then k rounds of a strict-> scan that keeps the lowest index on ties and starts from index 0, the weight
// being the unbiased score. It computes the scores in float64, so its weights agree with the kernel's __expf to rounding, and
// its indices agree exactly wherever no two sel values are within that rounding of each other.
func moeRouteSerial(c moeRouteCase) ([]uint32, []float32) {
	nE := len(c.logits)
	score := make([]float64, nE)
	if c.sigmoid != 0 {
		for i, l := range c.logits {
			score[i] = 1 / (1 + math.Exp(-float64(l)))
		}
	} else {
		mx := math.Inf(-1)
		for _, l := range c.logits {
			if !math.IsNaN(float64(l)) {
				mx = math.Max(mx, float64(l))
			}
		}
		sum := 0.0
		for i, l := range c.logits {
			score[i] = math.Exp(float64(l) - mx)
			sum += score[i]
		}
		for i := range score {
			score[i] /= sum
		}
	}
	sel := make([]float64, nE)
	for i := range sel {
		sel[i] = score[i] + float64(c.bias[i])
	}
	if c.nGroup > 1 {
		gsz := nE / c.nGroup
		gscore := make([]float64, c.nGroup)
		for g := range c.nGroup {
			t1, t2 := math.Inf(-1), math.Inf(-1)
			for _, v := range sel[g*gsz : (g+1)*gsz] {
				if v > t1 {
					t1, t2 = v, t1
				} else if v > t2 {
					t2 = v
				}
			}
			gscore[g] = t1 + t2
		}
		keep := make([]bool, c.nGroup)
		for range c.topkGroup {
			bg, bv, found := 0, math.Inf(-1), false
			for g := range c.nGroup {
				if !keep[g] && gscore[g] > bv {
					bg, bv, found = g, gscore[g], true
				}
			}
			if found {
				keep[bg] = true
			}
		}
		for g := range c.nGroup {
			if !keep[g] {
				for i := g * gsz; i < (g+1)*gsz; i++ {
					sel[i] = math.Inf(-1)
				}
			}
		}
	}
	idx, wgt := make([]uint32, c.k), make([]float32, c.k)
	wsum := 0.0
	for j := range c.k {
		best, bv := 0, math.Inf(-1)
		for i, v := range sel {
			if v > bv {
				best, bv = i, v
			}
		}
		idx[j], wgt[j] = uint32(best), float32(score[best])
		wsum += score[best]
		sel[best] = math.Inf(-1)
	}
	for j := range wgt {
		w := float64(wgt[j])
		if c.norm != 0 && wsum > 0 {
			w = score[idx[j]] / wsum
		}
		if c.scale != 0 && c.scale != 1 {
			w *= float64(c.scale)
		}
		wgt[j] = float32(w)
	}
	return idx, wgt
}

// moeRouteCases builds the shapes the resident routes: Qwen-MoE's 256 experts top-8 and a Mixtral-like 8 top-2 (softmax, no
// bias), DeepSeek's group-limited sigmoid router with a bias, a case of exact ties, one with -inf logits and one with a NaN.
func moeRouteCases() []moeRouteCase {
	rng := rand.New(rand.NewPCG(7, 150))
	randn := func(n int, s float32) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(rng.NormFloat64()) * s
		}
		return v
	}
	zeros := func(n int) []float32 { return make([]float32, n) }
	var cs []moeRouteCase
	for i := range 4 {
		cs = append(cs, moeRouteCase{name: "softmax-256-top8", logits: randn(256, 2+float32(i)), bias: zeros(256), k: 8, norm: 1, scale: 1, nGroup: 1, topkGroup: 1})
		cs = append(cs, moeRouteCase{name: "softmax-8-top2", logits: randn(8, 2), bias: zeros(8), k: 2, norm: 1, scale: 1, nGroup: 1, topkGroup: 1})
		cs = append(cs, moeRouteCase{name: "sigmoid-grouped-256", logits: randn(256, 1.5), bias: randn(256, 0.05), k: 8, sigmoid: 1, norm: 1, scale: 2.5, nGroup: 8, topkGroup: 4})
	}
	tie := randn(256, 1)
	for i := 0; i < 256; i += 16 {
		tie[i] = 4 // sixteen equal maxima: each round must take the lowest index left
	}
	cs = append(cs, moeRouteCase{name: "ties-256", logits: tie, bias: zeros(256), k: 8, norm: 0, scale: 1, nGroup: 1, topkGroup: 1})
	odd := randn(256, 1)
	for i := 0; i < 256; i += 3 {
		odd[i] = float32(math.Inf(-1))
	}
	cs = append(cs, moeRouteCase{name: "neg-inf-256", logits: odd, bias: zeros(256), k: 8, norm: 1, scale: 1, nGroup: 1, topkGroup: 1})
	// A NaN logit makes the softmax sum NaN, so no sel is above -inf and every round takes index 0: the empty pick.
	nan := randn(256, 1)
	nan[17] = float32(math.NaN())
	cs = append(cs, moeRouteCase{name: "nan-256", logits: nan, bias: zeros(256), k: 8, norm: 1, scale: 1, nGroup: 1, topkGroup: 1})
	return cs
}

// TestMoERoute_anyBlockSize holds moe_route to its contract at every block size the kernel admits: the outputs of one launch
// at 1, 32, 100, 256 and 1024 threads must be the same bits (what is parallel is exact in any order; what depends on order stays
// on thread 0), and must match the serial contract in Go: the same experts in the same order, weights to 1e-6.
func TestMoERoute_anyBlockSize(t *testing.T) {
	if err := gc.Init(); err != nil {
		t.Skipf("cuInit: %v", err)
	}
	dev, err := gc.GetDevice(0)
	if err != nil {
		t.Skipf("no device: %v", err)
	}
	ctx, err := dev.Primary()
	if err != nil {
		t.Skipf("no context: %v", err)
	}
	t.Cleanup(func() { ctx.Close() })
	bg := context.Background()
	mod, err := ctx.LoadModule(moePTX)
	if err != nil {
		t.Fatalf("moe module: %v", err)
	}
	fRoute, err := mod.Function("moe_route")
	if err != nil {
		t.Fatalf("moe_route: %v", err)
	}
	stream := mustStream(t, ctx)

	run := func(c moeRouteCase, threads int) ([]uint32, []float32) {
		t.Helper()
		nE := len(c.logits)
		dLogits, dBias := mustAlloc[float32](t, ctx, nE), mustAlloc[float32](t, ctx, nE)
		dIdx, dWgt := mustAlloc[uint32](t, ctx, c.k), mustAlloc[float32](t, ctx, c.k)
		if e := gc.CopyHtoD(bg, dLogits, c.logits); e != nil {
			t.Fatalf("upload logits: %v", e)
		}
		if e := gc.CopyHtoD(bg, dBias, c.bias); e != nil {
			t.Fatalf("upload bias: %v", e)
		}
		sentinelI, sentinelW := slices.Repeat([]uint32{0xdead}, c.k), slices.Repeat([]float32{-7}, c.k)
		if e := gc.CopyHtoD(bg, dIdx, sentinelI); e != nil {
			t.Fatalf("upload sentinel: %v", e)
		}
		if e := gc.CopyHtoD(bg, dWgt, sentinelW); e != nil {
			t.Fatalf("upload sentinel: %v", e)
		}
		if e := fRoute.LaunchOn(bg, stream, gc.LaunchConfig{GridX: 1, GridY: 1, GridZ: 1, BlockX: uint32(threads), BlockY: 1, BlockZ: 1},
			gc.Arg(dLogits), gc.Arg(dBias), gc.Arg(dIdx), gc.Arg(dWgt),
			gc.ArgValue(int32(len(c.logits))), gc.ArgValue(int32(c.k)), gc.ArgValue(int32(c.sigmoid)), gc.ArgValue(int32(c.norm)),
			gc.ArgValue(c.scale), gc.ArgValue(int32(c.nGroup)), gc.ArgValue(int32(c.topkGroup))); e != nil {
			t.Fatalf("%s at %d threads: launch: %v", c.name, threads, e)
		}
		if e := stream.Synchronize(bg); e != nil {
			t.Fatalf("%s at %d threads: sync: %v", c.name, threads, e)
		}
		idx, wgt := make([]uint32, c.k), make([]float32, c.k)
		if e := gc.CopyDtoH(bg, idx, dIdx); e != nil {
			t.Fatalf("download idx: %v", e)
		}
		if e := gc.CopyDtoH(bg, wgt, dWgt); e != nil {
			t.Fatalf("download wgt: %v", e)
		}
		return idx, wgt
	}

	for _, c := range moeRouteCases() {
		refIdx, refWgt := run(c, 1)
		if slices.Contains(refIdx, 0xdead) {
			t.Fatalf("%s: the one-thread launch left a sentinel in its output %v", c.name, refIdx)
		}
		for _, threads := range []int{32, 100, 256, 1024} {
			idx, wgt := run(c, threads)
			if !slices.Equal(idx, refIdx) {
				t.Errorf("%s: %d threads chose %v, one thread %v", c.name, threads, idx, refIdx)
			}
			for j := range wgt {
				if math.Float32bits(wgt[j]) != math.Float32bits(refWgt[j]) && !(isNaN32(wgt[j]) && isNaN32(refWgt[j])) {
					t.Errorf("%s: %d threads weight[%d] = %08x, one thread %08x: not the same bits",
						c.name, threads, j, math.Float32bits(wgt[j]), math.Float32bits(refWgt[j]))
				}
			}
		}
		wantIdx, wantWgt := moeRouteSerial(c)
		if !slices.Equal(refIdx, wantIdx) {
			t.Errorf("%s: moe_route chose %v, the serial contract %v", c.name, refIdx, wantIdx)
		}
		for j := range refWgt {
			if isNaN32(refWgt[j]) != isNaN32(wantWgt[j]) {
				t.Errorf("%s: weight[%d] = %g, the serial contract %g", c.name, j, refWgt[j], wantWgt[j])
			} else if d := math.Abs(float64(refWgt[j]) - float64(wantWgt[j])); d > 1e-6*math.Max(1, math.Abs(float64(wantWgt[j]))) {
				t.Errorf("%s: weight[%d] = %g, the serial contract %g", c.name, j, refWgt[j], wantWgt[j])
			}
		}
	}
}

func isNaN32(f float32) bool { return f != f }

// TestQwen4RouteRows_anyBlockSize holds q4_route_rows, moe_route for M rows, to the same contract: three rows a launch (the case's
// logits, then the same rotated), the same bits at 1, 32, 100, 256 and 1024 threads, and each row's experts those of the serial
// contract, weights to 1e-6. It routes without groups, so the grouped cases are left out.
func TestQwen4RouteRows_anyBlockSize(t *testing.T) {
	if err := gc.Init(); err != nil {
		t.Skipf("cuInit: %v", err)
	}
	dev, err := gc.GetDevice(0)
	if err != nil {
		t.Skipf("no device: %v", err)
	}
	ctx, err := dev.Primary()
	if err != nil {
		t.Skipf("no context: %v", err)
	}
	t.Cleanup(func() { ctx.Close() })
	bg := context.Background()
	mod, err := ctx.LoadModule(qwen4RowsPTX)
	if err != nil {
		t.Fatalf("qwen4_rows module: %v", err)
	}
	fRoute, err := mod.Function("q4_route_rows")
	if err != nil {
		t.Fatalf("q4_route_rows: %v", err)
	}
	stream := mustStream(t, ctx)
	const rows = 3

	run := func(c moeRouteCase, all []float32, threads int) ([]uint32, []float32) {
		t.Helper()
		nE := len(c.logits)
		dLogits, dBias := mustAlloc[float32](t, ctx, rows*nE), mustAlloc[float32](t, ctx, nE)
		dIdx, dWgt := mustAlloc[uint32](t, ctx, rows*c.k), mustAlloc[float32](t, ctx, rows*c.k)
		for _, up := range []error{gc.CopyHtoD(bg, dLogits, all), gc.CopyHtoD(bg, dBias, c.bias),
			gc.CopyHtoD(bg, dIdx, slices.Repeat([]uint32{0xdead}, rows*c.k)), gc.CopyHtoD(bg, dWgt, slices.Repeat([]float32{-7}, rows*c.k))} {
			if up != nil {
				t.Fatalf("upload: %v", up)
			}
		}
		if e := fRoute.LaunchOn(bg, stream, gc.LaunchConfig{GridX: rows, GridY: 1, GridZ: 1, BlockX: uint32(threads), BlockY: 1, BlockZ: 1},
			gc.Arg(dLogits), gc.Arg(dBias), gc.Arg(dIdx), gc.Arg(dWgt),
			gc.ArgValue(int32(nE)), gc.ArgValue(int32(c.k)), gc.ArgValue(int32(c.sigmoid)), gc.ArgValue(int32(c.norm)),
			gc.ArgValue(c.scale)); e != nil {
			t.Fatalf("%s at %d threads: launch: %v", c.name, threads, e)
		}
		if e := stream.Synchronize(bg); e != nil {
			t.Fatalf("%s at %d threads: sync: %v", c.name, threads, e)
		}
		idx, wgt := make([]uint32, rows*c.k), make([]float32, rows*c.k)
		if e := gc.CopyDtoH(bg, idx, dIdx); e != nil {
			t.Fatalf("download idx: %v", e)
		}
		if e := gc.CopyDtoH(bg, wgt, dWgt); e != nil {
			t.Fatalf("download wgt: %v", e)
		}
		return idx, wgt
	}

	for _, c := range moeRouteCases() {
		if c.nGroup > 1 {
			continue
		}
		nE := len(c.logits)
		all := make([]float32, 0, rows*nE)
		for m := range rows {
			off := (m * 7) % nE
			all = append(append(all, c.logits[off:]...), c.logits[:off]...)
		}
		refIdx, refWgt := run(c, all, 1)
		if slices.Contains(refIdx, 0xdead) {
			t.Fatalf("%s: the one-thread launch left a sentinel in its output %v", c.name, refIdx)
		}
		for _, threads := range []int{32, 100, 256, 1024} {
			idx, wgt := run(c, all, threads)
			if !slices.Equal(idx, refIdx) {
				t.Errorf("%s: %d threads chose %v, one thread %v", c.name, threads, idx, refIdx)
			}
			for j := range wgt {
				if math.Float32bits(wgt[j]) != math.Float32bits(refWgt[j]) && !(isNaN32(wgt[j]) && isNaN32(refWgt[j])) {
					t.Errorf("%s: %d threads weight[%d] = %08x, one thread %08x: not the same bits",
						c.name, threads, j, math.Float32bits(wgt[j]), math.Float32bits(refWgt[j]))
				}
			}
		}
		for m := range rows {
			row := c
			row.logits = all[m*nE : (m+1)*nE]
			wantIdx, wantWgt := moeRouteSerial(row)
			gotIdx, gotWgt := refIdx[m*c.k:(m+1)*c.k], refWgt[m*c.k:(m+1)*c.k]
			if !slices.Equal(gotIdx, wantIdx) {
				t.Errorf("%s row %d: q4_route_rows chose %v, the serial contract %v", c.name, m, gotIdx, wantIdx)
			}
			for j := range gotWgt {
				if isNaN32(gotWgt[j]) != isNaN32(wantWgt[j]) {
					t.Errorf("%s row %d: weight[%d] = %g, the serial contract %g", c.name, m, j, gotWgt[j], wantWgt[j])
				} else if d := math.Abs(float64(gotWgt[j]) - float64(wantWgt[j])); d > 1e-6*math.Max(1, math.Abs(float64(wantWgt[j]))) {
					t.Errorf("%s row %d: weight[%d] = %g, the serial contract %g", c.name, m, j, gotWgt[j], wantWgt[j])
				}
			}
		}
	}
}
