//go:build cuda

package towers

import (
	"fmt"
	"math"
	"math/rand"
	"os"
	"testing"
	"time"

	gpu "github.com/townsendmerino/goinfer/backend/cuda/internal/gpudev"
	"github.com/townsendmerino/goinfer/internal/testgate"
)

// The segmented attention kernel's gate (tower_attn_seg.cu): on random inputs at EmbeddingGemma 2's
// head dims, 256 over 2 kv heads and 512 over 1 (and over as many kv heads as query heads), at scale 1 as its tower
// runs it, one launch over packed segments against the kernel it replaces (aikit's, per segment, on k and v widened to
// the query heads) and against a float64 reference, then each planted kernel defect required red. The tower runs no
// windowed attention on the device (an input past the sliding window goes to the CPU forward), so there is no window
// case. Needs a CUDA device; skips without one.

// widenKV copies kv head h/(nH/nKV) of x [rows, nKV*hd] to query head h: [rows, nH*hd].
func widenKV(x []float32, rows, nH, nKV, hd int) []float32 {
	out := make([]float32, rows*nH*hd)
	group := nH / nKV
	for r := range rows {
		for h := range nH {
			copy(out[(r*nH+h)*hd:(r*nH+h+1)*hd], x[(r*nKV+h/group)*hd:(r*nKV+h/group+1)*hd])
		}
	}
	return out
}

// runSegAttn runs attentionSegments over q [rows, nH*hd] and k, v [rows, nKV*hd] packed as lens, and returns the output.
func runSegAttn(t testing.TB, ops *towerOps, q, k, v []float32, lens []int, nH, nKV, hd int, scale float32) []float32 {
	t.Helper()
	out := make([]float32, len(q))
	off := make([]int32, len(lens)+1)
	maxT := 0
	for i, n := range lens {
		off[i+1] = off[i] + int32(n)
		maxT = max(maxT, n)
	}
	err := ops.do(func() error {
		defer ops.releaseScratch()
		qb, kb, vb, ob, sb := ops.af(len(q)), ops.af(len(k)), ops.af(len(v)), ops.af(len(q)), ops.ai(len(off))
		for _, u := range []struct {
			b Buffer
			v []float32
		}{{qb, q}, {kb, k}, {vb, v}} {
			if e := gpu.Upload(u.b, u.v); e != nil {
				return e
			}
		}
		if e := gpu.Upload(sb, off); e != nil {
			return e
		}
		if e := ops.attentionSegments(qb, kb, vb, ob, sb, len(lens), maxT, nH, nKV, hd, scale); e != nil {
			return e
		}
		if e := ops.finish(); e != nil {
			return e
		}
		return gpu.Download(ob, out)
	})
	if err != nil {
		t.Fatal(err)
	}
	return out
}

// segCase is a packed batch of segments with its random q, k and v.
type segCase struct {
	name            string
	lens            []int
	nH, nKV, hd     int
	amp             float64 // q and k scale: the score's spread is amp^2 sqrt(hd) at scale 1
	rows            int
	q, k, v, kw, vw []float32
	segs            []int // cumulative row offsets
}

func newSegCase(name string, lens []int, nH, nKV, hd int, amp float64) *segCase {
	c := &segCase{name: name, lens: lens, nH: nH, nKV: nKV, hd: hd, amp: amp, segs: []int{0}}
	for _, n := range lens {
		c.rows += n
		c.segs = append(c.segs, c.rows)
	}
	c.q = attnData(1, c.rows*nH*hd, amp)
	c.k = attnData(2, c.rows*nKV*hd, amp)
	c.v = attnData(3, c.rows*nKV*hd, 1)
	c.kw, c.vw = widenKV(c.k, c.rows, nH, nKV, hd), widenKV(c.v, c.rows, nH, nKV, hd)
	return c
}

// refErr is got's worst error against the float64 reference over each segment's first, last and some random rows.
func (c *segCase) refErr(got []float32) float64 {
	stride := c.nH * c.hd
	var worst float64
	rng := rand.New(rand.NewSource(7))
	for si := 1; si < len(c.segs); si++ {
		lo, hi := c.segs[si-1], c.segs[si]
		n := hi - lo
		rows := []int{0, n - 1}
		for range min(n, 6) {
			rows = append(rows, rng.Intn(n))
		}
		ref := attnRef(c.q[lo*stride:hi*stride], c.kw[lo*stride:hi*stride], c.vw[lo*stride:hi*stride], n, c.nH, c.hd, 1, rows)
		worst = math.Max(worst, attnMaxErr(got[lo*stride:hi*stride], ref, stride))
	}
	return worst
}

func maxAbsDiff(a, b []float32) float64 {
	var d float64
	for i := range a {
		d = math.Max(d, math.Abs(float64(a[i])-float64(b[i])))
	}
	return d
}

// mixedLens is n segment lengths from 1 to 513, odd and even, deterministic.
func mixedLens(n int) []int {
	out := make([]int, n)
	for i := range out {
		out[i] = 1 + (i*157+12)%513
	}
	out[0], out[n-1] = 513, 1
	return out
}

func TestTowerAttnSeg_matchesCurrent(t *testing.T) {
	ops := newTestTower(t, 64)
	var cases []*segCase
	for _, g := range []struct{ hd, nKV int }{{256, 2}, {512, 1}, {256, 4}, {512, 4}} {
		for _, amp := range []float64{0.25, 1} {
			tag := fmt.Sprintf("hd%d kv%d amp%g", g.hd, g.nKV, amp)
			cases = append(cases,
				newSegCase(tag+" one 513", []int{513}, 4, g.nKV, g.hd, amp),
				newSegCase(tag+" odd 1,7,33,65,127", []int{1, 7, 33, 65, 127}, 4, g.nKV, g.hd, amp),
				newSegCase(tag+" 32 mixed", mixedLens(32), 4, g.nKV, g.hd, amp))
		}
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			got := runSegAttn(t, ops, c.q, c.k, c.v, c.lens, c.nH, c.nKV, c.hd, 1)
			cur := runAttn(t, ops, c.q, c.kw, c.vw, c.rows, c.nH, c.hd, 1, c.segs)
			dCur, eNew, eCur := maxAbsDiff(got, cur), c.refErr(got), c.refErr(cur)
			fmt.Fprintf(os.Stderr, "[eg2 attn] %-36s max |new - current| %.2e; vs float64: new %.2e, current %.2e\n", c.name, dCur, eNew, eCur)
			if dCur > 2e-5 {
				t.Errorf("max |new - current| %.3e over 2e-5", dCur)
			}
			// float32 scores carry an error that grows with their spread (amp 1 at head dim 512 is a spread of 23), so
			// the reference bar is 5e-5 or a quarter over the current kernel's own error, whichever is larger.
			if bar := max(5e-5, 1.25*eCur); eNew > bar {
				t.Errorf("max |new - float64| %.3e over %.3e (the current kernel's is %.3e)", eNew, bar, eCur)
			}
		})
	}
}

// TestTowerAttnSeg_plantedDefects: each kernel defect alone must push the error far past the bar on a shape that can see
// it (as TestTowerAttn_plantedDefects does for tower_attn_hd*): the running-max defect needs sharp scores over several key
// tiles, the key-mask defect a flat softmax over a short segment whose length is not a multiple of the 32-key tile.
func TestTowerAttnSeg_plantedDefects(t *testing.T) {
	ops := newTestTower(t, 64)
	for _, d := range []struct {
		d    int
		name string
		lens []int
		amp  float64
	}{
		{1, "no rescale when the running max moves", []int{300, 97}, 1},
		{2, "key mask one past the segment", []int{33, 45}, 0.05},
		{3, "V chunk read one key late", []int{300, 97}, 0.5},
	} {
		for _, g := range []struct{ hd, nKV int }{{256, 2}, {512, 1}} {
			c := newSegCase(d.name, d.lens, 4, g.nKV, g.hd, d.amp)
			clean := c.refErr(runSegAttn(t, ops, c.q, c.k, c.v, c.lens, c.nH, c.nKV, c.hd, 1))
			var e float64
			t.Run(fmt.Sprintf("defect %d hd %d", d.d, g.hd), func(t *testing.T) {
				testgate.SetForTest(t, &towerAttnDefect, d.d)
				e = c.refErr(runSegAttn(t, ops, c.q, c.k, c.v, c.lens, c.nH, c.nKV, c.hd, 1))
			})
			fmt.Fprintf(os.Stderr, "[eg2 attn] planted (%d) %s, hd %d: max |err| %.3e (unplanted %.1e)\n", d.d, d.name, g.hd, e, clean)
			if clean > 5e-5 {
				t.Errorf("(%d) hd %d: the unplanted kernel already misses the bar on this shape (%.3e)", d.d, g.hd, clean)
			}
			if e < 1e-3 {
				t.Errorf("planted defect (%d) %s at hd %d left the error at %.3e: the test cannot see it", d.d, d.name, g.hd, e)
			}
		}
	}
}

// TestTowerAttnSeg_speed is the kernel's exploratory rate against the current path on a packed batch of 32 inputs of 513
// rows at each head dim (one layer's attention; the current path is the per-input aikit kernel on widened k and v).
func TestTowerAttnSeg_speed(t *testing.T) {
	testgate.RequireMeasure(t)
	ops := newTestTower(t, 64)
	lens := make([]int, 32)
	for i := range lens {
		lens[i] = 513
	}
	for _, g := range []struct{ hd, nKV int }{{256, 2}, {512, 1}} {
		c := newSegCase("speed", lens, 4, g.nKV, g.hd, 0.25)
		timeIt := func(f func()) time.Duration {
			f()
			t0 := time.Now()
			for range 3 {
				f()
			}
			return time.Since(t0) / 3
		}
		dn := timeIt(func() { runSegAttn(t, ops, c.q, c.k, c.v, c.lens, c.nH, c.nKV, c.hd, 1) })
		dc := timeIt(func() { runAttn(t, ops, c.q, c.kw, c.vw, c.rows, c.nH, c.hd, 1, c.segs) })
		fl := 4 * 513.0 * 513 * float64(g.hd) * 4 * 32
		fmt.Fprintf(os.Stderr, "[eg2 attn] hd %d, 32 x 513: segmented %.1f ms (%.2f TFLOPS), current %.1f ms (%.2f TFLOPS), %.1fx (includes the upload and download; exploratory)\n",
			g.hd, dn.Seconds()*1e3, fl/dn.Seconds()/1e12, dc.Seconds()*1e3, fl/dc.Seconds()/1e12, dc.Seconds()/dn.Seconds())
	}
}
