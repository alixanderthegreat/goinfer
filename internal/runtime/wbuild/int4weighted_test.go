package wbuild

import (
	"bytes"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/townsendmerino/aikit/linalg"
)

// decodeInt4Row is what the kernels read: (nibble-8) * binary16(scale).
func decodeInt4Row(packed []byte, scales []float32, cols, group int) []float32 {
	out := make([]float32, cols)
	for k := range cols {
		nib := packed[k/2] >> (4 * (k & 1)) & 0x0F
		out[k] = float32(int(nib)-8) * f16Round(scales[k/group])
	}
	return out
}

func weightedRowErr(w, imp, got []float32) float64 {
	var e float64
	for k := range w {
		d := float64(w[k]) - float64(got[k])
		e += float64(imp[k]) * d * d
	}
	return e
}

func testRow(rng *rand.Rand, cols int, heavy bool) []float32 {
	w := make([]float32, cols)
	for k := range w {
		w[k] = float32(rng.NormFloat64())
		if heavy && rng.IntN(16) == 0 {
			w[k] *= 6
		}
	}
	return w
}

func testImportance(rng *rand.Rand, cols int) []float32 {
	imp := make([]float32, cols)
	for k := range imp {
		imp[k] = float32(math.Exp(rng.NormFloat64() * 2)) // a few columns dominate, as an imatrix's do
	}
	return imp
}

// TestInt4Weighted_noImportanceIsTheDefault: without an importance vector the bytes are linalg's default, exactly.
func TestInt4Weighted_noImportanceIsTheDefault(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	for _, cols := range []int{32, 96, 100, 4096} {
		w := testRow(rng, cols, true)
		g := (cols + Int4GroupSize - 1) / Int4GroupSize
		p1, p2 := make([]byte, (cols+1)/2), make([]byte, (cols+1)/2)
		s1, s2 := make([]float32, g), make([]float32, g)
		linalg.QuantizeGroupInt4Row(w, cols, Int4GroupSize, p1, s1)
		QuantizeInt4RowWeighted(w, nil, cols, Int4GroupSize, p2, s2)
		if !bytes.Equal(p1, p2) || !slices.Equal(s1, s2) {
			t.Errorf("cols %d: nil importance differs from linalg.QuantizeGroupInt4Row", cols)
		}
	}
}

// TestInt4Weighted_neverWorseThanTheDefault: on the importance-weighted error, as decode reads the result, every row is
// at most the default's, and over many rows it is clearly better.
func TestInt4Weighted_neverWorseThanTheDefault(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 4))
	const cols = 512
	g := cols / Int4GroupSize
	var sumDef, sumW float64
	for r := range 200 {
		w, imp := testRow(rng, cols, r%2 == 0), testImportance(rng, cols)
		pd, pw := make([]byte, cols/2), make([]byte, cols/2)
		sd, sw := make([]float32, g), make([]float32, g)
		linalg.QuantizeGroupInt4Row(w, cols, Int4GroupSize, pd, sd)
		QuantizeInt4RowWeighted(w, imp, cols, Int4GroupSize, pw, sw)
		ed := weightedRowErr(w, imp, decodeInt4Row(pd, sd, cols, Int4GroupSize))
		ew := weightedRowErr(w, imp, decodeInt4Row(pw, sw, cols, Int4GroupSize))
		if ew > ed*(1+1e-9) {
			t.Fatalf("row %d: weighted error %g, the default's %g", r, ew, ed)
		}
		sumDef, sumW = sumDef+ed, sumW+ew
	}
	if sumW > 0.9*sumDef {
		t.Errorf("weighted error %g against the default's %g: want at least 10%% lower over 200 rows", sumW, sumDef)
	}
}

// TestInt4Weighted_followsTheImportance: one column a thousand times as important as the rest is reproduced much more
// closely, on average, than the default reproduces it. Not in every row: the search minimizes the weighted total, which
// can give the hot column a hair back where that buys more on the other 31.
func TestInt4Weighted_followsTheImportance(t *testing.T) {
	rng := rand.New(rand.NewPCG(5, 6))
	const cols, n = 32, 300
	var errDef, errW float64
	for range n {
		w := testRow(rng, cols, false)
		imp := slices.Repeat([]float32{1}, cols)
		hot := rng.IntN(cols)
		imp[hot] = 1000
		pd, pw := make([]byte, cols/2), make([]byte, cols/2)
		sd, sw := make([]float32, 1), make([]float32, 1)
		linalg.QuantizeGroupInt4Row(w, cols, Int4GroupSize, pd, sd)
		QuantizeInt4RowWeighted(w, imp, cols, Int4GroupSize, pw, sw)
		dd := float64(w[hot] - decodeInt4Row(pd, sd, cols, Int4GroupSize)[hot])
		dw := float64(w[hot] - decodeInt4Row(pw, sw, cols, Int4GroupSize)[hot])
		errDef, errW = errDef+dd*dd, errW+dw*dw
	}
	if errW > 0.5*errDef {
		t.Errorf("hot column squared error %g against the default's %g: want under half", errW, errDef)
	}
}

// TestInt4Weighted_edges: an all-zero group gets the default's scale 1 and code 0; a row whose width is not a multiple
// of the group (the last group short, an odd width) packs every element where decode looks for it.
func TestInt4Weighted_edges(t *testing.T) {
	zero := make([]float32, 64)
	p, s := make([]byte, 32), make([]float32, 2)
	QuantizeInt4RowWeighted(zero, slices.Repeat([]float32{1}, 64), 64, Int4GroupSize, p, s)
	if s[0] != 1 || s[1] != 1 || slices.ContainsFunc(p, func(b byte) bool { return b != 0x88 }) {
		t.Errorf("all-zero row: scales %v, packed %x", s, p[:4])
	}
	rng := rand.New(rand.NewPCG(7, 8))
	const cols = 45
	w, imp := testRow(rng, cols, true), testImportance(rng, cols)
	p, s = make([]byte, (cols+1)/2), make([]float32, 2)
	QuantizeInt4RowWeighted(w, imp, cols, Int4GroupSize, p, s)
	got := decodeInt4Row(p, s, cols, Int4GroupSize)
	for k := range cols {
		if math.Abs(float64(got[k]-w[k])) > 0.6*float64(f16Round(abs32(s[k/Int4GroupSize])))+1e-6 && math.Abs(float64(w[k])) < 7*float64(abs32(s[k/Int4GroupSize])) {
			t.Errorf("col %d: %g decodes to %g (scale %g)", k, w[k], got[k], s[k/Int4GroupSize])
		}
	}
}

func abs32(x float32) float32 { return float32(math.Abs(float64(x))) }

// int4Bytes streams rows x cols through h at int4 and returns the canonical codes and binary16 scales.
func int4Bytes(t *testing.T, h *Hooks, rows, cols int, w []float32) ([]byte, []uint16) {
	t.Helper()
	wm, err := h.StreamQuantized(rows, cols, QuantInt4, func(r int, dst []float32) error {
		copy(dst, w[r*cols:(r+1)*cols])
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	q, s, _, ok := wm.Int4F16()
	if !ok {
		t.Fatal("no canonical int4 bytes")
	}
	return q, s
}

// TestInt4Weighted_hooksCarryTheImportance: a Hooks named for a tensor the lookup knows streams the weighted bytes; a
// name it does not know, a width it does not match, and the build's own Hooks (no tensor named: the logit tables)
// stream the default bytes, exactly.
func TestInt4Weighted_hooksCarryTheImportance(t *testing.T) {
	rng := rand.New(rand.NewPCG(9, 10))
	const rows, cols = 6, 128
	w := testRow(rng, rows*cols, true)
	imp := testImportance(rng, cols)
	h := Hooks{Int4Importance: func(name string, c int) []float32 {
		if name == "blk.0.attn_q.weight" && c == cols {
			return imp
		}
		if name == "blk.0.wrong_width.weight" {
			return imp[:cols-32]
		}
		return nil
	}}
	defQ, defS := int4Bytes(t, &Hooks{}, rows, cols, w)

	// What the weighted quantizer gives, row by row.
	g := cols / Int4GroupSize
	wantQ, wantS := make([]byte, rows*cols/2), make([]uint16, rows*g)
	sc := make([]float32, g)
	for r := range rows {
		QuantizeInt4RowWeighted(w[r*cols:(r+1)*cols], imp, cols, Int4GroupSize, wantQ[r*cols/2:(r+1)*cols/2], sc)
		linalg.F32ToF16Slice(wantS[r*g:(r+1)*g], sc)
	}
	hn := h.withInt4Importance("blk.0.attn_q.weight", cols)
	if q, s := int4Bytes(t, &hn, rows, cols, w); !bytes.Equal(q, wantQ) || !slices.Equal(s, wantS) {
		t.Error("a known tensor did not stream the weighted bytes")
	}
	if bytes.Equal(wantQ, defQ) && slices.Equal(wantS, defS) {
		t.Fatal("the weighted and default bytes are the same here, so this test shows nothing")
	}
	for name, hh := range map[string]Hooks{
		"unknown name":     h.withInt4Importance("blk.0.ffn_down.weight", cols),
		"wrong width":      h.withInt4Importance("blk.0.wrong_width.weight", cols),
		"the build's own":  h,
		"no lookup at all": (Hooks{}).withInt4Importance("blk.0.attn_q.weight", cols),
	} {
		if q, s := int4Bytes(t, &hh, rows, cols, w); !bytes.Equal(q, defQ) || !slices.Equal(s, defS) {
			t.Errorf("%s: not the default bytes", name)
		}
	}
}
