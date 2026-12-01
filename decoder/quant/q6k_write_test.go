package quant

import (
	"math"
	"math/rand/v2"
	"testing"
)

// ggmlQ6KRow decodes Q6_K blocks as ggml's dequantize_row_q6_K does.
func ggmlQ6KRow(raw []byte, n int) []float32 {
	out := make([]float32, n)
	for b := range n / 256 {
		blk := raw[b*210 : (b+1)*210]
		d := f16ToF32(uint16(blk[208]) | uint16(blk[209])<<8)
		y := out[b*256 : (b+1)*256]
		for half := range 2 {
			ql, qh, sc := blk[64*half:], blk[128+32*half:], blk[192+8*half:]
			yy := y[128*half:]
			for l := range 32 {
				is := l / 16
				q1 := int(ql[l]&0xF|(qh[l]>>0&3)<<4) - 32
				q2 := int(ql[l+32]&0xF|(qh[l]>>2&3)<<4) - 32
				q3 := int(ql[l]>>4|(qh[l]>>4&3)<<4) - 32
				q4 := int(ql[l+32]>>4|(qh[l]>>6&3)<<4) - 32
				yy[l] = d * float32(int8(sc[is])) * float32(q1)
				yy[l+32] = d * float32(int8(sc[is+2])) * float32(q2)
				yy[l+64] = d * float32(int8(sc[is+4])) * float32(q3)
				yy[l+96] = d * float32(int8(sc[is+6])) * float32(q4)
			}
		}
	}
	return out
}

func q6kErr(src, back, imp []float32) (weighted, rel float64) {
	var e2, s2 float64
	for i := range src {
		d := float64(src[i] - back[i])
		w := 1.0
		if imp != nil {
			w = float64(imp[i])
		}
		weighted += w * d * d
		e2 += d * d
		s2 += float64(src[i]) * float64(src[i])
	}
	return weighted, math.Sqrt(e2 / s2)
}

func TestQ6KQuantizeRow_roundTripsClosely(t *testing.T) {
	r := rand.New(rand.NewPCG(13, 14))
	for trial := range 10 {
		src := randRow(r, 512, trial%2 == 1)
		dst := make([]byte, 2*210)
		if err := Q6KQuantizeRow(src, nil, dst); err != nil {
			t.Fatal(err)
		}
		// ggml's own Q6_K lands near 1.8% on Gaussian rows and 3.4% on these heavy-tailed ones (its x² weighting
		// spends the steps on the large values).
		bound := 0.025
		if trial%2 == 1 {
			bound = 0.04
		}
		if _, rel := q6kErr(src, ggmlQ6KRow(dst, 512), nil); rel > bound {
			t.Errorf("trial %d: relative RMS error %.4f, want under %.1f%%", trial, rel, 100*bound)
		}
	}
	// An all-zero block is all zero bytes; a row with one sub-block lit keeps the rest at zero.
	src := make([]float32, 256)
	dst := make([]byte, 210)
	for i := range dst {
		dst[i] = 0xAA
	}
	if err := Q6KQuantizeRow(src, nil, dst); err != nil {
		t.Fatal(err)
	}
	for i, b := range dst {
		if b != 0 {
			t.Fatalf("zero block: byte %d = %#x", i, b)
		}
	}
	src[40] = 1
	if err := Q6KQuantizeRow(src, nil, dst); err != nil {
		t.Fatal(err)
	}
	back := ggmlQ6KRow(dst, 256)
	for i, v := range back {
		want := float32(0)
		if i == 40 {
			want = 1
		}
		if math.Abs(float64(v-want)) > 0.02 {
			t.Errorf("one lit value: element %d decodes to %v, want %v", i, v, want)
		}
	}
}

func TestQ6KQuantizeRow_importanceHelpsTheLoudColumns(t *testing.T) {
	r := rand.New(rand.NewPCG(15, 16))
	var withImp, without float64
	for range 30 {
		src := randRow(r, 512, true)
		imp := make([]float32, 512)
		for i := range imp {
			imp[i] = float32(0.5 + r.Float64())
		}
		for _, c := range []int{37, 300, 301, 450} {
			imp[c] *= 1000
		}
		a, b := make([]byte, 420), make([]byte, 420)
		if err := Q6KQuantizeRow(src, imp, a); err != nil {
			t.Fatal(err)
		}
		if err := Q6KQuantizeRow(src, nil, b); err != nil {
			t.Fatal(err)
		}
		wa, _ := q6kErr(src, ggmlQ6KRow(a, 512), imp)
		wb, _ := q6kErr(src, ggmlQ6KRow(b, 512), imp)
		withImp += wa
		without += wb
	}
	if withImp >= without {
		t.Errorf("importance-weighted error %g is not below the unweighted quantizer's %g", withImp, without)
	}
}

func TestQ6KQuantizeRow_refuses(t *testing.T) {
	ok := randRow(rand.New(rand.NewPCG(17, 18)), 256, false)
	nan := append([]float32(nil), ok...)
	nan[5] = float32(math.NaN())
	neg := make([]float32, 256)
	neg[9] = -1
	for _, tc := range []struct {
		name     string
		src, imp []float32
		ndst     int
		sub      string
	}{
		{"width 128", ok[:128], nil, 105, "not a positive multiple of 256"},
		{"empty", nil, nil, 0, "not a positive multiple of 256"},
		{"short dst", ok, nil, 209, "dst of 209 bytes, want 210"},
		{"importance width", ok, make([]float32, 128), 210, "128 importance values for 256 columns"},
		{"NaN value", nan, nil, 210, "column 5"},
		{"negative importance", ok, neg, 210, "importance at column 9"},
	} {
		wantErr(t, tc.name, Q6KQuantizeRow(tc.src, tc.imp, make([]byte, tc.ndst)), tc.sub)
	}
}

func TestF16Conversions(t *testing.T) {
	for _, tc := range []struct {
		f float32
		h uint16
	}{
		{0, 0}, {1, 0x3C00}, {-2, 0xC000}, {65504, 0x7BFF}, {1e6, 0x7C00},
		{float32(math.Ldexp(1, -24)), 0x0001},     // smallest subnormal
		{float32(math.Ldexp(1, -25)), 0x0000},     // half of it: a tie, to even
		{float32(math.Ldexp(3, -25)), 0x0002},     // 1.5 of it: a tie, to even (2)
		{1 + float32(math.Ldexp(1, -11)), 0x3C00}, // a tie above 1, to even
		{1 + float32(math.Ldexp(3, -11)), 0x3C02}, // a tie, to even upward
	} {
		if got := f32ToF16(tc.f); got != tc.h {
			t.Errorf("f32ToF16(%v) = %#04x, want %#04x", tc.f, got, tc.h)
		}
	}
	for h := range 0x10000 {
		v := f16ToF32(uint16(h))
		if v != v { // NaN
			continue
		}
		if got := f32ToF16(v); got != uint16(h) {
			t.Fatalf("%#04x -> %v -> %#04x", h, v, got)
		}
	}
}
