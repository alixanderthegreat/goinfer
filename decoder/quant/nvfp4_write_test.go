//go:build pending

// Spec for the NVFP4 writer (#25): the exact inverse of the reader in nvfp4.go,
// with an optional importance-weighted choice of each block's scale. Pending until
// the writer lands; run with -tags pending.

package quant

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

// e4m3Codes is every finite e4m3fn byte with a non-negative sign, ascending in value.
func e4m3Codes() []byte {
	var c []byte
	for b := range 0x7F { // 0x7F is NaN
		c = append(c, byte(b))
	}
	return c
}

func TestF32ToFP8E4M3_roundTripsEveryFiniteCode(t *testing.T) {
	for b := range 256 {
		if b == 0x7F || b == 0xFF {
			continue
		}
		v := FP8E4M3Table[b]
		got := F32ToFP8E4M3(v)
		if b == 0x80 { // -0 may come back as either zero
			if got != 0x00 && got != 0x80 {
				t.Errorf("-0 -> %#x, want 0x00 or 0x80", got)
			}
			continue
		}
		if got != byte(b) {
			t.Errorf("%v (code %#x) -> %#x", v, b, got)
		}
	}
}

func TestF32ToFP8E4M3_roundsToNearestEven(t *testing.T) {
	codes := e4m3Codes()
	for i := 0; i+1 < len(codes); i++ {
		lo, hi := codes[i], codes[i+1]
		a, b := FP8E4M3Table[lo], FP8E4M3Table[hi]
		mid := (a + b) / 2 // exact: codes carry at most 4 significant bits
		even := lo
		if lo&1 == 1 {
			even = hi
		}
		for _, sign := range []float32{1, -1} {
			sb := byte(0)
			if sign < 0 {
				sb = 0x80
			}
			check := func(x float32, want byte) {
				t.Helper()
				if got := F32ToFP8E4M3(sign * x); got != want|sb && !(want == 0 && got == 0) {
					t.Errorf("%v -> %#x, want %#x", sign*x, got, want|sb)
				}
			}
			check(mid, even)
			check(math.Nextafter32(mid, a), lo)
			check(math.Nextafter32(mid, b), hi)
		}
	}
}

func TestF32ToFP8E4M3_saturates(t *testing.T) {
	for _, tc := range []struct {
		x    float32
		want byte
	}{
		{448, 0x7E}, {464, 0x7E}, {500, 0x7E}, {1e30, 0x7E}, {float32(math.Inf(1)), 0x7E},
		{-448, 0xFE}, {-1e30, 0xFE}, {float32(math.Inf(-1)), 0xFE},
		{0, 0x00},
		{float32(math.Ldexp(1, -9)), 0x01},  // smallest subnormal
		{float32(math.Ldexp(1, -10)), 0x00}, // half of it ties to zero (even)
		{float32(math.Ldexp(1, -12)), 0x00}, // underflow
	} {
		if got := F32ToFP8E4M3(tc.x); got != tc.want {
			t.Errorf("%v -> %#x, want %#x", tc.x, got, tc.want)
		}
	}
}

func TestNVFP4F32ToE2M1_roundTripsEveryCode(t *testing.T) {
	for n, v := range e2m1 {
		got := NVFP4F32ToE2M1(v)
		if n == 0x8 || n == 0x0 {
			if got != 0x0 && got != 0x8 {
				t.Errorf("zero (nibble %#x) -> %#x", n, got)
			}
			continue
		}
		if got != byte(n) {
			t.Errorf("%v (nibble %#x) -> %#x", v, n, got)
		}
	}
}

func TestNVFP4F32ToE2M1_tiesAndSaturation(t *testing.T) {
	for _, tc := range []struct {
		x    float32
		want float32
	}{
		// Ties go to the even mantissa.
		{0.25, 0}, {0.75, 1}, {1.25, 1}, {1.75, 2}, {2.5, 2}, {3.5, 4}, {5, 4},
		// Off a tie, to the nearer.
		{0.26, 0.5}, {0.74, 0.5}, {2.51, 3}, {4.99, 4}, {5.01, 6},
		// Past the largest magnitude, saturate.
		{6, 6}, {7, 6}, {1e9, 6}, {float32(math.Inf(1)), 6},
	} {
		for _, s := range []float32{1, -1} {
			got := NVFP4E2M1Table[NVFP4F32ToE2M1(s*tc.x)]
			if got != s*tc.want && !(tc.want == 0 && got == 0) {
				t.Errorf("%v -> %v, want %v", s*tc.x, got, s*tc.want)
			}
		}
	}
	if NVFP4F32ToE2M1(0.5)&0xF0 != 0 {
		t.Error("the encoder must leave the high nibble clear")
	}
}

func TestNVFP4TensorGlobalScale(t *testing.T) {
	for _, tc := range []struct{ amax, want float32 }{
		{6 * 448, 1}, {3 * 448, 0.5}, {0, 1},
	} {
		if got := NVFP4TensorGlobalScale(tc.amax); got != tc.want {
			t.Errorf("amax %v -> %v, want %v", tc.amax, got, tc.want)
		}
	}
}

// One block worked by hand: every E2M1 magnitude times 2, so the block scale is
// exactly 2 (e4m3 0x40) and every value is representable.
var handBlock = []float32{0, 1, 2, 3, 4, 6, 8, 12, -1, -2, -3, -4, -6, -8, -12, 0}
var handPacked = []byte{0x10, 0x32, 0x54, 0x76, 0xA9, 0xCB, 0xED, 0x0F}

func TestNVFP4QuantizeRow_handBlock(t *testing.T) {
	for _, imp := range [][]float32{nil, slices.Repeat([]float32{1}, 16), {9, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 9}} {
		packed, scales := make([]byte, 8), make([]byte, 1)
		if err := NVFP4QuantizeRow(handBlock, imp, 1, packed, scales); err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(packed, handPacked) || scales[0] != 0x40 {
			t.Errorf("importance %v: packed % x scale %#x, want % x 0x40", imp, packed, scales[0], handPacked)
		}
		back := make([]float32, 16)
		if err := NVFP4DequantRow(packed, []float32{FP8E4M3Table[scales[0]]}, 1, 16, back); err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(back, handBlock) {
			t.Errorf("round trip %v, want %v", back, handBlock)
		}
	}
}

// standardRow is the reference recipe the writer must reproduce with nil importance:
// block scale = e4m3(amax/(6*global)), values rounded to nearest at that scale.
func standardRow(src []float32, global float32) (packed, scales []byte) {
	n := len(src) / 16
	packed, scales = make([]byte, n*8), make([]byte, n)
	for g := range n {
		blk := src[g*16 : (g+1)*16]
		var amax float32
		for _, v := range blk {
			amax = max(amax, float32(math.Abs(float64(v))))
		}
		scales[g] = F32ToFP8E4M3(amax / (6 * global))
		s := FP8E4M3Table[scales[g]] * global
		for j := range 8 {
			var lo, hi byte
			if s != 0 {
				lo, hi = NVFP4F32ToE2M1(blk[2*j]/s), NVFP4F32ToE2M1(blk[2*j+1]/s)
			}
			packed[g*8+j] = lo&0x0F | hi<<4
		}
	}
	return packed, scales
}

func randRow(r *rand.Rand, n int, heavy bool) []float32 {
	row := make([]float32, n)
	for i := range row {
		v := r.NormFloat64()
		if heavy && r.IntN(50) == 0 {
			v *= 40
		}
		row[i] = float32(v)
	}
	return row
}

func rowAmax(v []float32) float32 {
	var m float32
	for _, x := range v {
		m = max(m, float32(math.Abs(float64(x))))
	}
	return m
}

func TestNVFP4QuantizeRow_nilImportanceIsTheStandardRecipe(t *testing.T) {
	r := rand.New(rand.NewPCG(1, 2))
	for trial := range 20 {
		src := randRow(r, 256, trial%2 == 1)
		if trial == 3 {
			clear(src[16:32]) // an all-zero block
		}
		global := NVFP4TensorGlobalScale(rowAmax(src))
		packed, scales := make([]byte, 128), make([]byte, 16)
		if err := NVFP4QuantizeRow(src, nil, global, packed, scales); err != nil {
			t.Fatal(err)
		}
		wp, ws := standardRow(src, global)
		if !slices.Equal(packed, wp) || !slices.Equal(scales, ws) {
			t.Fatalf("trial %d: differs from the standard recipe\npacked % x\nwant   % x\nscales % x\nwant   % x", trial, packed, wp, scales, ws)
		}
	}
}

// weightedErr is sum over the block of imp[i]*(src[i]-dequant[i])^2, per block.
func weightedErr(t *testing.T, src, imp []float32, global float32, packed, scales []byte) []float64 {
	t.Helper()
	sc := make([]float32, len(scales))
	for i, b := range scales {
		sc[i] = FP8E4M3Table[b]
	}
	back := make([]float32, len(src))
	if err := NVFP4DequantRow(packed, sc, global, len(src), back); err != nil {
		t.Fatal(err)
	}
	e := make([]float64, len(scales))
	for i := range src {
		d := float64(src[i] - back[i])
		e[i/16] += float64(imp[i]) * d * d
	}
	return e
}

func TestNVFP4QuantizeRow_importanceNeverWorseAndHelps(t *testing.T) {
	r := rand.New(rand.NewPCG(3, 4))
	var stdTotal, impTotal float64
	for trial := range 40 {
		src := randRow(r, 512, trial%2 == 1)
		imp := make([]float32, len(src))
		for i := range imp {
			imp[i] = float32(0.5 + r.Float64())
		}
		// A few loud channels, like the outlier dimension of a residual stream.
		for _, c := range []int{37, 300, 301} {
			imp[c] *= 1000
		}
		if trial == 5 {
			clear(imp[64:80]) // a block nobody reads: falls back to the standard scale
		}
		global := NVFP4TensorGlobalScale(rowAmax(src))
		packed, scales := make([]byte, 256), make([]byte, 32)
		if err := NVFP4QuantizeRow(src, imp, global, packed, scales); err != nil {
			t.Fatal(err)
		}
		wp, ws := standardRow(src, global)
		got := weightedErr(t, src, imp, global, packed, scales)
		std := weightedErr(t, src, imp, global, wp, ws)
		for g := range got {
			if got[g] > std[g]*(1+1e-9) {
				t.Errorf("trial %d block %d: weighted error %g, worse than the standard recipe's %g", trial, g, got[g], std[g])
			}
			stdTotal += std[g]
			impTotal += got[g]
		}
		if trial == 5 && (scales[4] != ws[4] || !slices.Equal(packed[32:40], wp[32:40])) {
			t.Errorf("a zero-importance block should keep the standard scale and codes")
		}
	}
	// Searching the scale must actually buy something on rows like these.
	if impTotal >= 0.95*stdTotal {
		t.Errorf("importance-weighted error %g is not at least 5%% below the standard recipe's %g", impTotal, stdTotal)
	}
}

func TestNVFP4QuantizeRow_refuses(t *testing.T) {
	ok := randRow(rand.New(rand.NewPCG(5, 6)), 32, false)
	nan := slices.Clone(ok)
	nan[7] = float32(math.NaN())
	inf := slices.Clone(ok)
	inf[9] = float32(math.Inf(-1))
	negImp := slices.Repeat([]float32{1}, 32)
	negImp[3] = -1
	nanImp := slices.Repeat([]float32{1}, 32)
	nanImp[4] = float32(math.NaN())
	for _, tc := range []struct {
		name           string
		src, imp       []float32
		global         float32
		npacked, nscal int
		sub            string
	}{
		{"width 24", ok[:24], nil, 1, 12, 2, "not a positive multiple of 16"},
		{"empty", nil, nil, 1, 0, 0, "not a positive multiple of 16"},
		{"short packed", ok, nil, 1, 15, 2, "15 packed bytes"},
		{"short scales", ok, nil, 1, 16, 1, "1 scales for 2 blocks"},
		{"importance width", ok, make([]float32, 16), 1, 16, 2, "16 importance values for 32 columns"},
		{"NaN value", nan, nil, 1, 16, 2, "column 7"},
		{"infinite value", inf, nil, 1, 16, 2, "column 9"},
		{"negative importance", ok, negImp, 1, 16, 2, "importance at column 3"},
		{"NaN importance", ok, nanImp, 1, 16, 2, "importance at column 4"},
		{"zero global scale", ok, nil, 0, 16, 2, "global scale"},
		{"NaN global scale", ok, nil, float32(math.NaN()), 16, 2, "global scale"},
	} {
		err := NVFP4QuantizeRow(tc.src, tc.imp, tc.global, make([]byte, tc.npacked), make([]byte, tc.nscal))
		wantErr(t, tc.name, err, tc.sub)
	}
}

// The whole-matrix writer's output loads through the existing reader unchanged.
func TestNVFP4QuantizeMatrix_loadsThroughTheReader(t *testing.T) {
	const out, in = 6, 64
	r := rand.New(rand.NewPCG(7, 8))
	w := make([]float32, 0, out*in)
	for range out {
		w = append(w, randRow(r, in, true)...)
	}
	imp := make([]float32, in)
	for i := range imp {
		imp[i] = float32(0.1 + r.Float64())
	}
	for _, importance := range [][]float32{nil, imp} {
		packed, scales, global, err := NVFP4QuantizeMatrix(w, out, in, importance)
		if err != nil {
			t.Fatal(err)
		}
		if want := NVFP4TensorGlobalScale(rowAmax(w)); global != want {
			t.Errorf("global %v, want %v (from the matrix amax)", global, want)
		}
		if len(packed) != out*in/2 || len(scales) != out*in/16 {
			t.Fatalf("sizes %d, %d; want %d, %d", len(packed), len(scales), out*in/2, out*in/16)
		}
		st := openST(t, map[string]stTensor{
			"m.weight":         {"U8", []int{out, in / 2}, packed},
			"m.weight_scale":   {"F8_E4M3", []int{out, in / 16}, scales},
			"m.weight_scale_2": f32T([]int{1}, global),
		})
		got, err := NVFP4Reconstruct(st, "m.weight", in, out)
		if err != nil {
			t.Fatal(err)
		}
		// Row by row, the matrix writer is the row writer at the shared global scale.
		for row := range out {
			p, s := make([]byte, in/2), make([]byte, in/16)
			if err := NVFP4QuantizeRow(w[row*in:(row+1)*in], importance, global, p, s); err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(p, packed[row*in/2:(row+1)*in/2]) || !slices.Equal(s, scales[row*in/16:(row+1)*in/16]) {
				t.Errorf("importance %v: row %d differs from NVFP4QuantizeRow", importance != nil, row)
			}
		}
		// The standard recipe's output is close: within the largest E2M1 step at each
		// block's scale. (A searched scale may clip a quiet column on purpose.)
		for i, v := range got {
			if importance != nil {
				break
			}
			s := FP8E4M3Table[scales[i/16]] * global
			if d := math.Abs(float64(v - w[i])); d > float64(s)+1e-6 {
				t.Errorf("element %d: loaded %v, wrote %v (block step %v)", i, v, w[i], s)
				break
			}
		}
	}
	for _, tc := range []struct {
		name    string
		w       []float32
		out, in int
		imp     []float32
		sub     string
	}{
		{"shape mismatch", w[:10], out, in, nil, "10 values for [6,64]"},
		{"width 40", make([]float32, 80), 2, 40, nil, "not a positive multiple of 16"},
		{"importance width", w, out, in, imp[:32], "32 importance values for 64 columns"},
	} {
		_, _, _, err := NVFP4QuantizeMatrix(tc.w, tc.out, tc.in, tc.imp)
		wantErr(t, tc.name, err, tc.sub)
	}
}
