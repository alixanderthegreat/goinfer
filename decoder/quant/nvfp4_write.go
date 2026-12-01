package quant

// The NVFP4 writer: the inverse of the reader in nvfp4.go. Values are rounded to the
// nearest code with ties to even; with per-column importance (an imatrix's mean x^2),
// each block's E4M3 scale is searched for the lowest importance-weighted error.

import (
	"fmt"
	"math"
	"sort"
)

// e4m3Pos holds every finite non-negative e4m3fn value, ascending, indexed by code.
var e4m3Pos = func() []float64 {
	v := make([]float64, 0x7F)
	for b := range 0x7F {
		v[b] = float64(FP8E4M3Table[b])
	}
	return v
}()

// e2m1Pos holds the eight E2M1 magnitudes, indexed by code.
var e2m1Pos = []float64{0, 0.5, 1, 1.5, 2, 3, 4, 6}

// nearestEven returns the index in sorted vals nearest |x|, ties to the even index.
func nearestEven(vals []float64, x float64) int {
	if x >= vals[len(vals)-1] {
		return len(vals) - 1
	}
	i := sort.SearchFloat64s(vals, x) // vals[i-1] < x <= vals[i]
	if i == 0 {
		return 0
	}
	lo, hi := vals[i-1], vals[i]
	switch {
	case x-lo < hi-x:
		return i - 1
	case x-lo > hi-x:
		return i
	case (i-1)%2 == 0:
		return i - 1
	default:
		return i
	}
}

// F32ToFP8E4M3 encodes x as OCP e4m3fn, rounding to nearest with ties to even and
// saturating at ±448. It never returns a NaN code.
func F32ToFP8E4M3(x float32) byte {
	f := float64(x)
	var s byte
	if math.Signbit(f) {
		s, f = 0x80, -f
	}
	return byte(nearestEven(e4m3Pos, f)) | s
}

// NVFP4F32ToE2M1 encodes x as a 4-bit E2M1 nibble (high nibble clear), rounding to
// nearest with ties to even and saturating at ±6.
func NVFP4F32ToE2M1(x float32) byte {
	f := float64(x)
	var s byte
	if math.Signbit(f) {
		s, f = 0x8, -f
	}
	return byte(nearestEven(e2m1Pos, f)) | s
}

// NVFP4TensorGlobalScale is the per-tensor scale that maps the tensor's amax onto the
// largest block scale times the largest value (448 * 6); 1 for an all-zero tensor.
func NVFP4TensorGlobalScale(amax float32) float32 {
	if amax == 0 {
		return 1
	}
	return amax / (6 * 448)
}

// encodeBlock packs one 16-value block at scale byte sb, element 2j in byte j's low nibble.
func encodeBlock(blk []float32, sb byte, global float32, dst []byte) {
	s := FP8E4M3Table[sb] * global
	for j := range 8 {
		var lo, hi byte
		if s != 0 {
			lo, hi = NVFP4F32ToE2M1(blk[2*j]/s), NVFP4F32ToE2M1(blk[2*j+1]/s)
		}
		dst[j] = lo&0x0F | hi<<4
	}
}

// blockErr is the importance-weighted squared error of one block at scale byte sb.
func blockErr(blk, imp []float32, sb byte, global float32) float64 {
	s := FP8E4M3Table[sb] * global
	var e float64
	for i, v := range blk {
		var q float32
		if s != 0 {
			q = NVFP4E2M1Table[NVFP4F32ToE2M1(v/s)] * s
		}
		d := float64(v - q)
		e += float64(imp[i]) * d * d
	}
	return e
}

// Scale bytes tried around the standard one when importance is given: lower scales
// trade clipping of quiet columns for finer steps on loud ones.
const nvfp4SearchBelow, nvfp4SearchAbove = 16, 4

// NVFP4QuantizeRow encodes one row into packed (len(src)/2 bytes) and scales (one e4m3
// byte per 16 values) at globalScale. With nil importance it is the standard recipe:
// block scale = e4m3(amax/(6*global)). With importance (one non-negative value per
// column), each block keeps the scale with the lowest weighted error, never worse than
// the standard one; a block whose importance sums to zero keeps the standard scale.
func NVFP4QuantizeRow(src, importance []float32, globalScale float32, packed, scales []byte) error {
	in := len(src)
	if in == 0 || in%NVFP4BlockElems != 0 {
		return fmt.Errorf("nvfp4 writer: row width %d is not a positive multiple of %d", in, NVFP4BlockElems)
	}
	n := in / NVFP4BlockElems
	if len(packed) != n*NVFP4PackedBytes {
		return fmt.Errorf("nvfp4 writer: %d packed bytes for %d blocks (want %d)", len(packed), n, n*NVFP4PackedBytes)
	}
	if len(scales) != n {
		return fmt.Errorf("nvfp4 writer: %d scales for %d blocks", len(scales), n)
	}
	if importance != nil && len(importance) != in {
		return fmt.Errorf("nvfp4 writer: %d importance values for %d columns", len(importance), in)
	}
	if !(globalScale > 0) || math.IsInf(float64(globalScale), 0) {
		return fmt.Errorf("nvfp4 writer: global scale %v, want a positive finite number", globalScale)
	}
	for i, v := range src {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return fmt.Errorf("nvfp4 writer: value %v at column %d", v, i)
		}
	}
	for i, v := range importance {
		if !(v >= 0) || math.IsInf(float64(v), 0) {
			return fmt.Errorf("nvfp4 writer: importance at column %d is %v", i, v)
		}
	}
	for g := range n {
		blk := src[g*16 : (g+1)*16]
		var amax float32
		for _, v := range blk {
			amax = max(amax, float32(math.Abs(float64(v))))
		}
		best := F32ToFP8E4M3(amax / (6 * globalScale))
		if importance != nil && best != 0 {
			imp := importance[g*16 : (g+1)*16]
			var tot float64
			for _, w := range imp {
				tot += float64(w)
			}
			if tot > 0 {
				bestErr := blockErr(blk, imp, best, globalScale)
				lo, hi := max(1, int(best)-nvfp4SearchBelow), min(0x7E, int(best)+nvfp4SearchAbove)
				for c := lo; c <= hi; c++ {
					if e := blockErr(blk, imp, byte(c), globalScale); e < bestErr {
						best, bestErr = byte(c), e
					}
				}
			}
		}
		scales[g] = best
		encodeBlock(blk, best, globalScale, packed[g*8:(g+1)*8])
	}
	return nil
}

// NVFP4QuantizeMatrix encodes a row-major [out, in] weight with one global scale from its
// amax, in the layout NVFP4RowReader2D reads: packed [out, in/2], scales [out, in/16].
func NVFP4QuantizeMatrix(w []float32, out, in int, importance []float32) ([]byte, []byte, float32, error) {
	if len(w) != out*in {
		return nil, nil, 0, fmt.Errorf("nvfp4 writer: %d values for [%d,%d]", len(w), out, in)
	}
	if in <= 0 || out <= 0 || in%NVFP4BlockElems != 0 {
		return nil, nil, 0, fmt.Errorf("nvfp4 writer: row width %d is not a positive multiple of %d", in, NVFP4BlockElems)
	}
	if importance != nil && len(importance) != in {
		return nil, nil, 0, fmt.Errorf("nvfp4 writer: %d importance values for %d columns", len(importance), in)
	}
	var amax float32
	for _, v := range w {
		amax = max(amax, float32(math.Abs(float64(v))))
	}
	global := NVFP4TensorGlobalScale(amax)
	packed, scales := make([]byte, out*in/2), make([]byte, out*in/16)
	for r := range out {
		if err := NVFP4QuantizeRow(w[r*in:(r+1)*in], importance, global, packed[r*in/2:(r+1)*in/2], scales[r*in/16:(r+1)*in/16]); err != nil {
			return nil, nil, 0, fmt.Errorf("row %d: %w", r, err)
		}
	}
	return packed, scales, global, nil
}
