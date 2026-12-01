package wbuild

import (
	"math"

	"github.com/townsendmerino/aikit/linalg"
)

// Importance-weighted int4 group scales (#32).
//
// The default int4 rule (linalg.QuantizeGroupInt4Row) sets each group's scale to max|w|/7 and rounds into [-7, 7]. With
// an importance vector (an imatrix's mean squared activation per input column), QuantizeInt4RowWeighted instead keeps,
// per group, the candidate with the lowest importance-weighted squared reconstruction error:
//
//	sum_k importance[k] * (w[k] - decode(code[k]))^2
//
// The candidates are the default's own choice (its codes exactly) and ±max|w|/d for d on int4WeightedGrid, rounded into
// the full [-8, 7]. Every candidate is scored as decode will read it: with its scale rounded to binary16, the form int4
// scales are stored in. The default is among the candidates and wins ties, so on that error the result is never worse
// than the default's.
//
// The format is unchanged (nibble = code+8, low nibble at even k, binary16 scales), so no kernel changes. Unweighted,
// a grid search over the same range regressed several families on Q4_K sources (docs/measurements/gptoss-forced-call-
// 2026-10-30, the Track B result): a better weight-space error does not by itself mean a better forward, so this is
// judged by KL divergence against a BF16 reference (#31), never by its own error.

// int4WeightedGrid are the divisors d of max|w| tried for a scale: Track B's mse grid, 6.5 to 8.5 in quarter steps.
var int4WeightedGrid = func() []float32 {
	var g []float32
	for d := float32(6.5); d <= 8.5001; d += 0.25 {
		g = append(g, d)
	}
	return g
}()

// QuantizeInt4RowWeighted quantizes row (cols wide) into packed ((cols+1)/2 bytes) and scales (one f32 per group, to be
// stored as binary16), choosing each group's scale by importance (len cols). A nil importance is exactly
// linalg.QuantizeGroupInt4Row.
func QuantizeInt4RowWeighted(row, importance []float32, cols, group int, packed []byte, scales []float32) {
	if importance == nil {
		linalg.QuantizeGroupInt4Row(row, cols, group, packed, scales)
		return
	}
	_ = importance[cols-1]
	codes := make([]int8, group)
	trial := make([]int8, group)
	for g, ks := 0, 0; ks < cols; g, ks = g+1, ks+group {
		ke := min(ks+group, cols)
		scales[g] = int4WeightedGroup(row[ks:ke], importance[ks:ke], codes[:ke-ks], trial[:ke-ks])
		for k := ks; k < ke; k++ {
			nib := byte(codes[k-ks]+8) & 0x0F
			if k&1 == 0 {
				packed[k/2] = (packed[k/2] &^ 0x0F) | nib
			} else {
				packed[k/2] = (packed[k/2] &^ 0xF0) | nib<<4
			}
		}
	}
}

// int4WeightedGroup picks one group's scale and codes (into codes); trial is scratch of the same length.
func int4WeightedGroup(w, imp []float32, codes, trial []int8) float32 {
	var maxAbs float32
	for _, v := range w {
		maxAbs = max(maxAbs, float32(math.Abs(float64(v))))
	}
	if maxAbs == 0 {
		clear(codes)
		return 1 // the default's scale for an all-zero group
	}
	// The default: scale max/7, codes from the f32 scale into [-7, 7], as linalg's scalar body rounds them.
	s := maxAbs / 7
	inv := 1 / s
	for k, v := range w {
		codes[k] = int8(max(-7, min(7, roundHalfAway(v*inv))))
	}
	best := weightedErr(w, imp, codes, s)
	for _, sign := range []float32{1, -1} {
		for _, d := range int4WeightedGrid {
			c := f16Round(sign * maxAbs / d)
			if c == 0 {
				continue
			}
			ci := 1 / c
			for k, v := range w {
				trial[k] = int8(max(-8, min(7, roundHalfAway(v*ci))))
			}
			if e := weightedErr(w, imp, trial, c); e < best {
				best, s = e, c
				copy(codes, trial)
			}
		}
	}
	return s
}

// weightedErr is sum imp[k]*(w[k] - code[k]*s)^2 with s as decode reads it (binary16).
func weightedErr(w, imp []float32, codes []int8, s float32) float64 {
	sd := float64(f16Round(s))
	var e float64
	for k, v := range w {
		d := float64(v) - float64(codes[k])*sd
		e += float64(imp[k]) * d * d
	}
	return e
}

func f16Round(f float32) float32 { return linalg.F16ToF32(linalg.F32ToF16(f)) }

func roundHalfAway(x float32) int { return int(math.Round(float64(x))) }
