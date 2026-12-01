package quant

import (
	"fmt"
	"math"
)

// ggml's Q6_K: super-blocks of 256 values as sixteen 16-value sub-blocks, each 210 bytes: ql[128] (low 4 bits),
// qh[64] (high 2 bits), scales[16] (int8, one per sub-block), d (f16 super-scale). A value is d * scale * (q - 32).
const (
	Q6KBlockElems = 256
	Q6KBlockBytes = 210
)

// q6kGroupMaxEps is ggml's GROUP_MAX_EPS: a sub-block or super-block quieter than this is all zero.
const q6kGroupMaxEps = 1e-15

// nearestInt rounds half to even, as ggml's nearest_int does.
func nearestInt(f float32) int { return int(math.RoundToEven(float64(f))) }

// makeQXQuants is ggml's make_qx_quants for rmse_type 1: the scale of n values quantized to [-nmax, nmax) that
// minimizes the weighted squared error (weights qw, or x² without them), searched over 19 candidate scales. L gets
// the quants offset by nmax.
func makeQXQuants(n, nmax int, x []float32, L []int8, qw []float32) float32 {
	var vmax, amax float32
	for i := range n {
		if ax := float32(math.Abs(float64(x[i]))); ax > amax {
			amax, vmax = ax, x[i]
		}
	}
	if amax < q6kGroupMaxEps {
		for i := range n {
			L[i] = 0
		}
		return 0
	}
	fn := float32(nmax)
	weight := func(i int) float32 {
		if qw != nil {
			return qw[i]
		}
		return x[i] * x[i]
	}
	clampL := func(l int) int { return min(nmax-1, max(-nmax, l)) }
	iscale := -fn / vmax
	var sumlx, suml2 float32
	for i := range n {
		l := clampL(nearestInt(iscale * x[i]))
		L[i] = int8(l + nmax)
		w := weight(i)
		sumlx += w * x[i] * float32(l)
		suml2 += w * float32(l*l)
	}
	var scale float32
	if suml2 != 0 {
		scale = sumlx / suml2
	}
	best := scale * sumlx
	for is := -9; is <= 9; is++ {
		if is == 0 {
			continue
		}
		iscale = -(fn + 0.1*float32(is)) / vmax
		sumlx, suml2 = 0, 0
		for i := range n {
			l := clampL(nearestInt(iscale * x[i]))
			w := weight(i)
			sumlx += w * x[i] * float32(l)
			suml2 += w * float32(l*l)
		}
		if suml2 > 0 && sumlx*sumlx > best*suml2 {
			for i := range n {
				L[i] = int8(nmax + clampL(nearestInt(iscale*x[i])))
			}
			scale = sumlx / suml2
			best = scale * sumlx
		}
	}
	return scale
}

// Q6KQuantizeRow quantizes one row (a multiple of 256 wide) to ggml Q6_K blocks in dst (len(src)/256*210 bytes),
// following ggml's quantize_row_q6_K_impl: each sub-block's scale by makeQXQuants, weighted by importance when given
// (one non-negative value per column, as llama-quantize uses an imatrix) and by x² otherwise.
func Q6KQuantizeRow(src, importance []float32, dst []byte) error {
	in := len(src)
	if in == 0 || in%Q6KBlockElems != 0 {
		return fmt.Errorf("q6_k writer: row width %d is not a positive multiple of %d", in, Q6KBlockElems)
	}
	if len(dst) != in/Q6KBlockElems*Q6KBlockBytes {
		return fmt.Errorf("q6_k writer: dst of %d bytes, want %d", len(dst), in/Q6KBlockElems*Q6KBlockBytes)
	}
	if importance != nil && len(importance) != in {
		return fmt.Errorf("q6_k writer: %d importance values for %d columns", len(importance), in)
	}
	for i, v := range src {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return fmt.Errorf("q6_k writer: value %v at column %d", v, i)
		}
	}
	for i, v := range importance {
		if !(v >= 0) || math.IsInf(float64(v), 0) {
			return fmt.Errorf("q6_k writer: importance at column %d is %v", i, v)
		}
	}
	var L [Q6KBlockElems]int8
	var scales [Q6KBlockElems / 16]float32
	for b := range in / Q6KBlockElems {
		x := src[b*Q6KBlockElems : (b+1)*Q6KBlockElems]
		y := dst[b*Q6KBlockBytes : (b+1)*Q6KBlockBytes]
		clear(y)
		var maxScale, maxAbsScale float32
		for ib := range 16 {
			var qw []float32
			if importance != nil {
				qw = importance[b*Q6KBlockElems+16*ib : b*Q6KBlockElems+16*ib+16]
			}
			s := makeQXQuants(16, 32, x[16*ib:16*ib+16], L[16*ib:16*ib+16], qw)
			scales[ib] = s
			if as := float32(math.Abs(float64(s))); as > maxAbsScale {
				maxAbsScale, maxScale = as, s
			}
		}
		if maxAbsScale < q6kGroupMaxEps {
			continue // all zero, d = 0
		}
		iscale := -128 / maxScale
		dBits := f32ToF16(1 / iscale)
		y[208], y[209] = byte(dBits), byte(dBits>>8)
		d := f16ToF32(dBits)
		sc := y[192:208]
		for ib := range 16 {
			sc[ib] = byte(int8(min(127, nearestInt(iscale*scales[ib]))))
		}
		for j := range 16 {
			dj := d * float32(int8(sc[j]))
			if dj == 0 {
				continue
			}
			for ii := range 16 {
				l := min(31, max(-32, nearestInt(x[16*j+ii]/dj)))
				L[16*j+ii] = int8(l + 32)
			}
		}
		ql, qh := y[0:128], y[128:192]
		for half := range 2 {
			j := half * 128
			qlh, qhh := ql[half*64:half*64+64], qh[half*32:half*32+32]
			for l := range 32 {
				q1, q2 := byte(L[j+l])&0xF, byte(L[j+l+32])&0xF
				q3, q4 := byte(L[j+l+64])&0xF, byte(L[j+l+96])&0xF
				qlh[l] = q1 | q3<<4
				qlh[l+32] = q2 | q4<<4
				qhh[l] = byte(L[j+l])>>4 | (byte(L[j+l+32])>>4)<<2 | (byte(L[j+l+64])>>4)<<4 | (byte(L[j+l+96])>>4)<<6
			}
		}
	}
	return nil
}

// f32ToF16 is IEEE binary16 with round-to-nearest-even, as ggml's GGML_FP32_TO_FP16 does on x86 (F16C). Local because
// this package imports no other goinfer package.
func f32ToF16(f float32) uint16 {
	b := math.Float32bits(f)
	sign := uint16(b>>16) & 0x8000
	exp := int32(b>>23) & 0xFF
	mant := b & 0x7FFFFF
	if exp == 0xFF {
		if mant != 0 {
			return sign | 0x7E00
		}
		return sign | 0x7C00
	}
	e := exp - 127 + 15
	if e >= 0x1F {
		return sign | 0x7C00
	}
	if e <= 0 {
		if e < -10 {
			return sign
		}
		mant |= 0x800000
		shift := uint32(14 - e)
		h := mant >> shift
		rem, halfway := mant&(1<<shift-1), uint32(1)<<(shift-1)
		if rem > halfway || (rem == halfway && h&1 == 1) {
			h++
		}
		return sign | uint16(h)
	}
	h := uint32(e)<<10 | mant>>13
	if rem := mant & 0x1FFF; rem > 0x1000 || (rem == 0x1000 && h&1 == 1) {
		h++
	}
	return sign | uint16(h)
}

// f16ToF32 widens IEEE binary16 exactly.
func f16ToF32(h uint16) float32 {
	sign := uint32(h>>15) << 31
	exp := uint32(h>>10) & 0x1F
	mant := uint32(h) & 0x3FF
	switch {
	case exp == 0 && mant == 0:
		return math.Float32frombits(sign)
	case exp == 0:
		v := float32(math.Ldexp(float64(mant), -24))
		if sign != 0 {
			v = -v
		}
		return v
	case exp == 0x1F:
		return math.Float32frombits(sign | 0x7F800000 | mant<<13)
	default:
		return math.Float32frombits(sign | (exp+112)<<23 | mant<<13)
	}
}
