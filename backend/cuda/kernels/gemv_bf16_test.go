//go:build cuda

package kernels

import (
	"context"
	"math"
	"testing"

	gc "github.com/eitamring/gocudrv/cuda"
	"github.com/townsendmerino/aikit/v2/linalg"
)

// gemv_bf16f32 and gemv_f32f32 against a float64 reference over the same weights (each bf16 widened exactly), on random
// matrices whose shapes take both of the kernels' row walks: K a multiple of 8 (the 16-byte vector walk), and odd N and K
// (the element walk), down to one row and one column. Each planted defect must turn the comparison red.

const bf16GemvMaxRelErr = 1e-5

// bf16GemvShapes are [N, K] pairs: the vector walk at a model's widths, the element walk at odd and tiny sizes.
var bf16GemvShapes = [][2]int{{1, 1}, {7, 3}, {33, 7}, {31, 9}, {65, 64}, {257, 129}, {1001, 4096}, {999, 4097}, {4096, 1000}}

// bf16GemvRand is a random f32 vector in [-1, 1), every 97th entry scaled by 40 like a real residual's outliers.
func bf16GemvRand(n int, seed uint32) []float32 {
	v := make([]float32, n)
	s := seed
	for i := range v {
		s = s*1664525 + 1013904223
		v[i] = float32(int32(s>>8)%2000-1000) / 1000
		if i%97 == 0 {
			v[i] *= 40
		}
	}
	return v
}

// bf16GemvRef is dst[n] = base[n] + bias[n] + sum_k w(n,k)*a[k] in float64; swap plants a weight read with each pair of
// neighbouring columns exchanged.
func bf16GemvRef(w func(n, k int) float64, a, bias, base []float32, N, K int, swap bool) []float64 {
	out := make([]float64, N)
	for n := range N {
		var acc float64
		for k := range K {
			kk := k
			if swap && k^1 < K {
				kk = k ^ 1
			}
			acc += w(n, kk) * float64(a[k])
		}
		if bias != nil {
			acc += float64(bias[n])
		}
		if base != nil {
			acc += float64(base[n])
		}
		out[n] = acc
	}
	return out
}

func TestGemvBF16F32_matchesGoReference(t *testing.T) {
	if err := gc.Init(); err != nil {
		t.Skipf("cuInit: %v", err)
	}
	dev, err := gc.GetDevice(0)
	if err != nil {
		t.Skipf("no device: %v", err)
	}
	cx, err := dev.Primary()
	if err != nil {
		t.Skipf("primary ctx: %v", err)
	}
	defer cx.Close()
	bg := context.Background()
	mod, err := cx.LoadModule(gemvBF16PTX)
	if err != nil {
		t.Fatalf("LoadModule: %v", err)
	}
	fBF, err := mod.Function("gemv_bf16f32")
	if err != nil {
		t.Fatal(err)
	}
	fF32, err := mod.Function("gemv_f32f32")
	if err != nil {
		t.Fatal(err)
	}
	stream := mustStream(t, cx)
	upF := func(v []float32) *gc.Buffer[float32] {
		b := mustAlloc[float32](t, cx, len(v))
		if e := copyHtoD(bg, b, v); e != nil {
			t.Fatal(e)
		}
		return b
	}
	read := func(b *gc.Buffer[float32], n int) []float32 {
		if e := stream.Synchronize(bg); e != nil {
			t.Fatal(e)
		}
		out := make([]float32, n)
		if e := gc.CopyDtoH(bg, out, b); e != nil {
			t.Fatal(e)
		}
		return out
	}
	for _, sh := range bf16GemvShapes {
		N, K := sh[0], sh[1]
		wf := bf16GemvRand(N*K, uint32(N*7+K))
		bits := make([]uint16, N*K)
		for i, v := range wf {
			bits[i] = linalg.F32ToBF16(v)
		}
		bfAt := func(n, k int) float64 { return float64(math.Float32frombits(uint32(bits[n*K+k]) << 16)) }
		f32At := func(n, k int) float64 { return float64(wf[n*K+k]) }
		a, bias, base := bf16GemvRand(K, 5), bf16GemvRand(N, 11), bf16GemvRand(N, 13)
		dBits := mustAlloc[uint16](t, cx, len(bits))
		if e := copyHtoD(bg, dBits, bits); e != nil {
			t.Fatal(e)
		}
		dWf, dA, dBias, dOut := upF(wf), upF(a), upF(bias), mustAlloc[float32](t, cx, N)
		cfg := gc.LaunchConfig{GridX: uint32((N + 7) / 8), GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1}
		for _, k := range []struct {
			name string
			fn   *gc.Function
			w    gc.KernelArg
			at   func(n, k int) float64
		}{{"gemv_bf16f32", fBF, gc.Arg(dBits), bfAt}, {"gemv_f32f32", fF32, gc.Arg(dWf), f32At}} {
			// Plain: dst cleared first, so an output the kernel did not write reads 0, no bias.
			if e := copyHtoD(bg, dOut, make([]float32, N)); e != nil {
				t.Fatal(e)
			}
			if e := k.fn.LaunchOn(bg, stream, cfg, k.w, gc.Arg(dA), gc.ArgDevicePtr(0), gc.ArgValue(int32(N)), gc.ArgValue(int32(K)),
				gc.Arg(dOut), gc.ArgValue(int32(0))); e != nil {
				t.Fatal(e)
			}
			got := read(dOut, N)
			ref := bf16GemvRef(k.at, a, nil, nil, N, K, false)
			e := w4f32RelErr(got, ref)
			t.Logf("%s %dx%d: max relative error %.3g (bar %g)", k.name, N, K, e, bf16GemvMaxRelErr)
			if e > bf16GemvMaxRelErr {
				t.Errorf("%s %dx%d: max relative error %.3g over the bar %g", k.name, N, K, e, bf16GemvMaxRelErr)
			}
			if K > 1 {
				if es := w4f32RelErr(got, bf16GemvRef(k.at, a, nil, nil, N, K, true)); es <= bf16GemvMaxRelErr {
					t.Errorf("%s %dx%d: planted column swap stays under the bar (%.3g): the comparison cannot see the walk", k.name, N, K, es)
				}
			}
			// Bias and accumulate: dst starts at base and ends at base + bias + W·a.
			if e := copyHtoD(bg, dOut, base); e != nil {
				t.Fatal(e)
			}
			if e := k.fn.LaunchOn(bg, stream, cfg, k.w, gc.Arg(dA), gc.Arg(dBias), gc.ArgValue(int32(N)), gc.ArgValue(int32(K)),
				gc.Arg(dOut), gc.ArgValue(int32(1))); e != nil {
				t.Fatal(e)
			}
			e = w4f32RelErr(read(dOut, N), bf16GemvRef(k.at, a, bias, base, N, K, false))
			t.Logf("%s %dx%d bias+accum: max relative error %.3g", k.name, N, K, e)
			if e > bf16GemvMaxRelErr {
				t.Errorf("%s %dx%d bias+accum: max relative error %.3g over the bar %g", k.name, N, K, e, bf16GemvMaxRelErr)
			}
		}
		for _, b := range []interface{ Close() error }{dBits, dWf, dA, dBias, dOut} {
			b.Close()
		}
	}
}
