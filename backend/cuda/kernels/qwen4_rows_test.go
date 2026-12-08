//go:build cuda

package kernels

import (
	"fmt"
	"math"
	"math/rand/v2"
	"runtime"
	"testing"

	gc "github.com/eitamring/gocudrv/cuda"
	gpu "github.com/townsendmerino/goinfer/backend/cuda/internal/gpudev"
)

// TestQwen4Rows_sigmoidFastExact runs q4_sigmoid_census over every float bit pattern: q4r_sigmoid_fast (qwen4_rows.cu), which the
// batched prefill's row kernels take, must equal q4r_sigmoid, the double-precision sigmoid decode's qwen4.cu computes, bit for bit.
// It also holds the double-float path to deciding all but 1% of the floats in [-1, 1] itself, so the equality is not the fallback's.
func TestQwen4Rows_sigmoidFastExact(t *testing.T) {
	if err := gc.Init(); err != nil {
		t.Skipf("cuInit: %v", err)
	}
	if _, err := gc.GetDevice(0); err != nil {
		t.Skipf("no device: %v", err)
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	dev, err := CreateSystemDefaultDevice()
	if err != nil {
		t.Skipf("device: %v", err)
	}
	defer dev.ReleaseAll()
	mod, err := dev.CompileLibrary(qwen4RowsPTX)
	if err != nil {
		t.Fatalf("compile: %v", err)
	}
	p, err := dev.NewComputePipeline(mod, "q4_sigmoid_census")
	if err != nil {
		t.Fatal(err)
	}
	stream := dev.NewCommandQueue()
	bad := gpu.NewBufferLenOf[uint32](dev, 3)
	var total, last, fallback uint32
	// Four launches of 2^30 patterns cover all 2^32.
	for q := range uint32(4) {
		if e := gpu.Upload(bad, []uint32{0, 0, 0}); e != nil {
			t.Fatal(e)
		}
		cfg := LaunchConfig{GridX: 4096, GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1}
		if e := stream.Launch(p, cfg, gpu.ArgValue(q<<30), gpu.ArgValue(uint32(1<<30)), Arg(bad)); e != nil {
			t.Fatal(e)
		}
		if e := stream.Sync(); e != nil {
			t.Fatal(e)
		}
		got := make([]uint32, 3)
		if e := gpu.Download(bad, got); e != nil {
			t.Fatal(e)
		}
		total += got[0]
		fallback += got[2]
		if got[0] > 0 {
			last = got[1]
		}
	}
	if total != 0 {
		t.Fatalf("q4r_sigmoid_fast differs from q4r_sigmoid on %d floats (the largest bit pattern 0x%08x)", total, last)
	}
	// The floats in [-1, 1]: both signs of every pattern up to 1.0f's.
	inUnit := 2 * (math.Float32bits(1) + 1)
	if fallback*100 > inUnit {
		t.Fatalf("the double-float path leaves %d of the %d floats in [-1, 1] to the double", fallback, inUnit)
	}
	t.Logf("q4r_sigmoid_fast equals q4r_sigmoid on all 2^32 float bit patterns; %d of the %d in [-1, 1] took the double", fallback, inUnit)
}

// TestQwen4Rows_sgemmChainExact holds q4_sgemm_f32 and q4_sgemm_f32_wide to their contract, bit for bit: each output is one chain of
// float32 fused multiply-adds over k in order from zero. Shapes cross both block sides and take a K that is not a multiple of 4, so the
// zero-filled edges and the scalar loads are checked with the vector ones.
func TestQwen4Rows_sgemmChainExact(t *testing.T) {
	if err := gc.Init(); err != nil {
		t.Skipf("cuInit: %v", err)
	}
	if _, err := gc.GetDevice(0); err != nil {
		t.Skipf("no device: %v", err)
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	dev, err := CreateSystemDefaultDevice()
	if err != nil {
		t.Skipf("device: %v", err)
	}
	defer dev.ReleaseAll()
	mod, err := dev.CompileLibrary(qwen4RowsPTX)
	if err != nil {
		t.Fatalf("compile: %v", err)
	}
	stream := dev.NewCommandQueue()
	rng := rand.New(rand.NewPCG(7, 11))
	for _, k := range []struct {
		name string
		side int
	}{{"q4_sgemm_f32", 64}, {"q4_sgemm_f32_wide", 128}} {
		p, err := dev.NewComputePipeline(mod, k.name)
		if err != nil {
			t.Fatal(err)
		}
		for _, sh := range [][3]int{{1, 64, 8}, {70, 130, 37}, {129, 200, 256}, {300, 257, 1030}} {
			M, N, K := sh[0], sh[1], sh[2]
			t.Run(fmt.Sprintf("%s/M%d_N%d_K%d", k.name, M, N, K), func(t *testing.T) {
				a, w := make([]float32, M*K), make([]float32, N*K)
				for i := range a {
					a[i] = float32(rng.NormFloat64())
				}
				for i := range w {
					w[i] = float32(rng.NormFloat64()) * 0.05
				}
				ab, wb, db := gpu.NewBufferLenOf[float32](dev, len(a)), gpu.NewBufferLenOf[float32](dev, len(w)), gpu.NewBufferLenOf[float32](dev, M*N)
				if e := gpu.Upload(ab, a); e != nil {
					t.Fatal(e)
				}
				if e := gpu.Upload(wb, w); e != nil {
					t.Fatal(e)
				}
				cfg := LaunchConfig{GridX: uint32((N + k.side - 1) / k.side), GridY: uint32((M + k.side - 1) / k.side), GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1}
				if e := stream.Launch(p, cfg, Arg(wb), Arg(ab), gpu.ArgValue(int32(N)), gpu.ArgValue(int32(K)), gpu.ArgValue(int32(M)), Arg(db)); e != nil {
					t.Fatal(e)
				}
				if e := stream.Sync(); e != nil {
					t.Fatal(e)
				}
				got := make([]float32, M*N)
				if e := gpu.Download(db, got); e != nil {
					t.Fatal(e)
				}
				for m := range M {
					for n := range N {
						var acc float32
						for kk := range K {
							acc = fma32(a[m*K+kk], w[n*K+kk], acc)
						}
						if g := got[m*N+n]; math.Float32bits(g) != math.Float32bits(acc) {
							t.Fatalf("dst[%d][%d] = %v, the in-order chain gives %v", m, n, g, acc)
						}
					}
				}
			})
		}
	}
}

// fma32 is float32's fused multiply-add, rounded once: the product is exact in float64, and the float64 sum's rounding error decides
// the one case its rounding to float32 cannot, a float64 sum exactly halfway between two float32 values.
func fma32(a, b, c float32) float32 {
	p, cc := float64(a)*float64(b), float64(c)
	s := p + cc
	bb := s - p
	e := (p - (s - bb)) + (cc - bb)
	f := float32(s)
	if e == 0 || math.IsInf(s, 0) || math.IsNaN(s) {
		return f
	}
	lo, hi := f, f
	if float64(f) > s {
		lo = math.Nextafter32(f, float32(math.Inf(-1)))
	} else {
		hi = math.Nextafter32(f, float32(math.Inf(1)))
	}
	if mid := (float64(lo) + float64(hi)) / 2; mid == s {
		if e > 0 {
			return hi
		}
		return lo
	}
	return f
}
