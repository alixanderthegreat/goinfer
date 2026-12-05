//go:build cuda && goinfer_testhooks

package cuda

import (
	"fmt"
	"math/rand"
	"os"
	"testing"
	"time"

	gpu "github.com/townsendmerino/goinfer/backend/cuda/internal/gpudev"
)

// TestQ4KTC80v2_matchesV1: gemm_q4k_tc80v2 (cp.async double-buffered half-block stages, packed nibbles split in registers) runs
// gemm_q4k_tc80's fold in its order, so every output equals gemm_q4k_tc80's to the bit, at each token tile, ragged N and M, with
// and without a bias, writing and accumulating. With GOINFER_G32_SHAPE_SPEED set it times both at a 27B's shapes.
func TestQ4KTC80v2_matchesV1(t *testing.T) {
	_, rf := prefillG32Rig(t)
	names := []string{"gemm_q4k_tc80_bm16", "gemm_q4k_tc80_bm32", "gemm_q4k_tc80_bm64", "gemm_q4k_tc80v2_bm16", "gemm_q4k_tc80v2_bm32", "gemm_q4k_tc80v2_bm64"}
	pl := make([]Pipeline, len(names))
	if err := rf.do(func() error {
		mod, e := rf.dev.CompileLibrary(gemmQ4KTC80PTX)
		if e != nil {
			return e
		}
		for i, n := range names {
			if pl[i], e = rf.dev.NewComputePipeline(mod, n); e != nil {
				return fmt.Errorf("%s: %w", n, e)
			}
		}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	launch := func(i int, wt cudaWQ, aq, as Buffer, bias KernelArg, dst Buffer, M int, accum int32) error {
		bm := 16 << (i % 3)
		cfg := LaunchConfig{GridX: uint32((wt.N + 63) / 64), GridY: uint32((M + bm - 1) / bm), GridZ: 1, BlockX: 128, BlockY: 1, BlockZ: 1}
		return rf.launch(pl[i], cfg, Arg(wt.W), Arg(aq), Arg(as), bias, gpu.ArgValue(int32(wt.N)), gpu.ArgValue(int32(wt.K/256)),
			gpu.ArgValue(int32(M)), Arg(dst), gpu.ArgValue(accum))
	}
	rng := rand.New(rand.NewSource(29))
	speed := os.Getenv("GOINFER_G32_SHAPE_SPEED") != ""
	sizes := []struct{ N, K int }{{200, 512}, {1001, 1280}, {37, 256}}
	if speed {
		sizes = append(sizes, struct{ N, K int }{17408, 5120}, struct{ N, K int }{5120, 17408}, struct{ N, K int }{6144, 5120})
	}
	for _, sz := range sizes {
		err := rf.do(func() error {
			const maxM = 256
			wt := g32TestWeight(rf, rng, "q4k", sz.N, sz.K)
			xb, aq, as := rf.tup32(g32Floats(rng, maxM*sz.K, 1)), rf.ti(maxM*sz.K/4), rf.tf(maxM*rf.actScaleLen(sz.K))
			if e := rf.launch(rf.bQuant, LaunchConfig{GridX: maxM, GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1, SharedMemBytes: 256 * 4},
				Arg(xb), gpu.ArgValue(int32(sz.K)), Arg(aq), Arg(as), gpu.ArgValue(int32(maxM))); e != nil {
				return e
			}
			bias, init := g32Floats(rng, sz.N, 0.5), g32Floats(rng, maxM*sz.N, 1)
			bb := rf.tup32(bias)
			cases := 0
			for _, M := range []int{1, 7, 16, 33, 64, 200, 256} {
				for _, withBias := range []bool{false, true} {
					for _, accum := range []int32{0, 1} {
						ba := ArgNull()
						if withBias {
							ba = Arg(bb)
						}
						for v := 0; v < 3; v++ {
							outs := [2][]float32{}
							for k, i := range []int{v, v + 3} {
								got := rf.tup32(init[:M*sz.N])
								if e := launch(i, wt, aq, as, ba, got, M, accum); e != nil {
									return e
								}
								if e := rf.stream.Sync(); e != nil {
									return e
								}
								outs[k] = make([]float32, M*sz.N)
								if e := gpu.Download(got, outs[k]); e != nil {
									return e
								}
							}
							if j := sameBits32(outs[0], outs[1]); j >= 0 {
								t.Errorf("%s N=%d K=%d M=%d bias=%v accum=%d: element (m=%d, n=%d) v1 %v, v2 %v",
									names[v+3], sz.N, sz.K, M, withBias, accum, j/sz.N, j%sz.N, outs[0][j], outs[1][j])
							}
							cases++
						}
					}
				}
			}
			t.Logf("N=%d K=%d: v2 equals v1 to the bit in %d cases", sz.N, sz.K, cases)
			if !speed || sz.N < 4096 {
				return nil
			}
			dst := rf.tf(maxM * sz.N)
			timeIt := func(f func() error, reps int) (time.Duration, error) {
				if e := f(); e != nil {
					return 0, e
				}
				if e := rf.stream.Sync(); e != nil {
					return 0, e
				}
				t0 := time.Now()
				for range reps {
					if e := f(); e != nil {
						return 0, e
					}
				}
				e := rf.stream.Sync()
				return time.Since(t0) / time.Duration(reps), e
			}
			for _, M := range []int{64, 128, 256} {
				best := make([]time.Duration, len(names))
				for range 5 {
					for i := range names {
						d, e := timeIt(func() error { return launch(i, wt, aq, as, ArgNull(), dst, M, 0) }, max(4, 1600/M))
						if e != nil {
							return e
						}
						if best[i] == 0 || d < best[i] {
							best[i] = d
						}
					}
				}
				ops := 2 * float64(sz.N) * float64(sz.K) * float64(M)
				line := fmt.Sprintf("N=%5d K=%5d M=%3d:", sz.N, sz.K, M)
				for i, n := range names {
					line += fmt.Sprintf(" %s %6.1f µs (%3.0f TOPS)", n[len("gemm_q4k_"):], float64(best[i].Nanoseconds())/1e3, ops/best[i].Seconds()/1e12)
				}
				t.Log(line)
			}
			return nil
		})
		if err != nil {
			t.Fatal(err)
		}
	}
}
