//go:build cuda

package kernels

import (
	"context"
	"fmt"
	"math"
	"os"
	"strings"
	"testing"
	"time"

	gc "github.com/eitamring/gocudrv/cuda"
	"github.com/townsendmerino/aikit/v2/linalg"
	gpu "github.com/townsendmerino/goinfer/backend/cuda/internal/gpudev"
	"github.com/townsendmerino/goinfer/backend/cuda/internal/launchgeom"
	"github.com/townsendmerino/goinfer/backend/cuda/internal/wpack"
	"github.com/townsendmerino/goinfer/internal/testgate"
)

// tileCfg is gemv_w4a8_tile's launch, from the geometry production launches it with (launchgeom).
func tileCfg(N, M int) gc.LaunchConfig {
	gx, gy := launchgeom.GemvTileGrid(N, M)
	return gc.LaunchConfig{GridX: gx, GridY: gy, GridZ: 1, BlockX: launchgeom.GemvTileWarps * 32, BlockY: 1, BlockZ: 1}
}

// w4a8Case is one projection's int4 weights and M rows of int8 activations, on the device.
type w4a8Case struct {
	N, K, M      int
	dW, dA       *gc.Buffer[uint32]
	dGs          *gc.Buffer[uint16]
	dBias, dAs   *gc.Buffer[float32]
	apk          []uint32
	asc          []float32
	closeBuffers func()
}

func newW4A8Case(t testing.TB, cx *gc.Context, N, K, M int, seed uint32, withBias bool) *w4a8Case {
	t.Helper()
	bg := context.Background()
	const group = 32
	s := seed
	next := func() float32 {
		s = s*1664525 + 1013904223
		return float32(int32(s>>8)%2000-1000) / 1000
	}
	wf := make([]float32, N*K)
	for i := range wf {
		wf[i] = next()
	}
	wm := linalg.QuantizeInt4(wf, N, K, group)
	hw, _ := wpack.Pack(&wm)
	af := make([]float32, M*K)
	for i := range af {
		af[i] = next() * 1.25
	}
	q8, sc := linalg.QuantizeRowsInt8(af, M, K)
	bias := make([]float32, N)
	if withBias {
		for i := range bias {
			bias[i] = next()
		}
	}
	c := &w4a8Case{N: N, K: K, M: M, apk: wpack.PackI8(q8, M, K), asc: sc}
	c.dW = mustAlloc[uint32](t, cx, len(hw.Wpk))
	c.dGs = mustAlloc[uint16](t, cx, len(hw.Ws16))
	c.dBias = mustAlloc[float32](t, cx, N)
	c.dA = mustAlloc[uint32](t, cx, len(c.apk))
	c.dAs = mustAlloc[float32](t, cx, M)
	_ = copyHtoD(bg, c.dW, hw.Wpk)
	_ = copyHtoD(bg, c.dGs, hw.Ws16)
	_ = copyHtoD(bg, c.dBias, bias)
	_ = copyHtoD(bg, c.dA, c.apk)
	_ = copyHtoD(bg, c.dAs, c.asc)
	c.closeBuffers = func() { c.dW.Close(); c.dGs.Close(); c.dBias.Close(); c.dA.Close(); c.dAs.Close() }
	return c
}

// launchRows launches a batched w4a8 kernel (gemv_w4a8_rn, gemv_w4a8_tile or gemm_w4a8_mma: one argument list) into dst.
func (c *w4a8Case) launchRows(bg context.Context, fn *gc.Function, st *gc.Stream, cfg gc.LaunchConfig, dst *gc.Buffer[float32], accum int32) error {
	return fn.LaunchOn(bg, st, cfg, gc.Arg(c.dW), gc.Arg(c.dA), gc.Arg(c.dGs), gc.Arg(c.dAs), gc.Arg(c.dBias),
		gc.ArgValue(int32(c.N)), gc.ArgValue(int32(c.K/8)), gc.ArgValue(int32(c.K/32)), gc.ArgValue(int32(c.M)),
		gc.Arg(dst), gc.ArgValue(accum))
}

func loadFn(t testing.TB, cx *gc.Context, ptx []byte, name string) *gc.Function {
	t.Helper()
	mod, err := cx.LoadModule(ptx)
	if err != nil {
		t.Fatalf("%s module: %v", name, err)
	}
	fn, err := mod.Function(name)
	if err != nil {
		t.Fatalf("%s: %v", name, err)
	}
	return fn
}

// TestGemvTile_bitIdentical: gemv_w4a8_tile == gemv_w4a8_rn, the exact path it replaces, BIT FOR BIT over every output, and ==
// the M=1 decode GEMV gemv_w4a8_fwd row by row on the short cases. The shapes cover a row tile past N (N not a multiple of
// TWARPS*TRN, and N below one tile), a token tile past M (M not a multiple of TTM, and M below one tile), a K whose words end in
// a half slice (K=8960: 1120 words, 32 past the last 64), a bias, and the accumulate path.
func TestGemvTile_bitIdentical(t *testing.T) {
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
	fnRef := loadFn(t, cx, gpu.QuantGEMVPTX, "gemv_w4a8_fwd")
	fnRN := loadFn(t, cx, gemvRNPTX, "gemv_w4a8_rn")
	fnTile := loadFn(t, cx, gemvTilePTX, "gemv_w4a8_tile")
	st := mustStream(t, cx)

	for _, sh := range []struct {
		N, K int
		bias bool
	}{
		{20, 1536, false}, // N below one row tile
		{37, 8960, true},  // ragged N, K ending in a half slice, bias
		{1536, 512, false},
		{1000, 2048, true},
	} {
		for _, M := range []int{1, 13, 16, 17, 100, 300} {
			c := newW4A8Case(t, cx, sh.N, sh.K, M, uint32(sh.N*31+sh.K+M), sh.bias)
			N := sh.N
			for _, accum := range []int32{0, 1} {
				init := make([]float32, M*N)
				for i := range init {
					init[i] = float32(i%7) - 3
				}
				dRN := mustAlloc[float32](t, cx, M*N)
				dTile := mustAlloc[float32](t, cx, M*N)
				_ = copyHtoD(bg, dRN, init)
				_ = copyHtoD(bg, dTile, init)
				if e := c.launchRows(bg, fnRN, st, rnCfg(N), dRN, accum); e != nil {
					t.Fatalf("rn: %v", e)
				}
				if e := c.launchRows(bg, fnTile, st, tileCfg(N, M), dTile, accum); e != nil {
					t.Fatalf("tile N=%d K=%d M=%d: %v", N, sh.K, M, e)
				}
				_ = st.Synchronize(bg)
				want, got := make([]float32, M*N), make([]float32, M*N)
				_ = gc.CopyDtoH(bg, want, dRN)
				_ = gc.CopyDtoH(bg, got, dTile)
				dRN.Close()
				dTile.Close()
				mism := 0
				for i := range want {
					if want[i] != got[i] {
						if mism < 3 {
							t.Errorf("N=%d K=%d M=%d accum=%d [m=%d,n=%d]: tile %v != rn %v", N, sh.K, M, accum, i/N, i%N, got[i], want[i])
						}
						mism++
					}
				}
				if mism != 0 {
					t.Fatalf("N=%d K=%d M=%d accum=%d: %d/%d outputs differ from gemv_w4a8_rn", N, sh.K, M, accum, mism, M*N)
				}
			}
			if M <= 17 {
				// row by row through the decode GEMV
				refCfg := gc.LaunchConfig{GridX: uint32((N + 7) / 8), GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1}
				dTile := mustAlloc[float32](t, cx, M*N)
				_ = c.launchRows(bg, fnTile, st, tileCfg(N, M), dTile, 0)
				got := make([]float32, M*N)
				_ = st.Synchronize(bg)
				_ = gc.CopyDtoH(bg, got, dTile)
				dTile.Close()
				kd4 := sh.K / 4
				dArow := mustAlloc[uint32](t, cx, kd4)
				dAsRow := mustAlloc[float32](t, cx, 1)
				dRef := mustAlloc[float32](t, cx, N)
				row := make([]float32, N)
				for m := range M {
					_ = copyHtoD(bg, dArow, c.apk[m*kd4:(m+1)*kd4])
					_ = copyHtoD(bg, dAsRow, c.asc[m:m+1])
					_ = fnRef.LaunchOn(bg, st, refCfg, gc.Arg(c.dW), gc.Arg(dArow), gc.Arg(c.dGs), gc.Arg(dAsRow), gc.Arg(c.dBias),
						gc.ArgValue(int32(N)), gc.ArgValue(int32(sh.K/8)), gc.ArgValue(int32(sh.K/32)), gc.Arg(dRef), gc.ArgValue(int32(0)))
					_ = st.Synchronize(bg)
					_ = gc.CopyDtoH(bg, row, dRef)
					for n := range N {
						if row[n] != got[m*N+n] {
							t.Fatalf("N=%d K=%d M=%d [m=%d,n=%d]: tile %v != decode GEMV %v", N, sh.K, M, m, n, got[m*N+n], row[n])
						}
					}
				}
				dArow.Close()
				dAsRow.Close()
				dRef.Close()
			}
			c.closeBuffers()
		}
		t.Logf("N=%4d K=%4d: gemv_w4a8_tile == gemv_w4a8_rn (and the decode GEMV) BIT-IDENTICAL, TRN=%d TTM=%d", sh.N, sh.K,
			launchgeom.GemvTileRows, launchgeom.GemvTileTokens)
	}
}

// TestGemvTile_speed times gemv_w4a8_rn, gemv_w4a8_tile and the tensor-core gemm_w4a8_mma (not exact: for scale) at a 27B
// hybrid model's projection shapes, one prefill pass of GOINFER_TILE_BENCH_M rows (default 256, a comma list for several),
// and reports each kernel's int8 TOPS (2 ops a MAC), the unit llama.cpp's test-backend-ops reports MUL_MAT in.
//
// GOINFER_MMA_PTX swaps in a scratch build of a candidate tensor-core GEMM with gemm_w4a8_mma's argument list, launched at
// GOINFER_MMA_BM x GOINFER_MMA_BN output tiles of GOINFER_MMA_THREADS threads and GOINFER_MMA_SHMEM bytes of dynamic shared
// memory (grid x over N, y over M, as gemm_w4a8_mma). Its output is checked against gemv_w4a8_rn at the
// TestGemmMMA_vsExact bar before it is timed, so a fast wrong kernel does not report a speed.
func TestGemvTile_speed(t *testing.T) {
	testgate.RequireMeasure(t)
	if err := gc.Init(); err != nil {
		t.Skipf("cuInit: %v", err)
	}
	dev, err := gc.GetDevice(0)
	if err != nil {
		t.Skipf("no device: %v", err)
	}
	cx, err := dev.Primary()
	if err != nil {
		t.Skipf("ctx: %v", err)
	}
	defer cx.Close()
	bg := context.Background()
	fnRN := loadFn(t, cx, gemvRNPTX, "gemv_w4a8_rn")
	tilePTX, trn, ttm, warps := gemvTilePTX, launchgeom.GemvTileRows, launchgeom.GemvTileTokens, launchgeom.GemvTileWarps
	if f := os.Getenv("GOINFER_TILE_PTX"); f != "" {
		// a scratch build of gemv_w4a8_tile.cu at other -DTRN/-DTTM, with the matching GOINFER_TILE_TRN/TTM, for a tile sweep
		b, err := os.ReadFile(f)
		if err != nil {
			t.Fatal(err)
		}
		tilePTX = b
		_, _ = fmt.Sscan(os.Getenv("GOINFER_TILE_TRN"), &trn)
		_, _ = fmt.Sscan(os.Getenv("GOINFER_TILE_TTM"), &ttm)
		_, _ = fmt.Sscan(os.Getenv("GOINFER_TILE_WARPS"), &warps)
	}
	sweepCfg := func(N, M int) gc.LaunchConfig {
		return gc.LaunchConfig{GridX: uint32((M + ttm - 1) / ttm), GridY: uint32((N + warps*trn - 1) / (warps * trn)),
			GridZ: 1, BlockX: uint32(warps * 32), BlockY: 1, BlockZ: 1}
	}
	fnTile := loadFn(t, cx, tilePTX, "gemv_w4a8_tile")
	mmaPTX, mmaName := gemmMMAPTX, "gemm_w4a8_mma"
	mmaBM, mmaBN, mmaThreads, mmaShmem := launchgeom.GemmMMABM, launchgeom.GemmMMABN, launchgeom.GemmMMAThreads, int(launchgeom.GemmMMAShmem())
	candidate := os.Getenv("GOINFER_MMA_PTX") != ""
	if candidate {
		b, err := os.ReadFile(os.Getenv("GOINFER_MMA_PTX"))
		if err != nil {
			t.Fatal(err)
		}
		mmaPTX = b
		if n := os.Getenv("GOINFER_MMA_NAME"); n != "" {
			mmaName = n
		}
		for k, p := range map[string]*int{"GOINFER_MMA_BM": &mmaBM, "GOINFER_MMA_BN": &mmaBN, "GOINFER_MMA_THREADS": &mmaThreads,
			"GOINFER_MMA_SHMEM": &mmaShmem} {
			if v := os.Getenv(k); v != "" {
				if _, err := fmt.Sscan(v, p); err != nil {
					t.Fatalf("%s=%q", k, v)
				}
			}
		}
	}
	fnMMA := loadFn(t, cx, mmaPTX, mmaName)
	if mmaShmem > 48*1024 {
		if err := fnMMA.SetMaxDynamicSharedMemory(mmaShmem); err != nil {
			t.Fatalf("opt in to %d bytes of shared memory: %v", mmaShmem, err)
		}
	}
	st := mustStream(t, cx)
	Ms := []int{256}
	if v := os.Getenv("GOINFER_TILE_BENCH_M"); v != "" {
		Ms = Ms[:0]
		for _, f := range strings.Split(v, ",") {
			var m int
			if _, err := fmt.Sscan(f, &m); err != nil {
				t.Fatalf("GOINFER_TILE_BENCH_M=%q", v)
			}
			Ms = append(Ms, m)
		}
	}
	for _, M := range Ms {
		var totRN, totTile, totMMA time.Duration
		var totOps float64
		for _, sh := range []struct {
			name string
			N, K int
		}{
			{"ffn gate/up", 17408, 5120},
			{"ffn down", 5120, 17408},
			{"deltanet qkv", 10240, 5120},
			{"deltanet z / attn q", 6144, 5120},
			{"out", 5120, 6144},
			{"attn q+gate", 12288, 5120},
			{"attn k / v", 1024, 5120},
		} {
			c := newW4A8Case(t, cx, sh.N, sh.K, M, 7, false)
			dOut := mustAlloc[float32](t, cx, M*sh.N)
			mmaCfg := gc.LaunchConfig{GridX: uint32((sh.N + mmaBN - 1) / mmaBN), GridY: uint32((M + mmaBM - 1) / mmaBM), GridZ: 1,
				BlockX: uint32(mmaThreads), BlockY: 1, BlockZ: 1, SharedMemBytes: uint32(mmaShmem)}
			if candidate {
				checkAgainstRN(t, bg, cx, c, fnRN, fnMMA, st, mmaCfg, sh.name)
			}
			time1 := func(fn *gc.Function, cfg gc.LaunchConfig) time.Duration {
				for range 3 {
					_ = c.launchRows(bg, fn, st, cfg, dOut, 0)
				}
				_ = st.Synchronize(bg)
				const reps = 20
				t0 := time.Now()
				for range reps {
					if e := c.launchRows(bg, fn, st, cfg, dOut, 0); e != nil {
						t.Fatalf("launch: %v", e)
					}
				}
				_ = st.Synchronize(bg)
				return time.Since(t0) / reps
			}
			rn, tile, mma := time1(fnRN, rnCfg(sh.N)), time1(fnTile, sweepCfg(sh.N, M)), time1(fnMMA, mmaCfg)
			totRN, totTile, totMMA = totRN+rn, totTile+tile, totMMA+mma
			ops := 2 * float64(sh.N) * float64(sh.K) * float64(M)
			totOps += ops
			t.Logf("%-20s N=%5d K=%5d M=%d: rn %8v  tile %8v (%5.1f TOPS)  %s %8v (%5.1f TOPS)", sh.name, sh.N, sh.K, M, rn,
				tile, ops/tile.Seconds()/1e12, mmaName, mma, ops/mma.Seconds()/1e12)
			dOut.Close()
			c.closeBuffers()
		}
		t.Logf("all seven, M=%d (TRN=%d TTM=%d): rn %v  tile %v (%.1f TOPS)  %s %v (%.1f TOPS)", M, trn, ttm, totRN, totTile,
			totOps/totTile.Seconds()/1e12, mmaName, totMMA, totOps/totMMA.Seconds()/1e12)
	}
}

// checkAgainstRN holds a candidate GEMM's output to gemv_w4a8_rn's at TestGemmMMA_vsExact's bar (relative to the output scale).
func checkAgainstRN(t *testing.T, bg context.Context, cx *gc.Context, c *w4a8Case, fnRN, fnMMA *gc.Function, st *gc.Stream, cfg gc.LaunchConfig, name string) {
	t.Helper()
	dRef := mustAlloc[float32](t, cx, c.M*c.N)
	dGot := mustAlloc[float32](t, cx, c.M*c.N)
	defer dRef.Close()
	defer dGot.Close()
	if e := c.launchRows(bg, fnRN, st, rnCfg(c.N), dRef, 0); e != nil {
		t.Fatalf("rn: %v", e)
	}
	if e := c.launchRows(bg, fnMMA, st, cfg, dGot, 0); e != nil {
		t.Fatalf("candidate: %v", e)
	}
	if e := st.Synchronize(bg); e != nil {
		t.Fatalf("sync: %v", e)
	}
	ref, got := make([]float32, c.M*c.N), make([]float32, c.M*c.N)
	_ = gc.CopyDtoH(bg, ref, dRef)
	_ = gc.CopyDtoH(bg, got, dGot)
	var maxAbs, maxDiff float64
	for i := range ref {
		maxAbs = math.Max(maxAbs, math.Abs(float64(ref[i])))
		maxDiff = math.Max(maxDiff, math.Abs(float64(ref[i])-float64(got[i])))
	}
	if rel := maxDiff / maxAbs; rel > gemmMMAMaxRelDelta {
		t.Fatalf("%s M=%d: candidate differs from gemv_w4a8_rn by %.3e of the output scale (bar %.0e): not timing a wrong kernel",
			name, c.M, rel, gemmMMAMaxRelDelta)
	}
}
