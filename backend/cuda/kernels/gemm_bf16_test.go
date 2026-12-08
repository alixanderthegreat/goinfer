//go:build cuda

package kernels

import (
	"context"
	"math"
	"os"
	"slices"
	"testing"
	"time"

	gc "github.com/eitamring/gocudrv/cuda"
	"github.com/townsendmerino/aikit/v2/linalg"
)

// The batched prefill's W16A32 projections. gemv_bf16f32_rows / gemv_f32f32_rows must give, row for row, the decode GEMV's bits
// (gemv_bf16.cu) at every M and at odd N and K; gemm_bf16f32_tc80 must match a float64 Go reference over the same bf16-rounded
// activations, and its distance from the unrounded product is the stated cost of rounding the activations for the MMA.

const (
	bf16TCMaxRelErr      = 1e-5 // against the reference over bf16-rounded activations: f32 accumulation order only
	bf16TCRoundingMaxRel = 1e-2 // against the unrounded product: the activation rounding, a sanity ceiling (measured below)
)

// bf16Kernels loads gemv_bf16.ptx, gemv_bf16_rows.ptx and, on sm_80+, gemm_bf16_tc80.ptx.
type bf16Kernels struct {
	cx                           *gc.Context
	stream                       *gc.Stream
	gemv, gemvF, rows, rowsF, tc *gc.Function
}

func loadBF16Kernels(t *testing.T) *bf16Kernels {
	t.Helper()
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
	t.Cleanup(func() { cx.Close() })
	fn := func(ptx []byte, name string) *gc.Function {
		mod, err := cx.LoadModule(ptx)
		if err != nil {
			t.Fatalf("LoadModule for %s: %v", name, err)
		}
		f, err := mod.Function(name)
		if err != nil {
			t.Fatal(err)
		}
		return f
	}
	k := &bf16Kernels{cx: cx, stream: mustStream(t, cx)}
	k.gemv, k.gemvF = fn(gemvBF16PTX, "gemv_bf16f32"), fn(gemvBF16PTX, "gemv_f32f32")
	k.rows, k.rowsF = fn(gemvBF16RowsPTX, "gemv_bf16f32_rows"), fn(gemvBF16RowsPTX, "gemv_f32f32_rows")
	if major, err := dev.Attribute(gc.DeviceAttributeComputeCapabilityMajor); err == nil && major >= 8 {
		k.tc = fn(gemmBF16TC80PTX, "gemm_bf16f32_tc80")
	}
	return k
}

func (k *bf16Kernels) upF(t *testing.T, v []float32) *gc.Buffer[float32] {
	b := mustAlloc[float32](t, k.cx, len(v))
	if e := copyHtoD(context.Background(), b, v); e != nil {
		t.Fatal(e)
	}
	return b
}

func (k *bf16Kernels) up16(t *testing.T, v []uint16) *gc.Buffer[uint16] {
	b := mustAlloc[uint16](t, k.cx, len(v))
	if e := copyHtoD(context.Background(), b, v); e != nil {
		t.Fatal(e)
	}
	return b
}

func (k *bf16Kernels) read(t *testing.T, b *gc.Buffer[float32], n int) []float32 {
	bg := context.Background()
	if e := k.stream.Synchronize(bg); e != nil {
		t.Fatal(e)
	}
	out := make([]float32, n)
	if e := gc.CopyDtoH(bg, out, b); e != nil {
		t.Fatal(e)
	}
	return out
}

func (k *bf16Kernels) launch(t *testing.T, f *gc.Function, cfg gc.LaunchConfig, args ...gc.KernelArg) {
	if e := f.LaunchOn(context.Background(), k.stream, cfg, args...); e != nil {
		t.Fatal(e)
	}
}

func gemvCfg(N, M int) gc.LaunchConfig {
	return gc.LaunchConfig{GridX: uint32((N + 7) / 8), GridY: uint32((M + 15) / 16), GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1}
}

func tcCfg(N, M int) gc.LaunchConfig {
	return gc.LaunchConfig{GridX: uint32((N + 63) / 64), GridY: uint32((M + 63) / 64), GridZ: 1, BlockX: 128, BlockY: 1, BlockZ: 1}
}

func bf16Bits(f []float32) []uint16 {
	u := make([]uint16, len(f))
	for i, v := range f {
		u[i] = linalg.F32ToBF16(v)
	}
	return u
}

// TestGemvBF16Rows_bitIdenticalToGemv: every row of the rows kernels, plain and with bias and accumulate, is the decode GEMV's
// output for that row alone, bit for bit, over row counts that fill, split and leave ragged its 16-row groups.
func TestGemvBF16Rows_bitIdenticalToGemv(t *testing.T) {
	k := loadBF16Kernels(t)
	for _, sh := range [][2]int{{1, 1}, {7, 3}, {33, 7}, {65, 64}, {257, 129}, {300, 4096}, {129, 4097}} {
		N, K := sh[0], sh[1]
		wf := bf16GemvRand(N*K, uint32(N+3*K))
		dBits, dWf := k.up16(t, bf16Bits(wf)), k.upF(t, wf)
		bias := bf16GemvRand(N, 17)
		dBias := k.upF(t, bias)
		for _, M := range []int{1, 5, 16, 17, 37} {
			A := bf16GemvRand(M*K, uint32(M+K))
			base := bf16GemvRand(M*N, 23)
			dA, dOut, dRow, dOne := k.upF(t, A), mustAlloc[float32](t, k.cx, M*N), mustAlloc[float32](t, k.cx, K), mustAlloc[float32](t, k.cx, N)
			for _, kk := range []struct {
				name      string
				gemv, rws *gc.Function
				w         gc.KernelArg
			}{{"bf16", k.gemv, k.rows, gc.Arg(dBits)}, {"f32", k.gemvF, k.rowsF, gc.Arg(dWf)}} {
				for _, acc := range []int32{0, 1} {
					biasArg := gc.ArgDevicePtr(0)
					if acc == 1 {
						biasArg = gc.Arg(dBias)
					}
					if e := copyHtoD(context.Background(), dOut, base); e != nil {
						t.Fatal(e)
					}
					k.launch(t, kk.rws, gemvCfg(N, M), kk.w, gc.Arg(dA), biasArg, gc.ArgValue(int32(N)), gc.ArgValue(int32(K)),
						gc.ArgValue(int32(M)), gc.Arg(dOut), gc.ArgValue(acc))
					got := k.read(t, dOut, M*N)
					diff := 0
					for m := range M {
						if e := copyHtoD(context.Background(), dRow, A[m*K:(m+1)*K]); e != nil {
							t.Fatal(e)
						}
						if e := copyHtoD(context.Background(), dOne, base[m*N:(m+1)*N]); e != nil {
							t.Fatal(e)
						}
						k.launch(t, kk.gemv, gemvCfg(N, 1), kk.w, gc.Arg(dRow), biasArg, gc.ArgValue(int32(N)), gc.ArgValue(int32(K)),
							gc.Arg(dOne), gc.ArgValue(acc))
						want := k.read(t, dOne, N)
						for n := range N {
							if math.Float32bits(want[n]) != math.Float32bits(got[m*N+n]) {
								diff++
							}
						}
					}
					if diff != 0 {
						t.Errorf("%s rows %dx%d M=%d accum=%d: %d of %d outputs differ from the decode GEMV's bits", kk.name, N, K, M, acc, diff, M*N)
					}
				}
			}
			for _, b := range []interface{ Close() error }{dA, dOut, dRow, dOne} {
				b.Close()
			}
		}
		t.Logf("%dx%d: rows kernels bit-identical to the decode GEMVs at M 1, 5, 16, 17, 37, plain and bias+accumulate", N, K)
		dBits.Close()
		dWf.Close()
		dBias.Close()
	}
}

// tcRef is dst[m,n] = base + bias + sum_k W[n,k]*A[m,k] in float64 over the bf16 weights; round rounds each activation to bf16
// first, as the MMA reads it.
func tcRef(wb []uint16, A, bias, base []float32, M, N, K int, round, swap bool) []float64 {
	out := make([]float64, M*N)
	ar := make([]float64, K)
	for m := range M {
		for k := range K {
			v := A[m*K+k]
			if round {
				v = math.Float32frombits(uint32(linalg.F32ToBF16(v)) << 16)
			}
			ar[k] = float64(v)
		}
		for n := range N {
			var acc float64
			for k := range K {
				kk := k
				if swap && k^1 < K {
					kk = k ^ 1
				}
				acc += float64(math.Float32frombits(uint32(wb[n*K+kk])<<16)) * ar[k]
			}
			if bias != nil {
				acc += float64(bias[n])
			}
			if base != nil {
				acc += float64(base[m*N+n])
			}
			out[m*N+n] = acc
		}
	}
	return out
}

func TestGemmBF16TC80_matchesGoReference(t *testing.T) {
	k := loadBF16Kernels(t)
	if k.tc == nil {
		t.Skip("device below sm_80: gemm_bf16f32_tc80 does not load here")
	}
	for _, sh := range [][3]int{{1, 1, 1}, {5, 7, 3}, {17, 33, 40}, {64, 64, 32}, {70, 130, 100}, {128, 96, 4096}, {100, 257, 4097}, {37, 1000, 4096}} {
		M, N, K := sh[0], sh[1], sh[2]
		wb := bf16Bits(bf16GemvRand(N*K, uint32(N+K)))
		A, bias, base := bf16GemvRand(M*K, uint32(M+2*K)), bf16GemvRand(N, 31), bf16GemvRand(M*N, 37)
		dW, dA, dBias, dOut := k.up16(t, wb), k.upF(t, A), k.upF(t, bias), mustAlloc[float32](t, k.cx, M*N)
		if e := copyHtoD(context.Background(), dOut, make([]float32, M*N)); e != nil {
			t.Fatal(e)
		}
		k.launch(t, k.tc, tcCfg(N, M), gc.Arg(dW), gc.Arg(dA), gc.ArgDevicePtr(0), gc.ArgValue(int32(N)), gc.ArgValue(int32(K)),
			gc.ArgValue(int32(M)), gc.Arg(dOut), gc.ArgValue(int32(0)))
		got := k.read(t, dOut, M*N)
		eR := w4f32RelErr(got, tcRef(wb, A, nil, nil, M, N, K, true, false))
		eU := w4f32RelErr(got, tcRef(wb, A, nil, nil, M, N, K, false, false))
		t.Logf("tc80 %dx%dx%d (MxNxK): max rel error %.3g against bf16-rounded activations (bar %g), %.3g against unrounded (the rounding's cost, ceiling %g)",
			M, N, K, eR, bf16TCMaxRelErr, eU, bf16TCRoundingMaxRel)
		if eR > bf16TCMaxRelErr || eU > bf16TCRoundingMaxRel {
			t.Errorf("tc80 %dx%dx%d: %.3g / %.3g over the bars", M, N, K, eR, eU)
		}
		if K > 1 {
			if es := w4f32RelErr(got, tcRef(wb, A, nil, nil, M, N, K, true, true)); es <= bf16TCMaxRelErr {
				t.Errorf("tc80 %dx%dx%d: a planted column swap stays under the bar (%.3g)", M, N, K, es)
			}
		}
		if e := copyHtoD(context.Background(), dOut, base); e != nil {
			t.Fatal(e)
		}
		k.launch(t, k.tc, tcCfg(N, M), gc.Arg(dW), gc.Arg(dA), gc.Arg(dBias), gc.ArgValue(int32(N)), gc.ArgValue(int32(K)),
			gc.ArgValue(int32(M)), gc.Arg(dOut), gc.ArgValue(int32(1)))
		if e := w4f32RelErr(k.read(t, dOut, M*N), tcRef(wb, A, bias, base, M, N, K, true, false)); e > bf16TCMaxRelErr {
			t.Errorf("tc80 %dx%dx%d bias+accumulate: %.3g over the bar", M, N, K, e)
		}
		// A row's result does not depend on the pass it lands in: the first row alone gives the same bits.
		dOne := mustAlloc[float32](t, k.cx, N)
		k.launch(t, k.tc, tcCfg(N, 1), gc.Arg(dW), gc.Arg(dA), gc.ArgDevicePtr(0), gc.ArgValue(int32(N)), gc.ArgValue(int32(K)),
			gc.ArgValue(int32(1)), gc.Arg(dOne), gc.ArgValue(int32(0)))
		one := k.read(t, dOne, N)
		dOne.Close()
		for n := range N {
			if math.Float32bits(one[n]) != math.Float32bits(got[n]) {
				t.Errorf("tc80 %dx%dx%d: row 0 alone differs from row 0 of the pass at column %d", M, N, K, n)
				break
			}
		}
		for _, b := range []interface{ Close() error }{dW, dA, dBias, dOut} {
			b.Close()
		}
	}
}

// TestGemmBF16_speed (GOINFER_BF16_GEMM_SPEED=1) times one projection of M=512 rows at a 9B's shapes three ways: the per-token
// loop (gemv_bf16f32 launched once per row), the exact rows kernel and the tensor-core GEMM. Median of 5 after a warm-up. A
// measurement, not a gate.
func TestGemmBF16_speed(t *testing.T) {
	if os.Getenv("GOINFER_BF16_GEMM_SPEED") == "" {
		t.Skip("a measurement: set GOINFER_BF16_GEMM_SPEED=1")
	}
	k := loadBF16Kernels(t)
	const M = 512
	bg := context.Background()
	timeIt := func(run func()) float64 {
		run()
		if e := k.stream.Synchronize(bg); e != nil {
			t.Fatal(e)
		}
		var ms []float64
		for range 5 {
			t0 := time.Now()
			run()
			if e := k.stream.Synchronize(bg); e != nil {
				t.Fatal(e)
			}
			ms = append(ms, float64(time.Since(t0).Microseconds())/1000)
		}
		slices.Sort(ms)
		return ms[2]
	}
	for _, sh := range []struct {
		name string
		N, K int
	}{{"ffn gate/up", 12288, 4096}, {"ffn down", 4096, 12288}, {"deltanet in_proj qkv", 8192, 4096}, {"deltanet z / out", 4096, 4096}} {
		N, K := sh.N, sh.K
		dW := k.up16(t, bf16Bits(bf16GemvRand(N*K, 3)))
		dA := k.upF(t, bf16GemvRand(M*K, 5))
		dOut := mustAlloc[float32](t, k.cx, M*N)
		tok := timeIt(func() {
			for range M {
				k.launch(t, k.gemv, gemvCfg(N, 1), gc.Arg(dW), gc.Arg(dA), gc.ArgDevicePtr(0), gc.ArgValue(int32(N)), gc.ArgValue(int32(K)),
					gc.Arg(dOut), gc.ArgValue(int32(0)))
			}
		})
		rows := timeIt(func() {
			k.launch(t, k.rows, gemvCfg(N, M), gc.Arg(dW), gc.Arg(dA), gc.ArgDevicePtr(0), gc.ArgValue(int32(N)), gc.ArgValue(int32(K)),
				gc.ArgValue(int32(M)), gc.Arg(dOut), gc.ArgValue(int32(0)))
		})
		tc := math.NaN()
		if k.tc != nil {
			tc = timeIt(func() {
				k.launch(t, k.tc, tcCfg(N, M), gc.Arg(dW), gc.Arg(dA), gc.ArgDevicePtr(0), gc.ArgValue(int32(N)), gc.ArgValue(int32(K)),
					gc.ArgValue(int32(M)), gc.Arg(dOut), gc.ArgValue(int32(0)))
			})
		}
		flop := 2 * float64(M) * float64(N) * float64(K)
		t.Logf("%-22s M=%d N=%d K=%d: per-token loop %8.2f ms | rows (exact) %7.2f ms (%.1fx) | tc80 %7.2f ms (%.1fx, %.1f TFLOP/s)",
			sh.name, M, N, K, tok, rows, tok/rows, tc, tok/tc, flop/(tc*1e9))
		dW.Close()
		dA.Close()
		dOut.Close()
	}
}
