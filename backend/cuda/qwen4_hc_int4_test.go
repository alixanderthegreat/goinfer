//go:build cuda && goinfer_testhooks

package cuda

import (
	"math"
	"math/rand/v2"
	"os"
	"testing"

	gc "github.com/eitamring/gocudrv/cuda"
	"github.com/townsendmerino/aikit/v2/linalg"
	gpu "github.com/townsendmerino/goinfer/backend/cuda/internal/gpudev"
	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
)

// TestQwen4HCInt4_mixMatrices holds a hyper-connection mix matrix as int4 (the load's, qwen4HCInt4) at Qwen4-35B-A3B's down and up
// shapes and a narrow one, and checks the three ways a pass reads it (goinfer #134):
//   - decode's gemv_w4f32 (qwen4MatGemv) and the exact prefill class's gemv_w4f32_rows agree bit for bit on every row, so an exact
//     prefill stays its sequential decode;
//   - q4_dequant_w4, the fast class's widening, gives exactly the floats WeightMat.Row gives;
//   - and gemv_w4f32 is the f32 GEMV over those floats up to rounding (it scales a group's sum, not each product).
func TestQwen4HCInt4_mixMatrices(t *testing.T) {
	if err := gc.Init(); err != nil {
		t.Skipf("cuInit failed (no driver): %v", err)
	}
	src := "../../decoder/testdata/qwen4-moe-tiny"
	if _, err := os.Stat(src + "/model.safetensors"); err != nil {
		t.Skipf("no qwen4_moe fixture at %s: %v", src, err)
	}
	dir := t.TempDir()
	if err := os.CopyFS(dir, os.DirFS(src)); err != nil {
		t.Fatal(err)
	}
	m, err := decoder.Load(dir, decoder.Options{Backend: "cuda", Quant: "int4"})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	r, ok := m.ResidentForwardForTest().(*cudaResident)
	if !ok || r.q4 == nil {
		t.Fatalf("the fixture did not go resident as Qwen4-MoE: %s", m.ResidentDecline())
	}
	held := 0
	for i := range r.layers {
		if ql := r.layers[i].q4; ql != nil && ql.attn.down.int4() && ql.mlp.down.int4() {
			held++
		}
	}
	if held != len(r.layers) {
		t.Errorf("%d of %d layers of the int4 fixture hold their mixers' down matrices as int4", held, len(r.layers))
	}

	rng := rand.New(rand.NewPCG(134, 1))
	const rows = 3
	for _, sh := range []struct {
		name string
		N, K int
	}{{"down", 256, 8192}, {"up", 8192, 256}, {"narrow", 3, 32}} {
		t.Run(sh.name, func(t *testing.T) {
			N, K := sh.N, sh.K
			f := make([]float32, N*K)
			for i := range f {
				f[i] = float32(rng.NormFloat64() * 0.05)
			}
			w := linalg.QuantizeInt4(f, N, K, 32)
			if !qwen4HCInt4(&w) {
				t.Fatalf("a %dx%d int4 matrix is not held as int4", N, K)
			}
			wide := make([]float32, N*K)
			for n := range N {
				w.Row(n, wide[n*K:(n+1)*K])
			}
			a := make([]float32, rows*K)
			for i := range a {
				a[i] = float32(rng.NormFloat64())
			}
			h, err := packWeight(&w)
			if err != nil {
				t.Fatal(err)
			}
			dec, ref, batch, deq := make([]float32, rows*N), make([]float32, rows*N), make([]float32, rows*N), make([]float32, N*K)
			err = r.do(func() error {
				defer r.onLine(mem.LineTest)()
				mq, mf := qwen4Mat{q: r.upW(h)}, qwen4Mat{f: r.up32(wide)}
				ab := r.up32(a)
				dDec, dRef, dBatch, dq := wbuf[float32](r, rows*N), wbuf[float32](r, rows*N), wbuf[float32](r, rows*N), wbuf[float32](r, N*K)
				for row := range rows {
					ar, off := ab.Sub(4*row*K, 4*K, K), 4*row*N
					if e := r.qwen4MatGemv(mq, ar, N, K, dDec.Sub(off, 4*N, N)); e != nil {
						return e
					}
					if e := r.qwen4MatGemv(mf, ar, N, K, dRef.Sub(off, 4*N, N)); e != nil {
						return e
					}
				}
				if e := r.launch(r.q4.pW4F32Rows, LaunchConfig{GridX: uint32((N + 7) / 8), GridY: rows, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
					Arg(mq.q.W), Arg(ab), Arg(mq.q.ws16), i32(N), i32(K/8), i32(K/32), i32(rows), Arg(dBatch)); e != nil {
					return e
				}
				if _, e := r.qwen4MatF32(mq, dq); e != nil {
					return e
				}
				if e := r.stream.Sync(); e != nil {
					return e
				}
				for _, c := range []struct {
					b   Buffer
					out []float32
				}{{dDec, dec}, {dRef, ref}, {dBatch, batch}, {dq, deq}} {
					if e := gpu.Download(c.b, c.out); e != nil {
						return e
					}
				}
				return nil
			})
			if err != nil {
				t.Fatal(err)
			}
			for i := range dec {
				if math.Float32bits(batch[i]) != math.Float32bits(dec[i]) {
					t.Fatalf("row %d output %d: gemv_w4f32_rows %v, gemv_w4f32 %v", i/N, i%N, batch[i], dec[i])
				}
			}
			for i := range deq {
				if math.Float32bits(deq[i]) != math.Float32bits(wide[i]) {
					t.Fatalf("weight %d (row %d, col %d): q4_dequant_w4 %v, WeightMat.Row %v", i, i/K, i%K, deq[i], wide[i])
				}
			}
			worst := 0.0
			for i := range dec {
				row, n := i/N, i%N
				mag := 0.0 // the sum of |w|·|a|, the scale rounding is relative to
				for k := range K {
					mag += math.Abs(float64(wide[n*K+k]) * float64(a[row*K+k]))
				}
				worst = max(worst, math.Abs(float64(dec[i])-float64(ref[i]))/max(mag, 1e-30))
			}
			if worst > 1e-5 {
				t.Errorf("gemv_w4f32 against the f32 GEMV over the same floats: worst error %.3g of the products' magnitude, want <= 1e-5", worst)
			}
			t.Logf("%dx%d: decode and the exact prefill bit-equal on %d rows; the widening bit-equal to Row; against f32 worst %.3g", N, K, rows, worst)
		})
	}
}
