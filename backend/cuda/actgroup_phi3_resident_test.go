//go:build cuda && goinfer_testhooks

package cuda

import (
	"context"
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	gc "github.com/eitamring/gocudrv/cuda"
	gpu "github.com/townsendmerino/goinfer/backend/cuda/internal/gpudev"
	"github.com/townsendmerino/goinfer/chat"
	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
	"github.com/townsendmerino/goinfer/internal/testgate"
	"github.com/townsendmerino/goinfer/tokenizer"
)

func cosine64(a, b []float32) float64 {
	var ab, aa, bb float64
	for i := range a {
		ab += float64(a[i]) * float64(b[i])
		aa += float64(a[i]) * float64(a[i])
		bb += float64(b[i]) * float64(b[i])
	}
	return ab / math.Sqrt(aa*bb)
}

// TestActGroup_phi3ResidentMatchesCPU: Phi-3-mini resident on CUDA at int8int8 with per-32 activation
// scales (queue-engineering.md H2's configuration that passed the quality gate) — admitted despite
// the activation-quantization hazard, it runs the actgroup.cu kernels; its logits over a ~130-token
// chat prompt (filler, the regime that broke per-vector scales) match the CPU per-32 path to kernel
// accumulation order, and hold the gate's quality bar against goinfer's own f32.
//
//	GOINFER_PHI3_MINI_GGUF=~/models/phi3-mini-4k-gguf/Phi-3-mini-4k-instruct-q4.gguf \
//	  go test -tags 'cuda goinfer_testhooks' ./cuda -run TestActGroup_phi3Resident -v
func TestActGroup_phi3ResidentMatchesCPU(t *testing.T) {
	path := os.Getenv("GOINFER_PHI3_MINI_GGUF")
	if path == "" {
		t.Skip("set GOINFER_PHI3_MINI_GGUF")
	}
	tk, err := tokenizer.LoadGGUF(path)
	if err != nil {
		t.Fatal(err)
	}
	tmpl, err := chat.Detect(chat.Meta{ChatTemplate: tk.ChatTemplate(), HasToken: tk.Has})
	if err != nil {
		t.Fatal(err)
	}
	text := strings.Repeat("the ", 110) + "\n\nThe text above is only filler. Now write a long, detailed essay about the history of the printing press."
	ids, err := tk.EncodeSegments(tmpl.RenderSegments("", []chat.Turn{{Role: "user", Content: text}}), false)
	if err != nil {
		t.Fatal(err)
	}

	// ResidentContext 512: 4096 positions of f32 KV plus the int8 weights exceed an 8 GB card.
	gpu, err := decoder.Load(path, decoder.Options{Backend: "cuda", Quant: "int8int8", ActQuantGroup: 32, ResidentContext: 512})
	if err != nil {
		t.Fatalf("cuda load: %v", err)
	}
	defer gpu.Close()
	rf := gpu.ResidentForwardForTest()
	if rf == nil {
		t.Fatalf("resident did not engage: %s", gpu.ResidentDecline())
	}
	if r, ok := rf.(*cudaResident); !ok || !r.actG32 {
		t.Fatal("resident engaged without the per-32 kernels")
	}
	var gl [][]float32
	for p, id := range ids {
		lg, err := rf.Forward(gpu.EmbedResidentForTest(id), p)
		if err != nil {
			t.Fatalf("resident forward pos %d: %v", p, err)
		}
		gl = append(gl, slices.Clone(lg))
	}

	cpuLogits := func(opts decoder.Options) [][]float32 {
		m, err := decoder.Load(path, opts)
		if err != nil {
			t.Fatalf("cpu load %+v: %v", opts, err)
		}
		defer m.Close()
		c := m.NewCache(len(ids) + 1)
		out := make([][]float32, len(ids))
		for p, id := range ids {
			lg, err := m.ForwardForTest(id, c)
			if err != nil {
				t.Fatal(err)
			}
			out[p] = slices.Clone(lg)
		}
		return out
	}
	stats := func(name string, ref [][]float32) (p10, median float64) {
		cs := make([]float64, len(ids))
		for p := range ids {
			cs[p] = cosine64(gl[p], ref[p])
		}
		slices.Sort(cs)
		t.Logf("%s: %d positions, cosine min %.6f p10 %.6f median %.6f", name, len(ids), cs[0], cs[len(cs)/10], cs[len(cs)/2])
		return cs[len(cs)/10], cs[len(cs)/2]
	}
	// The kernels are responsible for matching the CPU per-32 path, not for the prompt's own difficulty:
	// on this prompt the CPU per-32 path itself sits below the gate's quality on the gate's own prompt. So
	// the bars are relative: median agreement with CPU per-32, and quality no worse than CPU per-32's on
	// the same prompt. Figures: docs/code-notes/cuda.md#TestActGroup_phi3ResidentMatchesCPU.bars.
	cpuG, f32 := cpuLogits(decoder.Options{Quant: "int8int8", ActQuantGroup: 32}), cpuLogits(decoder.Options{})
	_, agreeMed := stats("cuda per-32 vs cpu per-32", cpuG)
	cudaQ, _ := stats("cuda per-32 vs cpu f32", f32)
	gl = cpuG
	cpuQ, _ := stats("cpu per-32 vs cpu f32 (same prompt, the baseline)", f32)
	if agreeMed < 0.9995 {
		t.Errorf("CUDA per-32 vs CPU per-32: median cosine %.6f, want >= 0.9995 (same algorithm; differs only by kernel rounding)", agreeMed)
	}
	if cudaQ < cpuQ-0.01 {
		t.Errorf("CUDA per-32 quality p10 %.4f is worse than the CPU per-32 path's %.4f on the same prompt", cudaQ, cpuQ)
	}
}

// TestActCfg_spreadsOnlyPer32 pins actCfg's grid: a per-32 activation kernel gets a block for every blockDim/32 groups (Phi-3's
// shapes: the 3,072-wide norm and quant on 12 blocks of 256, the 8,192-wide GLU on 8 of 1,024), a per-vector one keeps one block
// (its absmax spans the vector). Bit-identity at every grid is the kernels' own test
// (kernels/actgroup_kernel_test.go:TestActGroupKernels_warpQuantizersEqualSerial).
func TestActCfg_spreadsOnlyPer32(t *testing.T) {
	for _, c := range []struct {
		g32            bool
		block, n, want int
	}{
		{true, 256, 3072, 12}, {true, glueQuantThreads, 8192, 8}, {true, 256, 64, 1}, {true, 256, 288, 2},
		{false, 256, 3072, 1}, {false, glueQuantThreads, 8192, 1},
	} {
		r := &cudaResident{actG32: c.g32}
		if got := r.actCfg(c.block, 4, c.n).GridX; int(got) != c.want {
			t.Errorf("actCfg(block %d, n %d) with actG32 %v: grid %d, want %d", c.block, c.n, c.g32, got, c.want)
		}
	}
}

// prefillG32Rig is phi3-tiny resident at int8int8 with per-32 activations: every per-32 decode kernel and prefill_g32.cu's
// batched kernels are bound, so kernel-level checks can run on synthetic shapes. It skips without a device.
func prefillG32Rig(t *testing.T) (*decoder.Model, *cudaResident) {
	t.Helper()
	if err := gc.Init(); err != nil {
		t.Skipf("cuInit: %v", err)
	}
	if _, err := gc.GetDevice(0); err != nil {
		t.Skipf("no device: %v", err)
	}
	m, err := decoder.Load("../../testdata/phi3-tiny", decoder.Options{Backend: "cuda", Quant: "int8int8", ActQuantGroup: 32})
	if err != nil {
		t.Fatalf("load phi3-tiny: %v", err)
	}
	t.Cleanup(func() { m.Close() })
	rf, ok := m.ResidentForwardForTest().(*cudaResident)
	if !ok || !rf.actG32 {
		t.Fatalf("phi3-tiny at int8int8/per-32 is not a per-32 CUDA resident (resident %T)", m.ResidentForwardForTest())
	}
	return m, rf
}

// g32TestWeight builds an N x K weight of the given kind in the layout the resident uploads: Q4_K's 144-byte and Q5_K's
// 176-byte blocks with sane f16 d/dmin, Q6_K in q6kPlanes' and IQ3_S in iq3sPlanes' planes with sane f16 d, int8 words with f32
// row scales.
func g32TestWeight(rf *cudaResident, rng *rand.Rand, kind string, N, K int) cudaWQ {
	nSB := K / 256
	half := func() uint32 { return uint32(0x1400 + rng.Intn(0x0c00)) } // positive f16 in about [0.001, 0.03]
	words := func(n int) []uint32 {
		w := make([]uint32, n)
		for i := range w {
			w[i] = rng.Uint32()
		}
		return w
	}
	wt := cudaWQ{kind: kind, N: N, K: K}
	switch kind {
	case "q4k", "q5k":
		per := map[string]int{"q4k": 36, "q5k": 44}[kind]
		w := words(N * nSB * per)
		for b := 0; b < N*nSB; b++ {
			w[b*per] = half() | half()<<16
		}
		wt.W = rf.tupu32(w)
	case "q6k":
		T := N * nSB
		w := words((210*T + 3) / 4)
		for g := range T {
			byteOff := 208*T + 2*g
			sh := uint(byteOff%4) * 8
			w[byteOff/4] = w[byteOff/4]&^(0xffff<<sh) | half()<<sh
		}
		wt.W = rf.tupu32(w)
	case "iq3s":
		T := N * nSB
		w := words((110*T + 3) / 4)
		for g := range T {
			byteOff := 108*T + 2*g
			sh := uint(byteOff%4) * 8
			w[byteOff/4] = w[byteOff/4]&^(0xffff<<sh) | half()<<sh
		}
		wt.W = rf.tupu32(w)
	case "int8":
		wt.W = rf.tupu32(words(N * K / 4))
		ws := make([]float32, N)
		for i := range ws {
			ws[i] = float32(rng.Float64()*0.02 + 0.001)
		}
		wt.ws = rf.tup32(ws)
	}
	return wt
}

func g32Floats(rng *rand.Rand, n int, scale float64) []float32 {
	f := make([]float32, n)
	for i := range f {
		f[i] = float32(rng.NormFloat64() * scale)
		if rng.Intn(97) == 0 {
			f[i] *= 40 // Phi-3-like outliers, so groups' scales differ widely
		}
	}
	return f
}

func sameBits32(a, b []float32) int {
	for i := range a {
		if math.Float32bits(a[i]) != math.Float32bits(b[i]) {
			return i
		}
	}
	return -1
}

// TestPrefillG32_rowsMatchDecode: each per-32 rows GEMV (prefill_g32.cu) equals its decode kernel (doG, one launch per activation
// row) bit for bit, for Q4_K, Q5_K, Q6_K, IQ3_S and int8, at M = 1..33 (inside and across the MT tile), N with a ragged last warp and
// block, K from one super-block to the FFN width, with and without a bias, writing and accumulating. From gemmG32ExactMinRows rows
// (gemmW8G32MinRows for int8) a kind runs as the pass runs it, on gemm_g32_exact.cu, and again on the rows GEMV. The batched quantizer
// produces both arms' activations, so a quantizer difference cannot hide here; TestPrefillG32_quantizersMatchDecode checks it.
//
// Q4_K also runs at walkN(K) rows, where a pass of 1 to 4 rows takes the persistent shape (q4kRowsShape: the weight is at least
// ppMinWeights) and its grid is too small for one unit a warp: each warp walks two units or more, and its prefetch crosses from
// one unit to the next.
func TestPrefillG32_rowsMatchDecode(t *testing.T) {
	_, rf := prefillG32Rig(t)
	// Two rows a warp, 8 warps a 256-thread block: walkN gives each warp of the persistent grid more than two units, on a weight
	// the persistent shape takes.
	walkN := func(K int) int { return max(2*(2*ppBlocksPerSM*rf.smCount*8), (rf.ppMin+K-1)/K) + 13 }
	rng := rand.New(rand.NewSource(7))
	const maxM = 33
	cases := 0
	for _, K := range []int{256, 768, 3072, 8192} {
		if pl, _, grid := rf.q4kRowsShape(4, walkN(K), K); pl != rf.bQ4KRowsPP4 || pl == (Pipeline{}) || grid == 0 {
			t.Fatalf("a 4-row q4k pass at %dx%d does not take the persistent shape here (SM count %d): the walk would not test it", walkN(K), K, rf.smCount)
		}
		x := g32Floats(rng, maxM*K, 1)
		for _, N := range []int{1, 15, 1001, walkN(K)} {
			bias := g32Floats(rng, N, 0.5)
			init := g32Floats(rng, maxM*N, 1)
			for _, kind := range []string{"q4k", "q5k", "q6k", "iq3s", "int8"} {
				if N == walkN(K) && kind != "q4k" {
					continue
				}
				err := rf.do(func() error {
					wt := g32TestWeight(rf, rng, kind, N, K)
					xb, aq, as := rf.tup32(x), rf.ti(maxM*K/4), rf.tf(maxM*rf.actScaleLen(K))
					if e := rf.launch(rf.bQuant, LaunchConfig{GridX: maxM, GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1, SharedMemBytes: 256 * 4},
						Arg(xb), gpu.ArgValue(int32(K)), Arg(aq), Arg(as), gpu.ArgValue(int32(maxM))); e != nil {
						return e
					}
					bb := rf.tup32(bias)
					for _, M := range []int{1, 2, 7, 8, 9, 17, 33} {
						for _, withBias := range []bool{false, true} {
							for _, accum := range []int32{0, 1} {
								ba := ArgNull()
								if withBias {
									ba = Arg(bb)
								}
								want := rf.tup32(init[:M*N])
								for m := range M {
									if e := rf.doG(wt, aq.At(m*K), as.At(m*rf.actScaleLen(K)*4), ba, want.At(m*N*4), accum); e != nil {
										return e
									}
								}
								takesGemm := kind != "int8" && M >= gemmG32ExactMinRows || kind == "int8" && M >= gemmW8G32MinRows
								for _, rowsOnly := range []bool{false, true} {
									if rowsOnly && !takesGemm {
										continue // the pass above ran the rows GEMV
									}
									got := rf.tup32(init[:M*N])
									before := rf.exactGemmLaunches
									restore := func() {}
									if rowsOnly {
										restore = withoutExactG32Gemm(rf)
									}
									e := rf.bGemvRowsG32(wt, aq, as, ba, got, M, accum)
									restore()
									if e != nil {
										return e
									}
									if ran := rf.exactGemmLaunches > before; ran != (takesGemm && !rowsOnly) {
										t.Fatalf("%s M=%d rowsOnly=%v: the exact GEMM ran = %v", kind, M, rowsOnly, ran)
									}
									if e := rf.stream.Sync(); e != nil {
										return e
									}
									w, g := make([]float32, M*N), make([]float32, M*N)
									if e := gpu.Download(want, w); e != nil {
										return e
									}
									if e := gpu.Download(got, g); e != nil {
										return e
									}
									if i := sameBits32(w, g); i >= 0 {
										t.Errorf("%s K=%d N=%d M=%d bias=%v accum=%d rowsOnly=%v: element (m=%d, n=%d) decode %v, batched kernel %v",
											kind, K, N, M, withBias, accum, rowsOnly, i/N, i%N, w[i], g[i])
									}
									cases++
								}
							}
						}
					}
					return nil
				})
				if err != nil {
					t.Fatalf("%s K=%d N=%d: %v", kind, K, N, err)
				}
			}
		}
	}
	t.Logf("%d cases, every output bit-equal to the decode kernel's", cases)
}

// withoutExactG32Gemm unloads the resident's gemm_g32_exact.cu kernels, so a pass runs the rows GEMVs, until the returned func.
func withoutExactG32Gemm(rf *cudaResident) (restore func()) {
	q4, q5, q6, w8 := rf.bQ4KExact, rf.bQ5KExact, rf.bQ6KExact, rf.bW8G32Exact
	rf.bQ4KExact, rf.bQ5KExact, rf.bQ6KExact, rf.bW8G32Exact = Pipeline{}, Pipeline{}, Pipeline{}, Pipeline{}
	return func() { rf.bQ4KExact, rf.bQ5KExact, rf.bQ6KExact, rf.bW8G32Exact = q4, q5, q6, w8 }
}

// q4kRowsShapes are prefill_g32.cu's q4kRows instantiations: R output rows a warp, T-row activation tiles. The first is the
// pass's default, gemv_q4k_g32_rows.
var q4kRowsShapes = []struct {
	name       string
	R, T, grid int // grid: a persistent shape's block count; 0: N at 8·R rows a block; ppGridProd: production's (q4kRowsShape)
}{
	{"gemv_q4k_g32_rows", 2, 8, 0}, {"gemv_q4k_g32_rows_r4m16", 4, 16, 0},
	{"gemv_q4k_g32_rows_pf_r2m4", 2, 4, 0}, {"gemv_q4k_g32_rows_pf_r2m8", 2, 8, 0},
	// pp_r2m4 at production's grid, and at 3 blocks, where each warp walks many units: the cross-unit prefetch.
	{"gemv_q4k_g32_rows_pp_r2m4", 2, 4, ppGridProd}, {"gemv_q4k_g32_rows_pp_r2m4", 2, 4, 3},
}

// ppGridProd marks a q4kRowsShapes entry that runs at the grid q4kRowsShape gives a persistent shape: ppBlocksPerSM a SM.
const ppGridProd = -1

// shapeGrid is the grid shape i of q4kRowsShapes launches over N rows on rf's device.
func shapeGrid(rf *cudaResident, i, N int) int {
	switch g := q4kRowsShapes[i].grid; {
	case g == ppGridProd:
		return ppBlocksPerSM * rf.smCount
	case g > 0:
		return g
	}
	rows := 8 * q4kRowsShapes[i].R
	return (N + rows - 1) / rows
}

// shapeLabel is shape i's name without the common prefix, with its grid when it has one of its own.
func shapeLabel(rf *cudaResident, i int) string {
	sh := q4kRowsShapes[i]
	name := strings.TrimPrefix(strings.TrimPrefix(sh.name, "gemv_q4k_g32_rows"), "_")
	if name == "" {
		name = "base"
	}
	if sh.grid != 0 {
		name += fmt.Sprintf("@%d", shapeGrid(rf, i, 0))
	}
	return name
}

// q4kShapeLauncher loads every q4kRows shape from the embedded module and returns a launcher for shape i over M rows.
func q4kShapeLauncher(t *testing.T, rf *cudaResident) func(i int, wt cudaWQ, aq, as Buffer, bias KernelArg, dst Buffer, M int, accum int32) error {
	t.Helper()
	if rf.smCount == 0 {
		t.Fatal("the SM count is unread: the persistent shape's production grid (ppGridProd) is unknown")
	}
	var pl []Pipeline
	err := rf.do(func() error {
		mod, e := rf.dev.CompileLibrary(prefillG32PTX)
		if e != nil {
			return e
		}
		for _, s := range q4kRowsShapes {
			p, e := rf.dev.NewComputePipeline(mod, s.name)
			if e != nil {
				return fmt.Errorf("%s: %w", s.name, e)
			}
			pl = append(pl, p)
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	return func(i int, wt cudaWQ, aq, as Buffer, bias KernelArg, dst Buffer, M int, accum int32) error {
		cfg := LaunchConfig{GridX: uint32(shapeGrid(rf, i, wt.N)), GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1}
		return rf.launch(pl[i], cfg, Arg(wt.W), Arg(aq), Arg(as), bias, gpu.ArgValue(int32(wt.N)), gpu.ArgValue(int32(wt.K/256)),
			gpu.ArgValue(int32(M)), Arg(dst), gpu.ArgValue(accum))
	}
}

// TestPrefillG32_q4kShapesMatchDecode: every q4kRows shape equals decode's gemv_q4k_g32 bit for bit, at M across and inside each
// shape's tile, N with a ragged last warp and block for every R, with and without a bias, writing and accumulating.
func TestPrefillG32_q4kShapesMatchDecode(t *testing.T) {
	_, rf := prefillG32Rig(t)
	launch := q4kShapeLauncher(t, rf)
	rng := rand.New(rand.NewSource(13))
	const maxM = 17
	cases := 0
	for _, K := range []int{256, 3072} {
		x := g32Floats(rng, maxM*K, 1)
		for _, N := range []int{1, 15, 37, 1001} {
			bias, init := g32Floats(rng, N, 0.5), g32Floats(rng, maxM*N, 1)
			err := rf.do(func() error {
				wt := g32TestWeight(rf, rng, "q4k", N, K)
				xb, aq, as := rf.tup32(x), rf.ti(maxM*K/4), rf.tf(maxM*rf.actScaleLen(K))
				if e := rf.launch(rf.bQuant, LaunchConfig{GridX: maxM, GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1, SharedMemBytes: 256 * 4},
					Arg(xb), gpu.ArgValue(int32(K)), Arg(aq), Arg(as), gpu.ArgValue(int32(maxM))); e != nil {
					return e
				}
				bb := rf.tup32(bias)
				for _, M := range []int{1, 2, 3, 4, 5, 7, 8, 9, 17} {
					for _, withBias := range []bool{false, true} {
						ba := ArgNull()
						if withBias {
							ba = Arg(bb)
						}
						for _, accum := range []int32{0, 1} {
							want := rf.tup32(init[:M*N])
							for m := range M {
								if e := rf.doG(wt, aq.At(m*K), as.At(m*rf.actScaleLen(K)*4), ba, want.At(m*N*4), accum); e != nil {
									return e
								}
							}
							w := make([]float32, M*N)
							if e := rf.stream.Sync(); e != nil {
								return e
							}
							if e := gpu.Download(want, w); e != nil {
								return e
							}
							for i, sh := range q4kRowsShapes {
								got := rf.tup32(init[:M*N])
								if e := launch(i, wt, aq, as, ba, got, M, accum); e != nil {
									return e
								}
								if e := rf.stream.Sync(); e != nil {
									return e
								}
								g := make([]float32, M*N)
								if e := gpu.Download(got, g); e != nil {
									return e
								}
								if j := sameBits32(w, g); j >= 0 {
									t.Errorf("%s K=%d N=%d M=%d bias=%v accum=%d: element (m=%d, n=%d) decode %v, rows %v",
										sh.name, K, N, M, withBias, accum, j/N, j%N, w[j], g[j])
								}
								cases++
							}
						}
					}
				}
				return nil
			})
			if err != nil {
				t.Fatalf("K=%d N=%d: %v", K, N, err)
			}
		}
	}
	t.Logf("%d cases, every output bit-equal to the decode kernel's", cases)
}

// TestPrefillG32_q4kRowsShapeTable pins q4kRowsShape's choice at each boundary: the pipeline, its rows a warp and its grid.
// Every shape is bit-identical, so the equality tests cannot see a wrong boundary; this can.
func TestPrefillG32_q4kRowsShapeTable(t *testing.T) {
	_, rf := prefillG32Rig(t)
	if rf.smCount == 0 {
		t.Fatal("the SM count is unread: the persistent shape's rows cannot be checked")
	}
	pp, pf4, pf8, r16 := rf.bQ4KRowsPP4, rf.bQ4KRowsPF4, rf.bQ4KRowsPF8, rf.bQ4KRowsR4M16
	for _, p := range []Pipeline{pp, pf4, pf8, r16} {
		if p == (Pipeline{}) {
			t.Fatal("a q4k rows shape is not bound")
		}
	}
	if pp == pf4 || pp == pf8 || pp == r16 || pf4 == pf8 || pf4 == r16 || pf8 == r16 {
		t.Fatal("two q4k rows shapes share a pipeline: the table below could not tell them apart")
	}
	// The table is the default floor's; the floor's knob has its own cases below.
	floor := rf.ppMin
	defer func() { rf.ppMin = floor }()
	rf.ppMin = ppMinWeights
	big, side := 17408, 5120 // a weight above ppMinWeights
	wave := ppBlocksPerSM * rf.smCount
	for _, c := range []struct {
		name       string
		M, N, K    int
		sms        int
		want       Pipeline
		rows, grid int
	}{
		{"1 row, a large weight", 1, big, side, rf.smCount, pp, 2, wave},
		{"4 rows, a large weight", 4, big, side, rf.smCount, pp, 2, wave},
		{"4 rows, exactly ppMinWeights", 4, 8192, ppMinWeights / 8192, rf.smCount, pp, 2, wave},
		{"4 rows, one row of K under ppMinWeights", 4, 8192, ppMinWeights/8192 - 1, rf.smCount, pf4, 2, 0},
		{"1 row, a small weight", 1, 1024, side, rf.smCount, pf4, 2, 0},
		{"4 rows, the SM count unread", 4, big, side, 0, pf4, 2, 0},
		{"5 rows", 5, big, side, rf.smCount, pf8, 2, 0},
		{"8 rows", 8, 1024, side, rf.smCount, pf8, 2, 0},
		{"9 rows", 9, big, side, rf.smCount, r16, 4, 0},
		{"16 rows, a small weight", 16, 1, 256, rf.smCount, r16, 4, 0},
		{"256 rows", 256, big, side, rf.smCount, r16, 4, 0},
	} {
		sms := rf.smCount
		rf.smCount = c.sms
		pl, rows, grid := rf.q4kRowsShape(c.M, c.N, c.K)
		rf.smCount = sms
		if pl != c.want || rows != c.rows || grid != c.grid {
			t.Errorf("%s (M=%d, %dx%d, %d SMs): rows %d, grid %d, the expected pipeline %v; want rows %d, grid %d",
				c.name, c.M, c.N, c.K, c.sms, rows, grid, pl == c.want, c.rows, c.grid)
		}
	}
	// GOINFER_CUDA_Q4K_PP_MIN_WEIGHTS moves the floor: at 0 a 1-row pass on the smallest weight is persistent; at the largest
	// test weight plus one, a large weight is not; 9 rows is never persistent.
	for _, c := range []struct {
		name       string
		floor, M   int
		want       Pipeline
		rows, grid int
	}{
		{"floor 0, 1 row, a small weight", 0, 1, pp, 2, wave},
		{"floor 0, 9 rows", 0, 9, r16, 4, 0},
		{"floor above the weight, 4 rows", 1024*side + 1, 4, pf4, 2, 0},
	} {
		rf.ppMin = c.floor
		if pl, rows, grid := rf.q4kRowsShape(c.M, 1024, side); pl != c.want || rows != c.rows || grid != c.grid {
			t.Errorf("%s: rows %d, grid %d, the expected pipeline %v; want rows %d, grid %d", c.name, rows, grid, pl == c.want, c.rows, c.grid)
		}
	}
}

// TestPrefillG32_ppMinKnobReachesShapes: GOINFER_CUDA_Q4K_PP_MIN_WEIGHTS, set for one model, is the floor its shapes bind with.
func TestPrefillG32_ppMinKnobReachesShapes(t *testing.T) {
	prefillG32Rig(t) // skips without a device
	for v, want := range map[string]int{"0": 0, "4096": 4096, "": ppMinWeights} {
		m, err := decoder.Load("../../testdata/phi3-tiny", decoder.Options{Backend: "cuda", Quant: "int8int8", ActQuantGroup: 32,
			Knobs: &decoder.Knobs{"GOINFER_CUDA_Q4K_PP_MIN_WEIGHTS": v}})
		if err != nil {
			t.Fatalf("load phi3-tiny: %v", err)
		}
		rf, ok := m.ResidentForwardForTest().(*cudaResident)
		if !ok || !rf.prefillG32Ready {
			m.Close()
			t.Fatalf("phi3-tiny at int8int8/per-32 did not bind the per-32 shapes (resident %T)", m.ResidentForwardForTest())
		}
		if rf.ppMin != want {
			t.Errorf("knob %q: the shapes bound with floor %d, want %d", v, rf.ppMin, want)
		}
		m.Close()
	}
}

// TestPPMinWeightsFor: GOINFER_CUDA_Q4K_PP_MIN_WEIGHTS takes a whole number of weights, and anything else keeps the default.
func TestPPMinWeightsFor(t *testing.T) {
	for v, want := range map[string]int{"": ppMinWeights, "0": 0, "1048576": 1 << 20, "-1": ppMinWeights, "1e6": ppMinWeights, "big": ppMinWeights} {
		if got := ppMinWeightsFor(v); got != want {
			t.Errorf("ppMinWeightsFor(%q) = %d, want %d", v, got, want)
		}
	}
}

// TestPrefillG32_q4kShapesSpeed is a diagnostic: each q4kRows shape's time at a large model's projection shapes for M = 1 to
// 16, against M launches of decode's gemv_q4k_g32 (the floor a verify of M rows starts from), and which shape q4kRowsShape
// picks at each M. Each size runs twice: "warm" relaunches one weight, which a large L2 can hold, and "cold" gives each launch
// the next of at least g32BenchColdBytes of weight copies, as a verify walks its layers. A timed run: hold the timing lock.
//
//	GOINFER_G32_SHAPE_SPEED=1 go run ./cmd/repotool timing-lock run --label q4k-rows-shapes -- go test -count=1 -tags 'cuda goinfer_testhooks' -run '^TestPrefillG32_q4kShapesSpeed$' -v ./backend/cuda/
func TestPrefillG32_q4kShapesSpeed(t *testing.T) {
	if os.Getenv("GOINFER_G32_SHAPE_SPEED") == "" {
		t.Skip("GOINFER_G32_SHAPE_SPEED is not set")
	}
	_, rf := prefillG32Rig(t)
	launch := q4kShapeLauncher(t, rf)
	rng := rand.New(rand.NewSource(17))
	const maxM, minReps = 16, 100
	labels := "decode×M"
	for i := range q4kRowsShapes {
		labels += " | " + shapeLabel(rf, i)
	}
	t.Logf("µs a pass, best of five interleaved rounds; columns: %s | picked (q4kRowsShape)", labels)
	for _, sz := range []struct{ N, K int }{{17408, 5120}, {5120, 17408}, {6144, 5120}, {5120, 6144}, {1024, 5120}} {
		weightBytes := sz.N * sz.K / 256 * 36 * 4
		coldCopies := max(2, (g32BenchColdBytes+weightBytes-1)/weightBytes)
		err := rf.do(func() error {
			wts := make([]cudaWQ, coldCopies)
			defer func() {
				for _, w := range wts {
					rf.dev.ReleaseBuf(w.W)
				}
			}()
			for i := range wts {
				wts[i] = g32TestWeight(rf, rng, "q4k", sz.N, sz.K)
			}
			xb, aq, as := rf.tup32(g32Floats(rng, maxM*sz.K, 1)), rf.ti(maxM*sz.K/4), rf.tf(maxM*rf.actScaleLen(sz.K))
			if e := rf.launch(rf.bQuant, LaunchConfig{GridX: maxM, GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1, SharedMemBytes: 256 * 4},
				Arg(xb), gpu.ArgValue(int32(sz.K)), Arg(aq), Arg(as), gpu.ArgValue(int32(maxM))); e != nil {
				return e
			}
			dst := rf.tf(maxM * sz.N)
			// timeIt is f's mean time over passes whose launches take wts[:copies] in turn (next), after copies untimed passes.
			timeIt := func(f func(next func() cudaWQ) error, copies int) (time.Duration, error) {
				at := 0
				next := func() cudaWQ { at++; return wts[at%copies] }
				for range copies {
					if e := f(next); e != nil {
						return 0, e
					}
				}
				if e := rf.stream.Sync(); e != nil {
					return 0, e
				}
				reps := max(minReps, 2*copies)
				t0 := time.Now()
				for range reps {
					if e := f(next); e != nil {
						return 0, e
					}
				}
				e := rf.stream.Sync()
				return time.Since(t0) / time.Duration(reps), e
			}
			passes := []struct {
				name   string
				copies int
			}{{"warm", 1}, {"cold", coldCopies}}
			t.Logf("N=%d K=%d: a weight is %.1f MiB, the cold pass takes %d of them", sz.N, sz.K, float64(weightBytes)/(1<<20), coldCopies)
			for M := 1; M <= maxM; M++ {
				arms := []func(next func() cudaWQ) error{func(next func() cudaWQ) error {
					for m := range M {
						if e := rf.doG(next(), aq.At(m*sz.K), as.At(m*rf.actScaleLen(sz.K)*4), ArgNull(), dst.At(m*sz.N*4), 0); e != nil {
							return e
						}
					}
					return nil
				}}
				for i := range q4kRowsShapes {
					arms = append(arms, func(next func() cudaWQ) error { return launch(i, next(), aq, as, ArgNull(), dst, M, 0) })
				}
				// Best of five rounds per arm, warm and cold interleaved in each: a round's mean tracks whatever else the card did, the
				// minimum least.
				best := make([][]time.Duration, len(passes))
				for p := range passes {
					best[p] = make([]time.Duration, len(arms))
				}
				for range 5 {
					for p, pass := range passes {
						for i, f := range arms {
							d, e := timeIt(f, pass.copies)
							if e != nil {
								return e
							}
							if best[p][i] == 0 || d < best[p][i] {
								best[p][i] = d
							}
						}
					}
				}
				picked, _, grid := rf.q4kRowsShape(M, sz.N, sz.K)
				for p, pass := range passes {
					us := func(i int) float64 { return float64(best[p][i].Nanoseconds()) / 1e3 }
					line := fmt.Sprintf("%s N=%d K=%d M=%2d: %7.1f", pass.name, sz.N, sz.K, M, us(0))
					for i := range q4kRowsShapes {
						line += fmt.Sprintf(" | %7.1f", us(i+1))
					}
					for i, sh := range q4kRowsShapes {
						if pl, ok := shapePipeline(rf, sh.name); ok && pl == picked && (grid == 0) == (sh.grid == 0) {
							line += fmt.Sprintf(" | %s %.1f", shapeLabel(rf, i), us(i+1))
							break
						}
					}
					// One launch reads its weight once, so decode x M reads M weights: a rate above the card's memory rate says the
					// weight came from cache.
					t.Logf("%s | decode×M reads %.0f GB/s", line, float64(M*weightBytes)/float64(best[p][0].Nanoseconds()))
				}
			}
			return nil
		})
		if err != nil {
			t.Fatal(err)
		}
	}
}

// g32BenchColdBytes is how many bytes of weight copies TestPrefillG32_q4kShapesSpeed's cold pass rotates through: several times
// any L2 these kernels run beside, so a launch does not find its weight cached.
const g32BenchColdBytes = 256 << 20

// TestPrefillG32_quantizersMatchDecode: the batched per-32 quantizers bound into bRms, bQuant and bSw equal the decode ones (fRms,
// fQ, fSw at their decode launch shapes), row by row, in the int8 codes and in both halves of the scale row (the group scales and
// the group sums gemv_q4k_g32 reads). The rmsnorm runs with and without (1 + w); both glu activations run, and the SiLU glu
// also at a nonzero uOff (the up rows read from uOff on, row stride I, as decode reads u[uOff + k]). bSw's product overwrites
// its gate rows, so each arm gets a copy.
func TestPrefillG32_quantizersMatchDecode(t *testing.T) {
	_, rf := prefillG32Rig(t)
	rng := rand.New(rand.NewSource(11))
	const M = 9
	for _, K := range []int{64, 3072, 8192} {
		const uOffTest = 64
		x, w, u := g32Floats(rng, M*K, 2), g32Floats(rng, K, 1), g32Floats(rng, M*K+uOffTest, 1)
		sl := rf.actScaleLen(K)
		for _, op := range []string{"rms", "rms-addone", "quant", "glu-silu", "glu-gelu", "glu-uoff"} {
			var wq, gq []int32
			var ws, gs []float32
			err := rf.do(func() error {
				qd, sd, qb, sb := rf.ti(M*K/4), rf.tf(M*sl), rf.ti(M*K/4), rf.tf(M*sl)
				xb, wb, ub := rf.tup32(x), rf.tup32(w), rf.tup32(u)
				act, addOne, uOff := int32(1), int32(0), int32(0)
				switch op {
				case "glu-gelu":
					act = 0
				case "rms-addone":
					addOne = 1
				case "glu-uoff":
					uOff = uOffTest
				}
				scratch := rf.tf(K)
				for m := range M {
					xm, qm, sm := xb.At(m*K*4), qd.At(m*K), sd.At(m*sl*4)
					var e error
					switch op {
					case "rms", "rms-addone":
						e = rf.launch(rf.fRms, onecfg(256, (K+256)*4), Arg(xm), Arg(wb), gpu.ArgValue(int32(K)), gpu.ArgValue(float32(1e-5)), gpu.ArgValue(addOne), Arg(qm), Arg(sm))
					case "quant":
						e = rf.launch(rf.fQ, onecfg(256, 256*4), Arg(xm), gpu.ArgValue(int32(K)), Arg(qm), Arg(sm))
					default:
						e = rf.launch(rf.fSw, onecfg(glueQuantThreads, glueQuantThreads*4), Arg(xm), Arg(ub.At(m*K*4)), gpu.ArgValue(int32(0)), gpu.ArgValue(uOff),
							gpu.ArgValue(int32(K)), gpu.ArgValue(act), Arg(qm), Arg(sm), Arg(scratch))
					}
					if e != nil {
						return e
					}
				}
				var e error
				cfg := LaunchConfig{GridX: M, GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1, SharedMemBytes: 256 * 4}
				switch op {
				case "rms", "rms-addone":
					e = rf.launch(rf.bRms, LaunchConfig{GridX: M, GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1, SharedMemBytes: uint32((256 + K) * 4)},
						Arg(xb), Arg(wb), gpu.ArgValue(int32(K)), gpu.ArgValue(float32(1e-5)), gpu.ArgValue(addOne), Arg(qb), Arg(sb))
				case "quant":
					e = rf.launch(rf.bQuant, cfg, Arg(xb), gpu.ArgValue(int32(K)), Arg(qb), Arg(sb), gpu.ArgValue(int32(M)))
				default:
					gb := rf.tup32(x) // bSw writes its product over the gate rows
					e = rf.launch(rf.bSw, cfg, Arg(gb), Arg(ub), gpu.ArgValue(uOff), gpu.ArgValue(int32(K)), gpu.ArgValue(act), Arg(qb), Arg(sb), gpu.ArgValue(int32(M)))
				}
				if e != nil {
					return e
				}
				if e := rf.stream.Sync(); e != nil {
					return e
				}
				wq, gq, ws, gs = make([]int32, M*K/4), make([]int32, M*K/4), make([]float32, M*sl), make([]float32, M*sl)
				for _, d := range []error{gpu.Download(qd, wq), gpu.Download(qb, gq), gpu.Download(sd, ws), gpu.Download(sb, gs)} {
					if d != nil {
						return d
					}
				}
				return nil
			})
			if err != nil {
				t.Fatalf("%s K=%d: %v", op, K, err)
			}
			for i := range wq {
				if wq[i] != gq[i] {
					t.Fatalf("%s K=%d: code word %d (row %d) decode %#x, batched %#x", op, K, i, i/(K/4), wq[i], gq[i])
				}
			}
			if i := sameBits32(ws, gs); i >= 0 {
				t.Fatalf("%s K=%d: scale %d (row %d, slot %d of %d) decode %v, batched %v", op, K, i, i/sl, i%sl, sl, ws[i], gs[i])
			}
		}
	}
}

// TestPrefillG32_tinyPassMatchesSequential: a per-32 load is admitted to the batched prefill (PrefillPath reads batched), and its
// pass is bit-identical to the sequential path it replaces: PrefillLast's logits equal the last Forward of a per-token loop, and
// four greedy decode steps after each (which read the KV the prefill wrote) equal each other, and HiddenLast equals the per-32
// dequant of the hidden state decode quantized for its head, at prompt lengths inside one MT tile, across tiles and across
// several passes (GOINFER_PREFILL_CHUNK 16).
func TestPrefillG32_tinyPassMatchesSequential(t *testing.T) {
	m, rf := prefillG32Rig(t)
	if ok, why := rf.PrefillPath(); !ok || !strings.HasPrefix(why, "batched") {
		t.Fatalf("PrefillPath on a per-32 load: %v, %q; want batched", ok, why)
	}
	_, _, _, _, _, _, vocab := m.Dims()
	embs := make([][]float32, 300)
	for i := range embs {
		embs[i] = slices.Clone(m.EmbedResidentForTest((i*37 + 11) % vocab))
	}
	argmax := func(l []float32) int {
		b := 0
		for i, v := range l {
			if v > l[b] {
				b = i
			}
		}
		return b
	}
	// Forward's logits slice is reused by the next call, so every step is copied.
	tail := func(seed []float32, n int) [][]float32 {
		out := [][]float32{slices.Clone(seed)}
		for s := range 4 {
			l, e := rf.Forward(m.EmbedResidentForTest(argmax(out[len(out)-1])), n+s)
			if e != nil {
				t.Fatalf("decode step %d: %v", s, e)
			}
			out = append(out, slices.Clone(l))
		}
		return out
	}
	for _, chunk := range []string{"", "16"} {
		if chunk != "" {
			defer decoder.SetKnobForTest(m, "GOINFER_PREFILL_CHUNK", chunk)()
		}
		for _, n := range []int{1, 5, 8, 9, 33, 70, 300} {
			rf.Reset()
			for i := 0; i < n-1; i++ {
				if e := rf.ForwardNoLogits(embs[i], i); e != nil {
					t.Fatalf("n=%d seq pos %d: %v", n, i, e)
				}
			}
			s, e := rf.Forward(embs[n-1], n-1)
			if e != nil {
				t.Fatalf("n=%d seq last: %v", n, e)
			}
			// The last Forward's final norm left the quantized hidden state in r.aq/r.aSc: HiddenLast must return its per-32 dequant.
			hq, hs := make([]int8, rf.hidden), make([]float32, rf.actScaleLen(rf.hidden))
			if e := rf.do(func() error {
				if e := gpu.Download(rf.aq, hq); e != nil {
					return e
				}
				return gpu.Download(rf.aSc, hs)
			}); e != nil {
				t.Fatal(e)
			}
			wantH := make([]float32, rf.hidden)
			for i := range wantH {
				wantH[i] = float32(hq[i]) * hs[i/32]
			}
			seq := tail(s, n)
			rf.Reset()
			b, e := rf.PrefillLast(context.Background(), embs[:n], 0)
			if e != nil {
				t.Fatalf("n=%d chunk=%q PrefillLast: %v", n, chunk, e)
			}
			bat := tail(b, n)
			for step := range seq {
				if i := sameBits32(seq[step], bat[step]); i >= 0 {
					t.Fatalf("n=%d chunk=%q step %d: logit %d sequential %v, batched %v", n, chunk, step, i, seq[step][i], bat[step][i])
				}
			}
			rf.Reset()
			h, e := rf.HiddenLast(context.Background(), embs[:n], 0)
			if e != nil {
				t.Fatalf("n=%d chunk=%q HiddenLast: %v", n, chunk, e)
			}
			if i := sameBits32(wantH, h); i >= 0 {
				t.Fatalf("n=%d chunk=%q HiddenLast[%d] = %v, the decode's quantized hidden dequantizes to %v", n, chunk, i, h[i], wantH[i])
			}
		}
	}
}

// op6cLoad loads OP6-C's registered model (docs/measurements/op6c-q4k-prefill-2026-11-23/README.md) at its default CUDA load,
// --quant q4k with serve's f16 KV, and the first n prompts of prefill-gate set A at k tokens. GOINFER_OP6C_MODEL overrides the
// path (a Qwen2.5 q4_k_m checks the lane on a second family; the registered cells are Phi-3's).
func op6cLoad(t *testing.T, k, n int) (*decoder.Model, *cudaResident, [][]int, string) {
	t.Helper()
	testgate.RequireHeavy(t)
	path := os.Getenv("GOINFER_OP6C_MODEL")
	if path == "" {
		path = modelPath("phi3-mini-4k-gguf/Phi-3-mini-4k-instruct-q4.gguf")
	}
	if _, err := os.Stat(path); err != nil {
		t.Skipf("no model at %s", path)
	}
	was := kvF16Auto.Swap(true) // serve's auto KV (f16 for phi3), not the suite's f32
	t.Cleanup(func() { kvF16Auto.Store(was) })
	m, err := decoder.Load(path, decoder.Options{Backend: "cuda", Quant: "q4k", ResidentContext: k + 64})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	t.Cleanup(func() { m.Close() })
	rf, ok := m.ResidentForwardForTest().(*cudaResident)
	if !ok || !rf.actG32 {
		t.Fatalf("%s at q4k is not a per-32 CUDA resident", path)
	}
	if ok, why := rf.PrefillPath(); !ok {
		t.Fatalf("PrefillPath: %s", why)
	}
	tk, err := tokenizer.LoadGGUF(path)
	if err != nil {
		t.Fatalf("tokenizer: %v", err)
	}
	var prompts [][]int
	for _, f := range decoder.PrefillGatePromptSetFor("a")[:n] {
		prompts = append(prompts, decoder.PrefillGateProseIDsForTest(t, tk, f, k)[:k])
	}
	return m, rf, prompts, path
}

// op6cSeq is the sequential arm: one decode forward per prompt token, the route main takes for this load. It returns the seed logits.
func op6cSeq(t *testing.T, rf *cudaResident, embs [][]float32) []float32 {
	t.Helper()
	rf.Reset()
	for i := 0; i < len(embs)-1; i++ {
		if e := rf.ForwardNoLogits(embs[i], i); e != nil {
			t.Fatalf("sequential pos %d: %v", i, e)
		}
	}
	l, e := rf.Forward(embs[len(embs)-1], len(embs)-1)
	if e != nil {
		t.Fatalf("sequential last: %v", e)
	}
	return slices.Clone(l)
}

// op6cBatched is the batched arm: PrefillLast, which must run the pass (the load's PrefillPath reads batched).
func op6cBatched(t *testing.T, rf *cudaResident, embs [][]float32) []float32 {
	t.Helper()
	rf.Reset()
	l, e := rf.PrefillLast(context.Background(), embs, 0)
	if e != nil {
		t.Fatalf("PrefillLast: %v", e)
	}
	return l
}

// TestOP6C_q4kPassBitIdentity is OP6-C's gate 2: on Phi-3 mini at q4k, set A's first three prompts at K = 128 and 3,900, the
// batched arm's seed logits and 16 greedy decode steps (each step's full logits, reading the KV the prefill wrote) against the
// sequential arm's. PASS is every value bit-equal.
//
//	GOINFER_HEAVY_TESTS=1 go test -tags 'cuda goinfer_testhooks' -run TestOP6C_q4kPassBitIdentity -v -timeout 30m .
func TestOP6C_q4kPassBitIdentity(t *testing.T) {
	ks := []int{128, 3900}
	m, rf, prompts, path := op6cLoad(t, ks[len(ks)-1], 3)
	t0 := time.Now()
	argmax := func(l []float32) int {
		b := 0
		for i, v := range l {
			if v > l[b] {
				b = i
			}
		}
		return b
	}
	steps := func(seed []float32, K int) [][]float32 {
		out := [][]float32{slices.Clone(seed)}
		for s := range 16 {
			l, e := rf.Forward(m.EmbedResidentForTest(argmax(out[len(out)-1])), K+s)
			if e != nil {
				t.Fatalf("decode step %d: %v", s, e)
			}
			out = append(out, slices.Clone(l))
		}
		return out
	}
	values, fails := 0, 0
	for _, K := range ks {
		for pi, ids := range prompts {
			embs := make([][]float32, K)
			for i, id := range ids[:K] {
				embs[i] = m.EmbedResidentForTest(id)
			}
			fmt.Fprintf(os.Stderr, "[op6c gate2] K=%d prompt %d/%d: sequential arm (elapsed %s)\n", K, pi+1, len(prompts), time.Since(t0).Round(time.Second))
			a := steps(op6cSeq(t, rf, embs), K)
			fmt.Fprintf(os.Stderr, "[op6c gate2] K=%d prompt %d/%d: batched arm (elapsed %s)\n", K, pi+1, len(prompts), time.Since(t0).Round(time.Second))
			b := steps(op6cBatched(t, rf, embs), K)
			for s := range a {
				values += len(a[s])
				if i := sameBits32(a[s], b[s]); i >= 0 {
					fails++
					t.Errorf("K=%d prompt %d step %d: logit %d sequential %v, batched %v (argmax %d vs %d)", K, pi, s, i, a[s][i], b[s][i], argmax(a[s]), argmax(b[s]))
				}
			}
			fmt.Fprintf(os.Stderr, "OP6C_IDENTITY model=%s K=%d prompt=%d steps=%d differing_steps_so_far=%d\n", filepath.Base(path), K, pi, len(a), fails)
		}
	}
	t.Logf("OP6C gate 2: %d logits compared over %d prompts x %v depths x 17 rows; %d rows differ (elapsed %s)", values, len(prompts), ks, fails, time.Since(t0).Round(time.Second))
}

// op6cHostOK is the void rule's reading at a cell's start (docs/measurements/noise-registry.md §8): the 1-minute load average
// and MemAvailable. A cell is void when the load is above half nobara's 16 cores or available memory is under the load's fit
// need plus 2 GB; the fit need is taken as the checkpoint's size, all a resident Phi-3 maps on the host.
func op6cHostOK(needBytes int64) (load float64, availMB int64, ok bool) {
	if b, err := os.ReadFile("/proc/loadavg"); err == nil {
		fmt.Sscanf(string(b), "%f", &load)
	}
	if b, err := os.ReadFile("/proc/meminfo"); err == nil {
		for ln := range strings.SplitSeq(string(b), "\n") {
			if strings.HasPrefix(ln, "MemAvailable:") {
				var kb int64
				fmt.Sscanf(strings.TrimPrefix(ln, "MemAvailable:"), "%d", &kb)
				availMB = kb / 1024
			}
		}
	}
	return load, availMB, load <= 8.0 && availMB*(1<<20) >= needBytes+2<<30
}

// TestOP6C_q4kPassSpeed is OP6-C's gate 3, an instrument: it logs every cell and pair, the median and the pairs above 1, and
// asserts nothing about speed; the registration's ADOPT / KILL rule grades the log. It times the sequential arm (A) against the
// batched arm (B) on one load, P = 128 and 3,900 from position 0 on set A's first prompt: per P one untimed call of each arm, then
// 10 pairs alternating A B / B A (5 A B B A blocks). A cell started under heavy load is void and its pair re-run in order, at most
// 4 a P. The metric is the median per-pair A / B. Run under the exclusive timing lock.
//
//	GOINFER_HEAVY_TESTS=1 go run ./cmd/repotool timing-lock run --label op6c-gate3 -- go test -tags 'cuda goinfer_testhooks' -run TestOP6C_q4kPassSpeed -v -timeout 40m ./backend/cuda/
func TestOP6C_q4kPassSpeed(t *testing.T) {
	ps := []int{128, 3900}
	m, rf, prompts, path := op6cLoad(t, ps[len(ps)-1], 1)
	fi, _ := os.Stat(path)
	need := fi.Size()
	t.Logf("OP6C pass scratch at %d rows: %.1f MiB; prefill path: %s", rf.prefillPassRows(), float64(rf.PrefillScratchBytes(rf.prefillPassRows()))/(1<<20),
		func() string { _, w := rf.PrefillPath(); return w }())
	t0 := time.Now()
	ratios := map[int][]float64{}
	for _, P := range ps {
		embs := make([][]float32, P)
		for i, id := range prompts[0][:P] {
			embs[i] = m.EmbedResidentForTest(id)
		}
		arm := func(name string) (time.Duration, bool) {
			load, avail, ok := op6cHostOK(need)
			s := time.Now()
			if name == "A" {
				op6cSeq(t, rf, embs)
			} else {
				op6cBatched(t, rf, embs)
			}
			d := time.Since(s)
			fmt.Fprintf(os.Stderr, "OP6C_CELL P=%d arm=%s ms=%.1f load1=%.2f availMB=%d void=%v (elapsed %s)\n", P, name, float64(d.Microseconds())/1e3, load, avail, !ok, time.Since(t0).Round(time.Second))
			return d, ok
		}
		arm("A")
		arm("B")
		voids := 0
		for i := 0; i < 10; {
			order := []string{"A", "B"}
			if i%2 == 1 {
				order = []string{"B", "A"}
			}
			d := map[string]time.Duration{}
			good := true
			for _, a := range order {
				var ok bool
				d[a], ok = arm(a)
				good = good && ok
			}
			if !good {
				voids++
				fmt.Fprintf(os.Stderr, "OP6C_VOID P=%d pair=%d (re-run %d of 4)\n", P, i, voids)
				if voids > 4 {
					t.Fatalf("P=%d: more than 4 void pairs; the registration repeats the run", P)
				}
				continue
			}
			r := float64(d["A"]) / float64(d["B"])
			ratios[P] = append(ratios[P], r)
			fmt.Fprintf(os.Stderr, "OP6C_PAIR P=%d pair=%d order=%s A_ms=%.1f B_ms=%.1f ratio=%.3f\n", P, i, strings.Join(order, ""), float64(d["A"].Microseconds())/1e3, float64(d["B"].Microseconds())/1e3, r)
			i++
		}
	}
	for _, P := range ps {
		r := slices.Clone(ratios[P])
		slices.Sort(r)
		above := 0
		for _, v := range r {
			if v > 1 {
				above++
			}
		}
		med := (r[(len(r)-1)/2] + r[len(r)/2]) / 2
		t.Logf("OP6C_SUMMARY P=%d pairs=%d median_A_over_B=%.3f pairs_above_1=%d ratios=%v", P, len(r), med, above, ratios[P])
	}
}

// TestQ4KTC80_closeToRowsAndFaster: gemm_q4k_tc80 against the exact rows GEMV (gemv_q4k_g32_rows) on the same q4k weights and
// per-32 activations. Each 32-group's dot is exact on both; only the fp32 folding order differs, so every output must sit within
// a tight relative bound of the rows kernel's. Then both are timed at a 27B's shapes, at the pass widths a prefill runs.
func TestQ4KTC80_closeToRowsAndFaster(t *testing.T) {
	_, rf := prefillG32Rig(t)
	launch := q4kShapeLauncher(t, rf)
	var tc [3]Pipeline
	if err := rf.do(func() error {
		mod, e := rf.dev.CompileLibrary(gemmQ4KTC80PTX)
		if e != nil {
			return e
		}
		for i, name := range []string{"gemm_q4k_tc80_bm16", "gemm_q4k_tc80_bm32", "gemm_q4k_tc80_bm64"} {
			if tc[i], e = rf.dev.NewComputePipeline(mod, name); e != nil {
				return fmt.Errorf("%s: %w", name, e)
			}
		}
		return nil
	}); err != nil {
		t.Skipf("gemm_q4k_tc80 does not load here (an sm_80+ module): %v", err)
	}
	tcLaunch := func(i int, wt cudaWQ, aq, as, dst Buffer, M int) error {
		bm := 16 << i
		cfg := LaunchConfig{GridX: uint32((wt.N + 63) / 64), GridY: uint32((M + bm - 1) / bm), GridZ: 1, BlockX: 128, BlockY: 1, BlockZ: 1}
		return rf.launch(tc[i], cfg, Arg(wt.W), Arg(aq), Arg(as), ArgNull(), gpu.ArgValue(int32(wt.N)), gpu.ArgValue(int32(wt.K/256)),
			gpu.ArgValue(int32(M)), Arg(dst), gpu.ArgValue(int32(0)))
	}
	rowsShape := slices.IndexFunc(q4kRowsShapes, func(s struct {
		name       string
		R, T, grid int
	}) bool {
		return s.name == "gemv_q4k_g32_rows"
	})
	rng := rand.New(rand.NewSource(23))
	speed := os.Getenv("GOINFER_G32_SHAPE_SPEED") != ""
	sizes := []struct{ N, K int }{{200, 512}, {1000, 1280}}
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
			want, got := rf.tf(maxM*sz.N), rf.tf(maxM*sz.N)
			for _, M := range []int{1, 2, 7, 16, 33, 64, 200, 256} {
				if e := launch(rowsShape, wt, aq, as, ArgNull(), want, M, 0); e != nil {
					return e
				}
				if e := rf.stream.Sync(); e != nil { // a download does not wait for the stream
					return e
				}
				w := make([]float32, M*sz.N)
				if e := gpu.Download(want, w); e != nil {
					return e
				}
				for i := range tc {
					if e := tcLaunch(i, wt, aq, as, got, M); e != nil {
						return e
					}
					if e := rf.stream.Sync(); e != nil {
						return e
					}
					g := make([]float32, M*sz.N)
					if e := gpu.Download(got, g); e != nil {
						return e
					}
					var worst, scale float64
					for k := range w {
						scale = max(scale, math.Abs(float64(w[k])))
						worst = max(worst, math.Abs(float64(g[k]-w[k])))
					}
					if c := cosine64(w, g); c < 0.999999 || worst > 1e-4*scale {
						diag := ""
						for m := range min(M, 8) {
							diag += fmt.Sprintf(" t%d:%.4f", m, cosine64(w[m*sz.N:(m+1)*sz.N], g[m*sz.N:(m+1)*sz.N]))
						}
						bad := map[int]int{} // wrong outputs by weight row mod 16
						for m := range M {
							for n := range sz.N {
								if d := math.Abs(float64(g[m*sz.N+n] - w[m*sz.N+n])); d > 1e-3*scale {
									bad[n%16]++
								}
							}
						}
						return fmt.Errorf("N=%d K=%d M=%d bm%d: cosine %.9f, worst |diff| %.3g against max |out| %.3g; per token%s; bad by row%%16 %v",
							sz.N, sz.K, M, 16<<i, c, worst, scale, diag, bad)
					}
				}
			}
			t.Logf("N=%d K=%d: every tile within rounding of the rows GEMV at M = 1..256", sz.N, sz.K)
			if !speed || sz.N < 4096 {
				return nil
			}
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
			for _, M := range []int{16, 32, 64, 128, 256} {
				reps := max(4, 1600/M)
				best := make([]time.Duration, 4)
				for range 5 {
					arms := []func() error{func() error { return launch(rowsShape, wt, aq, as, ArgNull(), want, M, 0) }}
					for i := range tc {
						arms = append(arms, func() error { return tcLaunch(i, wt, aq, as, got, M) })
					}
					for i, f := range arms {
						d, e := timeIt(f, reps)
						if e != nil {
							return e
						}
						if best[i] == 0 || d < best[i] {
							best[i] = d
						}
					}
				}
				t.Logf("N=%d K=%d M=%3d: rows r4m8 %7.1f µs | tc80 bm16 %7.1f bm32 %7.1f bm64 %7.1f", sz.N, sz.K, M,
					float64(best[0].Nanoseconds())/1e3, float64(best[1].Nanoseconds())/1e3, float64(best[2].Nanoseconds())/1e3, float64(best[3].Nanoseconds())/1e3)
			}
			return nil
		})
		if err != nil {
			t.Fatal(err)
		}
	}
}

// TestG32Levers_takeOnlyOrdinaryPrefill: each per-32 fast lever, GOINFER_CUDA_Q4K_TC (the q4k GEMM on the tensor cores) and
// GOINFER_CUDA_G32_FAST_ATTN (the fused prefill attention), takes an ordinary prompt's prefill, with logits within rounding of the
// exact pass's, and never a decode-identical pass: HiddenLast and PrefillLastN (a speculative verify's every-row tail) take none
// of its launches and stay bit for bit what the knob-off load gives. At the default KV and at int8, the cache production serves.
// GOINFER_Q4K_TEST_MODEL names a q4k GGUF (a Qwen3.5 hybrid, or any per-32 model).
func TestG32Levers_takeOnlyOrdinaryPrefill(t *testing.T) {
	requireCUDADevice(t)
	path := os.Getenv("GOINFER_Q4K_TEST_MODEL")
	if path == "" {
		t.Skip("GOINFER_Q4K_TEST_MODEL is not set")
	}
	levers := []struct {
		knob     string
		launches func(r *cudaResident) int
		bound    func(r *cudaResident) bool
	}{
		{"GOINFER_CUDA_Q4K_TC", func(r *cudaResident) int { return r.q4kTCLaunches + r.w8TCLaunches + r.iq3sTCLaunches }, func(r *cudaResident) bool { return r.bQ4KTC64 != (Pipeline{}) }},
		{"GOINFER_CUDA_G32_FAST_ATTN", func(r *cudaResident) int { return r.fastAttnLaunches },
			func(r *cudaResident) bool { return r.g32Attn && r.attnSKBound() }},
	}
	for _, lv := range levers {
		for _, kv := range []string{"", "i8"} {
			t.Run(lv.knob+"/kv="+kv, func(t *testing.T) {
				load := func(on string) (*decoder.Model, *cudaResident) {
					t.Helper()
					knobs := decoder.Knobs{lv.knob: on}
					m, err := decoder.Load(path, decoder.Options{Backend: "cuda", Quant: "q4k", KVPrecision: kv, ResidentContext: 1024, DirectLoad: true, Knobs: &knobs})
					if err != nil {
						t.Fatal(err)
					}
					t.Cleanup(func() { m.Close() })
					r, ok := m.ResidentForwardForTest().(*cudaResident)
					if !ok || !r.actG32 {
						t.Fatalf("not a per-32 CUDA resident: %s", m.ResidentDecline())
					}
					return m, r
				}
				mOff, rOff := load("")
				_, rOn := load("1")
				if !lv.bound(rOn) {
					t.Skip("the lever's kernels did not load on this device")
				}
				if rOff.FastPrefillFloor() != 0 || rOn.FastPrefillFloor() != 1 {
					t.Errorf("FastPrefillFloor off %d, on %d: want 0 and 1 (fast from the first token)", rOff.FastPrefillFloor(), rOn.FastPrefillFloor())
				}
				_, _, _, _, _, _, vocab := mOff.Dims()
				embs := make([][]float32, 300)
				for i := range embs {
					embs[i] = mOff.EmbedResidentForTest(3 + (i*131+7)%(vocab-3))
				}
				ctx := context.Background()
				rOff.Reset()
				want, err := rOff.PrefillLast(ctx, embs, 0)
				if err != nil {
					t.Fatal(err)
				}
				rOn.Reset()
				before := lv.launches(rOn)
				got, err := rOn.PrefillLast(ctx, embs, 0)
				if err != nil {
					t.Fatal(err)
				}
				if lv.launches(rOn) == before {
					t.Fatal("an ordinary prefill with the knob on took none of the lever's launches")
				}
				c := cosine64(want, got)
				t.Logf("ordinary prefill, %d rows: %d launches, last-row logits cosine %.7f against the exact pass, argmax %d / %d",
					len(embs), lv.launches(rOn)-before, c, argmaxF32(want), argmaxF32(got))
				if c < 0.999 {
					t.Errorf("logits cosine %.7f against the exact pass, want >= 0.999", c)
				}
				exact := func(name string, run func(r *cudaResident) ([]float32, error)) {
					rOff.Reset()
					w, err := run(rOff)
					if err != nil {
						t.Fatalf("%s off: %v", name, err)
					}
					rOn.Reset()
					before := lv.launches(rOn)
					g, err := run(rOn)
					if err != nil {
						t.Fatalf("%s on: %v", name, err)
					}
					if n := lv.launches(rOn) - before; n != 0 {
						t.Errorf("%s took %d of the lever's launches: a decode-identical pass", name, n)
					}
					if !slices.Equal(w, g) {
						t.Errorf("%s differs with the knob on: it must stay bit for bit the exact pass", name)
					}
				}
				exact("HiddenLast", func(r *cudaResident) ([]float32, error) { return r.HiddenLast(ctx, embs, 0) })
				exact("PrefillLastN", func(r *cudaResident) ([]float32, error) {
					rows, err := r.PrefillLastN(embs[:200], 0)
					if err != nil {
						return nil, err
					}
					return slices.Concat(rows...), nil
				})
			})
		}
	}
}

// TestW8G32TC80_closeToRowsAndFaster: gemm_w8a8_g32_tc80, through bGemvRowsG32's own dispatch, against the rows GEMV
// (gemv_w8a8_g32_rows) on the same per-32 int8 weights and activations: every output within rounding (only the fp32 folding
// differs: per group against per four elements), K a multiple of the 256-element pass or not; and gemm_iq3s_tc80 the same way
// against gemv_iq3s_g32_rows on IQ3_S blocks. Under GOINFER_G32_SHAPE_SPEED, each pair is timed at a 27B's shapes.
func TestW8G32TC80_closeToRowsAndFaster(t *testing.T) {
	_, rf := prefillG32Rig(t)
	rf.q4kTC = true
	if err := rf.do(func() error { rf.bindQ4KTC(); return nil }); err != nil {
		t.Fatal(err)
	}
	if rf.bW8TC64 == (Pipeline{}) || rf.bIQ3STC64 == (Pipeline{}) {
		t.Skip("gemm_w8a8_g32_tc80 / gemm_iq3s_tc80 do not load here (an sm_80+ module)")
	}
	defer func() { rf.q4kTCPass = false }()
	run := func(tc bool, wt cudaWQ, aq, as, dst Buffer, M int) error {
		rf.q4kTCPass = tc
		return rf.bGemvRowsG32(wt, aq, as, ArgNull(), dst, M, 0)
	}
	rng := rand.New(rand.NewSource(29))
	speed := os.Getenv("GOINFER_G32_SHAPE_SPEED") != ""
	sizes := []struct{ N, K int }{{200, 512}, {1000, 1056}}
	if speed {
		sizes = append(sizes, struct{ N, K int }{17408, 5120}, struct{ N, K int }{5120, 17408}, struct{ N, K int }{6144, 5120})
	}
	// The int8 weights' GEMM and the IQ3_S blocks' (whose K is whole 256-element blocks), each against its own rows GEMV.
	launches := map[string]*int{"int8": &rf.w8TCLaunches, "iq3s": &rf.iq3sTCLaunches}
	for _, kind := range []string{"int8", "iq3s"} {
		for _, sz := range sizes {
			if kind == "iq3s" {
				sz.K -= sz.K % 256
			}
			err := rf.do(func() error {
				const maxM = 256
				wt := g32TestWeight(rf, rng, kind, sz.N, sz.K)
				xb, aq, as := rf.tup32(g32Floats(rng, maxM*sz.K, 1)), rf.ti(maxM*sz.K/4), rf.tf(maxM*rf.actScaleLen(sz.K))
				if e := rf.launch(rf.bQuant, LaunchConfig{GridX: maxM, GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1, SharedMemBytes: 256 * 4},
					Arg(xb), gpu.ArgValue(int32(sz.K)), Arg(aq), Arg(as), gpu.ArgValue(int32(maxM))); e != nil {
					return e
				}
				want, got := rf.tf(maxM*sz.N), rf.tf(maxM*sz.N)
				for _, M := range []int{1, 7, 16, 33, 64, 200, 256} {
					if e := run(false, wt, aq, as, want, M); e != nil {
						return e
					}
					before := *launches[kind]
					if e := run(true, wt, aq, as, got, M); e != nil {
						return e
					}
					if *launches[kind] == before {
						return fmt.Errorf("M=%d: the dispatch took no tensor-core launch", M)
					}
					if e := rf.stream.Sync(); e != nil { // a download does not wait for the stream
						return e
					}
					w, g := make([]float32, M*sz.N), make([]float32, M*sz.N)
					if e := gpu.Download(want, w); e != nil {
						return e
					}
					if e := gpu.Download(got, g); e != nil {
						return e
					}
					var worst, scale float64
					for k := range w {
						scale = max(scale, math.Abs(float64(w[k])))
						worst = max(worst, math.Abs(float64(g[k]-w[k])))
					}
					if c := cosine64(w, g); c < 0.999999 || worst > 1e-4*scale {
						return fmt.Errorf("%s N=%d K=%d M=%d: cosine %.9f, worst |diff| %.3g against max |out| %.3g", kind, sz.N, sz.K, M, c, worst, scale)
					}
				}
				t.Logf("%s N=%d K=%d: within rounding of the rows GEMV at M = 1..256", kind, sz.N, sz.K)
				if !speed || sz.N < 4096 {
					return nil
				}
				for _, M := range []int{16, 64, 256} {
					best := [2]time.Duration{}
					for range 5 {
						for i, tc := range []bool{false, true} {
							if e := run(tc, wt, aq, as, got, M); e != nil {
								return e
							}
							if e := rf.stream.Sync(); e != nil {
								return e
							}
							reps := max(4, 1600/M)
							t0 := time.Now()
							for range reps {
								if e := run(tc, wt, aq, as, got, M); e != nil {
									return e
								}
							}
							if e := rf.stream.Sync(); e != nil {
								return e
							}
							if d := time.Since(t0) / time.Duration(reps); best[i] == 0 || d < best[i] {
								best[i] = d
							}
						}
					}
					t.Logf("%s N=%d K=%d M=%3d: rows %7.1f µs | tensor cores %7.1f µs", kind, sz.N, sz.K, M,
						float64(best[0].Nanoseconds())/1e3, float64(best[1].Nanoseconds())/1e3)
				}
				return nil
			})
			if err != nil {
				t.Fatal(err)
			}
		}
	}
}

// iq3sPlanesRef lays out IQ3_S blocks (T = len(raw)/110) as iq3sPlanes does, written independently of streamKQuant: qs, qh,
// signs, scales, d, each over the whole weight. cuda/kernels' kso1c_kernels_test.go keeps the same layout.
func iq3sPlanesRef(raw []byte) []uint8 {
	T := len(raw) / 110
	out := make([]uint8, T*110)
	for g := range T {
		b := raw[g*110 : (g+1)*110]
		copy(out[g*64:], b[2:66])
		copy(out[T*64+g*8:], b[66:74])
		copy(out[T*72+g*32:], b[74:106])
		copy(out[T*104+g*4:], b[106:110])
		copy(out[T*108+g*2:], b[0:2])
	}
	return out
}

// streamKQuant's device bytes for a native Q6_K and IQ3_S weight are kso1cPlanes' and iq3sPlanesRef's for the same file rows,
// byte for byte, with a stage small enough that the rows land in several staging blocks (and a last, partial one).
func TestKQuantPlanes_streamLayout(t *testing.T) {
	_, rf := prefillG32Rig(t)
	testgate.SetForTest(t, &stagePackWords, 4096)
	rng := rand.New(rand.NewSource(62))
	for _, c := range []struct {
		kind string
		bb   int
		ref  func([]byte) []uint8
	}{{"q6k", 210, kso1cPlanes}, {"iq3s", 110, iq3sPlanesRef}} {
		const N, nSB = 301, 5
		raw := make([]byte, N*nSB*c.bb)
		rng.Read(raw)
		rb := nSB * c.bb
		if kquantStageRows(rb) >= N {
			t.Fatalf("%s: %d rows a stage, want several stages for %d rows", c.kind, kquantStageRows(rb), N)
		}
		got := make([]uint8, len(raw))
		err := rf.do(func() error {
			defer rf.onLine(mem.LineTest)()
			w := rf.streamKQuant(hostW{kind: c.kind, N: N, K: 256 * nSB, row: func(r int) []byte { return raw[r*rb : (r+1)*rb] }, nBytes: len(raw)})
			if rf.setupErr != nil {
				return rf.setupErr
			}
			if e := rf.stream.Sync(); e != nil {
				return e
			}
			return gpu.Download(w.W, got)
		})
		if err != nil {
			t.Fatal(err)
		}
		if want := c.ref(raw); !slices.Equal(got, want) {
			i := 0
			for i < len(got) && got[i] == want[i] {
				i++
			}
			t.Errorf("%s: device bytes differ from the plane layout from byte %d of %d", c.kind, i, len(got))
		}
	}
}

// TestQ4KTC80v2_matchesV1: gemm_q4k_tc80v2 (cp.async double-buffered half-block stages, packed nibbles split in registers) runs
// gemm_q4k_tc80's fold in its order, so every output equals gemm_q4k_tc80's to the bit, at each token tile, ragged N and M, with
// and without a bias, writing and accumulating. With GOINFER_G32_SHAPE_SPEED set it times both at a 27B's shapes.
func TestQ4KTC80v2_matchesV1(t *testing.T) {
	_, rf := prefillG32Rig(t)
	// v1's three tiles, then each later kernel with the v1 tile it must equal (ref).
	kernels := []struct {
		name    string
		bm, ref int
	}{
		{"gemm_q4k_tc80_bm16", 16, 0}, {"gemm_q4k_tc80_bm32", 32, 1}, {"gemm_q4k_tc80_bm64", 64, 2},
		{"gemm_q4k_tc80v2_bm16", 16, 0}, {"gemm_q4k_tc80v2_bm32", 32, 1}, {"gemm_q4k_tc80v2_bm64", 64, 2},
		{"gemm_q4k_tc80v5_bm64", 64, 2}, {"gemm_q4k_tc80v5_bm64b2", 64, 2}, {"gemm_q4k_tc80v5_bm32", 32, 1},
	}
	names := make([]string, len(kernels))
	for i, k := range kernels {
		names[i] = k.name
	}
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
			regs, _ := rawFunc(pl[i]).Attribute(gc.FuncAttrNumRegs)
			local, _ := rawFunc(pl[i]).Attribute(gc.FuncAttrLocalSizeBytes)
			shared, _ := rawFunc(pl[i]).Attribute(gc.FuncAttrSharedSizeBytes)
			t.Logf("%-24s %3d registers, %d bytes local, %d bytes shared", n, regs, local, shared)
		}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	launch := func(i int, wt cudaWQ, aq, as Buffer, bias KernelArg, dst Buffer, M int, accum int32) error {
		bm := kernels[i].bm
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
						for v := 3; v < len(kernels); v++ {
							outs := [2][]float32{}
							for k, i := range []int{kernels[v].ref, v} {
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
								t.Errorf("%s N=%d K=%d M=%d bias=%v accum=%d: element (m=%d, n=%d) v1 %v, it %v",
									names[v], sz.N, sz.K, M, withBias, accum, j/sz.N, j%sz.N, outs[0][j], outs[1][j])
							}
							cases++
						}
					}
				}
			}
			t.Logf("N=%d K=%d: each later kernel equals v1 to the bit in %d cases", sz.N, sz.K, cases)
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

// TestDeltaRuleSmem_matchesDeltaRule: delta_rule_smem (state rows staged through shared memory) and delta_rule_smem4 (the same, its
// copies float4) run delta_rule's FMA chains per row unchanged, so the updated state and the output are bit-identical to delta_rule's,
// at a 27B's 48x128x128, Qwen4-35B-A3B's 32x128x128 and at small shapes, for each rows-a-block. With GOINFER_G32_SHAPE_SPEED set it times both at the 27B's shape.
func TestDeltaRuleSmem_matchesDeltaRule(t *testing.T) {
	_, rf := prefillG32Rig(t)
	var old, smem, smem4 Pipeline
	if err := rf.do(func() error {
		mod, e := rf.dev.CompileLibrary(deltaNetPTX)
		if e != nil {
			return e
		}
		if old, e = rf.dev.NewComputePipeline(mod, "delta_rule"); e != nil {
			return e
		}
		if smem, e = rf.dev.NewComputePipeline(mod, "delta_rule_smem"); e != nil {
			return e
		}
		smem4, e = rf.dev.NewComputePipeline(mod, "delta_rule_smem4")
		return e
	}); err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewSource(53))
	// A 27B's 48x128x128, Qwen4-35B-A3B's 32x128x128 (16 key heads), and small shapes.
	for _, sh := range []struct{ nv, nk, hk, hv int }{{48, 16, 128, 128}, {32, 16, 128, 128}, {4, 2, 64, 64}, {6, 6, 32, 128}} {
		err := rf.do(func() error {
			rep := sh.nv / sh.nk
			keyDim, valueDim := sh.nk*sh.hk, sh.nv*sh.hv
			oldCfg := dnetParamsOf(4, sh.hk, sh.hv, sh.nk, sh.nv).ruleCfg()
			vBase := 2 * keyDim
			unit := func(n int) []float32 {
				f := make([]float32, n)
				for i := range f {
					f[i] = float32(rng.NormFloat64()) / float32(math.Sqrt(float64(sh.hk)))
				}
				return f
			}
			qn, kn := rf.tup32(unit(keyDim)), rf.tup32(unit(keyDim))
			conv := make([]float32, vBase+valueDim)
			copy(conv[vBase:], g32Floats(rng, valueDim, 1))
			cv := rf.tup32(conv)
			hp := make([]float32, 2*sh.nv)
			for h := 0; h < sh.nv; h++ {
				hp[2*h], hp[2*h+1] = float32(rng.Float64()), float32(0.5+0.5*rng.Float64())
			}
			headP := rf.tup32(hp)
			st0 := g32Floats(rng, valueDim*sh.hk, 0.1)
			args := func(state, y Buffer) []KernelArg {
				return []KernelArg{Arg(qn), Arg(kn), Arg(cv), Arg(headP), Arg(state), Arg(y), gpu.ArgValue(int32(sh.nv)),
					gpu.ArgValue(int32(sh.hk)), gpu.ArgValue(int32(sh.hv)), gpu.ArgValue(int32(rep)), gpu.ArgValue(int32(vBase))}
			}
			sA, yA := rf.tup32(st0), rf.tf(valueDim)
			for step := 0; step < 3; step++ { // three steps: the state carries
				if e := rf.launch(old, oldCfg, args(sA, yA)...); e != nil {
					return e
				}
			}
			wantS, wantY := make([]float32, len(st0)), make([]float32, valueDim)
			if e := rf.stream.Sync(); e != nil {
				return e
			}
			if e := gpu.Download(sA, wantS); e != nil {
				return e
			}
			if e := gpu.Download(yA, wantY); e != nil {
				return e
			}
			smemCfg := func(rb int) LaunchConfig {
				return LaunchConfig{GridX: uint32(valueDim / rb), GridY: 1, GridZ: 1, BlockX: uint32(rb), BlockY: 1, BlockZ: 1,
					SharedMemBytes: uint32((rb*(sh.hk+1) + 2*sh.hk) * 4)}
			}
			for _, rb := range []int{16, 32, 64, 128} {
				if sh.hv%rb != 0 || (rb*(sh.hk+1)+2*sh.hk)*4 > 48<<10 {
					continue // the default dynamic shared memory limit
				}
				for _, k := range []struct {
					name string
					pl   Pipeline
				}{{"delta_rule_smem", smem}, {"delta_rule_smem4", smem4}} {
					sB, yB := rf.tup32(st0), rf.tf(valueDim)
					for step := 0; step < 3; step++ {
						if e := rf.launch(k.pl, smemCfg(rb), args(sB, yB)...); e != nil {
							return e
						}
					}
					gotS, gotY := make([]float32, len(st0)), make([]float32, valueDim)
					if e := rf.stream.Sync(); e != nil {
						return e
					}
					if e := gpu.Download(sB, gotS); e != nil {
						return e
					}
					if e := gpu.Download(yB, gotY); e != nil {
						return e
					}
					if j := sameBits32(wantS, gotS); j >= 0 {
						t.Errorf("nv=%d hk=%d hv=%d rows %d: state[%d] delta_rule %v, %s %v", sh.nv, sh.hk, sh.hv, rb, j, wantS[j], k.name, gotS[j])
					}
					if j := sameBits32(wantY, gotY); j >= 0 {
						t.Errorf("nv=%d hk=%d hv=%d rows %d: y[%d] delta_rule %v, %s %v", sh.nv, sh.hk, sh.hv, rb, j, wantY[j], k.name, gotY[j])
					}
				}
			}
			t.Logf("nv=%d nk=%d hk=%d hv=%d: delta_rule_smem and delta_rule_smem4 equal delta_rule to the bit over three steps", sh.nv, sh.nk, sh.hk, sh.hv)
			if os.Getenv("GOINFER_G32_SHAPE_SPEED") == "" || sh.nv != 48 {
				return nil
			}
			timeIt := func(cfg LaunchConfig, pl Pipeline) (time.Duration, error) {
				s := rf.tup32(st0)
				best := time.Duration(0)
				for range 5 {
					if e := rf.stream.Sync(); e != nil {
						return 0, e
					}
					t0 := time.Now()
					for range 100 {
						if e := rf.launch(pl, cfg, args(s, yA)...); e != nil {
							return 0, e
						}
					}
					if e := rf.stream.Sync(); e != nil {
						return 0, e
					}
					if d := time.Since(t0) / 100; best == 0 || d < best {
						best = d
					}
				}
				return best, nil
			}
			line := "nv=48 hk=128 hv=128 µs:"
			d, e := timeIt(oldCfg, old)
			if e != nil {
				return e
			}
			line += fmt.Sprintf(" delta_rule %.1f", float64(d.Nanoseconds())/1e3)
			for _, rb := range []int{16, 32, 64} {
				d, e := timeIt(smemCfg(rb), smem)
				if e != nil {
					return e
				}
				line += fmt.Sprintf(" | smem rows %d: %.1f", rb, float64(d.Nanoseconds())/1e3)
			}
			t.Log(line)
			return nil
		})
		if err != nil {
			t.Fatal(err)
		}
	}
}

// shapePipeline is the resident's pipeline for the q4kRows kernel named name, as q4kRowsShape returns it.
func shapePipeline(rf *cudaResident, name string) (Pipeline, bool) {
	p, ok := map[string]Pipeline{
		"gemv_q4k_g32_rows_r4m16": rf.bQ4KRowsR4M16, "gemv_q4k_g32_rows_pf_r2m4": rf.bQ4KRowsPF4,
		"gemv_q4k_g32_rows_pf_r2m8": rf.bQ4KRowsPF8, "gemv_q4k_g32_rows_pp_r2m4": rf.bQ4KRowsPP4,
	}[name]
	return p, ok
}
