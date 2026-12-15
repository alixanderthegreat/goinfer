//go:build cuda && goinfer_testhooks

package cuda

import (
	"context"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"github.com/townsendmerino/goinfer/decoder"
)

// TestCUDADeltaNetPrefill_matchesPerToken is gate 1: the batched
// prefill of a Gated-DeltaNet model against the per-token path on the same resident.
//   - Below 16 rows the batched GEMVs are decode's own kernel: the last-token logits must be bit-identical.
//   - At 16 rows and above the projections take the batched GEMM: argmax equal and cosine >= 0.9999.
//   - State continuity: 16 greedy tokens after the prompt equal the per-token path's, and a prompt prefilled in two
//     chunks reads the same last-token argmax (cosine >= 0.9999).
//
// Tiny fixtures by default; GOINFER_CUDA_DNET_MODEL points it at a real checkpoint (Qwen3.5-9B Q4_K_M, lengths
// 145 / 561 / 621), which also reports the speed gate's timing.
func TestCUDADeltaNetPrefill_matchesPerToken(t *testing.T) {
	type cfg struct {
		path    string
		lengths []int
		split   int
	}
	cfgs := []cfg{
		{filepath.Join("../../testdata/qwen35-tiny"), []int{3, 8, 15, 40}, 25},
		{filepath.Join("../../testdata/qwen3next-tiny"), []int{3, 8, 15, 40}, 25},
		// Post-only norm placement (Olmo 3's): the DeltaNet layers' FFN must still take the pre-MLP norm, as decode's
		// segBFFN does, not the model-level placement.
		{filepath.Join("../../testdata/olmo_hybrid-tiny"), []int{3, 8, 15, 40}, 25},
		// The MoE sibling (item 9, task-cuda-deltanet-prefill-2026-09.md): DeltaNet mixer + sparse FFN +
		// sigmoid-gated shared expert in the SAME layer, unlike the three above. Resident-eligible as-is
		// (moeInter 64, hidden 64 — both multiples of 32).
		{filepath.Join("../../decoder/testdata/qwen3_5_moe-tiny"), []int{3, 8, 15, 40}, 25},
	}
	if p := os.Getenv("GOINFER_CUDA_DNET_MODEL"); p != "" {
		cfgs = []cfg{{p, []int{145, 561, 621}, 300}}
	}
	for _, c := range cfgs {
		t.Run(filepath.Base(c.path), func(t *testing.T) {
			requireCUDADevice(t)
			// Stat the WEIGHTS, not the directory, so a partial or absent external fixture
			// (e.g. via GOINFER_CUDA_DNET_MODEL) skips cleanly instead of failing at load.
			if _, err := os.Stat(filepath.Join(c.path, "model.safetensors")); err != nil {
				t.Skipf("no fixture at %s", c.path)
			}
			m, err := decoder.Load(c.path, decoder.Options{Backend: "cuda", Quant: "int4", ResidentContext: 4096})
			if err != nil {
				t.Fatalf("load: %v", err)
			}
			defer m.Close()
			r, ok := m.ResidentForwardForTest().(*cudaResident)
			if !ok {
				// A skip, not a pass: the task doc records which fixtures exercised the gate. A fixture
				// landing here means its MoE shape (moeInter/sharedInter/hidden) isn't a multiple of 32 —
				// CUDA's int4 residency's own group-of-32 packing requirement (cuda/backend.go) — so the
				// resident declines before the batched-prefill path is even reachable.
				t.Skipf("not CUDA-resident, so the batched prefill is unreachable here: %s", m.ResidentDecline())
			}
			if r.dnet == nil {
				t.Fatal("fixture has no Gated-DeltaNet layers — the gate would test nothing")
			}
			_, _, _, _, _, _, vocab := m.Dims()
			emb := func(id int) []float32 { return m.EmbedResidentForTest(id % vocab) }
			argmax := func(v []float32) int {
				b := 0
				for i := range v {
					if v[i] > v[b] {
						b = i
					}
				}
				return b
			}
			cos := func(a, b []float32) float64 {
				var ab, aa, bb float64
				for i := range a {
					ab += float64(a[i]) * float64(b[i])
					aa += float64(a[i]) * float64(a[i])
					bb += float64(b[i]) * float64(b[i])
				}
				return ab / math.Sqrt(aa*bb)
			}
			perToken := func(prompt [][]float32) ([]float32, time.Duration) {
				r.Reset()
				t0 := time.Now()
				var last []float32
				for i, e := range prompt {
					l, err := r.Forward(e, i)
					if err != nil {
						t.Fatalf("per-token forward %d: %v", i, err)
					}
					last = l
				}
				return slices.Clone(last), time.Since(t0)
			}
			batched := func(prompt [][]float32) ([]float32, time.Duration) {
				r.Reset()
				t0 := time.Now()
				l, err := r.PrefillLast(context.Background(), prompt, 0)
				if err != nil {
					t.Fatalf("batched prefill: %v", err)
				}
				return slices.Clone(l), time.Since(t0)
			}
			greedy := func(from []float32, pos, n int) []int {
				ids := make([]int, 0, n)
				l := from
				for i := range n {
					id := argmax(l)
					ids = append(ids, id)
					nl, err := r.Forward(emb(id), pos+i)
					if err != nil {
						t.Fatalf("greedy step %d: %v", i, err)
					}
					l = slices.Clone(nl)
				}
				return ids
			}
			if os.Getenv("GOINFER_CUDA_DNET_PROF") != "" { // diagnostic: where a prefill's time goes
				L := c.lengths[len(c.lengths)-1]
				prompt := make([][]float32, L)
				for i := range prompt {
					prompt[i] = emb(i*131 + 7)
				}
				r.Reset()
				r.prof = &prefillProf{}
				if _, err := r.PrefillLast(context.Background(), prompt, 0); err != nil {
					t.Fatal(err)
				}
				p := r.prof
				r.prof = nil
				t.Logf("profile L=%d: gemv %v, attention %v, DeltaNet recurrence %v, glue %v", L, p.gemv, p.attn, p.rec, p.glue)
			}
			for _, L := range c.lengths {
				prompt := make([][]float32, L)
				for i := range prompt {
					prompt[i] = emb(i*131 + 7)
				}
				ref, tRef := perToken(prompt)
				refCont := greedy(ref, L, 16)
				got, tGot := batched(prompt)
				gotCont := greedy(got, L, 16)
				cs0 := cos(ref, got)
				diff := 0
				for i := range ref {
					if ref[i] != got[i] {
						diff++
					}
				}
				t.Logf("L=%d: %d of %d logits differ, cosine %.7f, argmax per-token %d batched %d; per-token %v, batched %v (%.1fx)",
					L, diff, len(ref), cs0, argmax(ref), argmax(got), tRef.Round(time.Millisecond), tGot.Round(time.Millisecond),
					float64(tRef)/float64(tGot))
				if L < 16 && diff != 0 {
					t.Errorf("L=%d (<16 rows, decode's own kernels): %d logits differ — must be bit-identical", L, diff)
				}
				if argmax(ref) != argmax(got) || cs0 < 0.9999 {
					t.Errorf("L=%d: argmax %d vs %d, cosine %.7f (bar: equal, >= 0.9999)", L, argmax(ref), argmax(got), cs0)
				}
				if fmt.Sprint(refCont) != fmt.Sprint(gotCont) {
					t.Errorf("L=%d: 16 greedy tokens after the prompt differ:\n per-token %v\n batched   %v", L, refCont, gotCont)
				}
				if L > c.split {
					r.Reset()
					if _, err := r.PrefillLast(context.Background(), prompt[:c.split], 0); err != nil {
						t.Fatalf("chunk 1: %v", err)
					}
					two, err := r.PrefillLast(context.Background(), prompt[c.split:], c.split)
					if err != nil {
						t.Fatalf("chunk 2: %v", err)
					}
					if cs := cos(ref, two); argmax(two) != argmax(ref) || cs < 0.9999 {
						t.Errorf("L=%d split at %d: argmax %d vs %d, cosine %.7f — the second chunk did not continue the state",
							L, c.split, argmax(two), argmax(ref), cs)
					} else {
						t.Logf("L=%d split at %d: argmax equal, cosine %.7f", L, c.split, cs)
					}
				}
			}
		})
	}
}

// TestDeltaNetG32_residentMatchesCPU: a hybrid Gated DeltaNet / softmax model resident on CUDA with per-32 activation scales
// (int8int8, the lane q4k also runs on; the tiny fixtures' 64-wide rows are too narrow for Q4_K's 256-element super-blocks).
//   - The resident engages with the per-32 kernels and its DeltaNet layers (no decline).
//   - Per-token decode matches the CPU's per-32 path: median cosine >= 0.9995 and the same argmax at nearly every position
//     (same algorithm; only kernel accumulation order differs).
//   - Batched prefill matches per-token decode on the same resident: bit-identical below 16 rows (the rows kernels are decode's,
//     TestPrefillG32_rowsMatchDecode), argmax equal and cosine >= 0.9999 above, and greedy continuation after the batched
//     prefill equals the per-token path's, so the recurrent state it leaves is the same.
func TestDeltaNetG32_residentMatchesCPU(t *testing.T) {
	requireCUDADevice(t)
	// The dense hybrids only: testdata/qwen35-tiny has a routed FFN, which per-32 declines for its own reason (the MoE
	// expert and router kernels read one activation scale per vector).
	for _, path := range []string{"../../decoder/testdata/qwen3_5-tiny", "../../decoder/testdata/qwen3_5-tiny-normw"} {
		t.Run(filepath.Base(path), func(t *testing.T) {
			if _, err := os.Stat(filepath.Join(path, "model.safetensors")); err != nil {
				t.Skipf("no fixture at %s", path)
			}
			opts := decoder.Options{Quant: "int8int8", ActQuantGroup: 32}
			gopts := opts
			gopts.Backend, gopts.ResidentContext = "cuda", 512
			m, err := decoder.Load(path, gopts)
			if err != nil {
				t.Fatalf("cuda load: %v", err)
			}
			defer m.Close()
			r, ok := m.ResidentForwardForTest().(*cudaResident)
			if !ok {
				t.Fatalf("not CUDA-resident: %s", m.ResidentDecline())
			}
			if !r.actG32 || r.dnet == nil {
				t.Fatalf("resident without the per-32 kernels (%v) or without DeltaNet layers (%v)", r.actG32, r.dnet != nil)
			}
			_, _, _, _, _, _, vocab := m.Dims()
			const L = 40
			ids := make([]int, L)
			for i := range ids {
				ids[i] = (i*131 + 7) % vocab
			}
			emb := func(id int) []float32 { return m.EmbedResidentForTest(id) }

			// Per-token on the resident.
			r.Reset()
			gpuLg := make([][]float32, L)
			for p, id := range ids {
				lg, err := r.Forward(emb(id), p)
				if err != nil {
					t.Fatalf("resident forward %d: %v", p, err)
				}
				gpuLg[p] = slices.Clone(lg)
			}

			// The CPU's per-32 path, same weights and options.
			cm, err := decoder.Load(path, opts)
			if err != nil {
				t.Fatalf("cpu load: %v", err)
			}
			defer cm.Close()
			c := cm.NewCache(L + 1)
			cs := make([]float64, L)
			argSame := 0
			for p, id := range ids {
				lg, err := cm.ForwardForTest(id, c)
				if err != nil {
					t.Fatal(err)
				}
				cs[p] = cosine64(gpuLg[p], lg)
				if argmaxF(gpuLg[p]) == argmaxF(lg) {
					argSame++
				}
			}
			sorted := slices.Clone(cs)
			slices.Sort(sorted)
			t.Logf("cuda per-32 vs cpu per-32: %d positions, cosine min %.6f median %.6f, argmax same at %d", L, sorted[0], sorted[L/2], argSame)
			if sorted[L/2] < 0.9995 {
				t.Errorf("median cosine %.6f against the CPU per-32 path, want >= 0.9995", sorted[L/2])
			}
			if argSame < L-2 {
				t.Errorf("argmax agrees with the CPU at %d of %d positions, want at least %d", argSame, L, L-2)
			}

			// Batched prefill against per-token on the same resident.
			for _, n := range []int{3, 8, 15, 40} {
				prompt := make([][]float32, n)
				for i := range prompt {
					prompt[i] = emb(ids[i])
				}
				r.Reset()
				last, err := r.PrefillLast(context.Background(), prompt, 0)
				if err != nil {
					t.Fatalf("batched prefill %d: %v", n, err)
				}
				bl := slices.Clone(last)
				want := gpuLg[n-1]
				switch {
				case n < 16:
					if i := sameBits32(bl, want); i >= 0 {
						t.Errorf("prefill %d rows: logit %d is %v batched, %v per token (want bit-identical below 16 rows)", n, i, bl[i], want[i])
					}
				default:
					if argmaxF(bl) != argmaxF(want) || cosine64(bl, want) < 0.9999 {
						t.Errorf("prefill %d rows: argmax %d vs %d, cosine %.6f (want equal and >= 0.9999)", n, argmaxF(bl), argmaxF(want), cosine64(bl, want))
					}
				}
				// Continuation: the state the batched prefill leaves must decode as the per-token path's does.
				got := greedyFrom(t, r, emb, bl, n, 8)
				r.Reset()
				var pl []float32
				for i := range n {
					lg, err := r.Forward(prompt[i], i)
					if err != nil {
						t.Fatal(err)
					}
					pl = slices.Clone(lg)
				}
				if w := greedyFrom(t, r, emb, pl, n, 8); !slices.Equal(got, w) {
					t.Errorf("prefill %d rows: greedy continuation %v after batched prefill, %v after per-token", n, got, w)
				}
			}
		})
	}
}

// greedyFrom decodes n greedy tokens on r from the logits at position pos-1.
func greedyFrom(t *testing.T, r *cudaResident, emb func(int) []float32, from []float32, pos, n int) []int {
	t.Helper()
	ids := make([]int, 0, n)
	l := from
	for i := range n {
		id := argmaxF(l)
		ids = append(ids, id)
		nl, err := r.Forward(emb(id), pos+i)
		if err != nil {
			t.Fatalf("greedy step %d: %v", i, err)
		}
		l = slices.Clone(nl)
	}
	return ids
}

// TestDeltaRuleCfg_launchAndLimits pins delta_rule's launch (no device): the rows a block takes stay in one value head, and its
// shared memory holds those rows at a stride of hk+1 beside k and q. The figures are the ones kernels.deltaRuleCfg gives the
// kernel tests. It also holds both sides of each limit ruleErr declines at.
func TestDeltaRuleCfg_launchAndLimits(t *testing.T) {
	for _, c := range []struct{ nv, hk, hv, rows, shared int }{
		{16, 128, 128, 32, 17536}, {32, 128, 128, 32, 17536}, {48, 128, 128, 32, 17536}, {30, 96, 192, 32, 13184},
		{4, 16, 16, 16, 1216}, {4, 8, 16, 16, 640}, {4, 8, 8, 8, 352},
	} {
		dp := dnetParams{nv: c.nv, hk: c.hk, hv: c.hv, valueDim: c.nv * c.hv}
		cfg := dp.ruleCfg()
		if int(cfg.BlockX) != c.rows || int(cfg.GridX)*c.rows != dp.valueDim || int(cfg.SharedMemBytes) != c.shared {
			t.Errorf("%+v: %d blocks of %d rows, %d bytes shared", c, cfg.GridX, cfg.BlockX, cfg.SharedMemBytes)
		}
		if c.hv%c.rows != 0 {
			t.Errorf("%+v: a block crosses a value head", c)
		}
		if err := dp.ruleErr(); err != nil {
			t.Errorf("%+v declined: %v", c, err)
		}
	}
	for _, c := range []struct {
		hk int
		ok bool
	}{{124, true}, {126, false}, {360, true}, {364, false}} {
		dp := dnetParams{nv: 4, hk: c.hk, hv: 128, valueDim: 4 * 128}
		if err := dp.ruleErr(); (err == nil) != c.ok {
			t.Errorf("key head dim %d: %v, want it to run: %v", c.hk, err, c.ok)
		}
	}
}
