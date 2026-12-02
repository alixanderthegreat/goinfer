//go:build cuda && goinfer_testhooks

package cuda

import (
	"context"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/decoder"
)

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
