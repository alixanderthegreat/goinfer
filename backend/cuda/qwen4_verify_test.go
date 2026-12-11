//go:build cuda && goinfer_testhooks

package cuda

import (
	"math"
	"os"
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/decoder"
)

// TestQwen4PrefillLastN_matchesSequential: a Qwen4-MoE pass with every row's output (PrefillLastN, PrefillLastNArgmax: the
// speculative verify's primitives, goinfer #158) gives each row the logits a decode step at its position gives, bit for bit, and the
// argmax form their argmax. Decode after the pass continues as it would after the same rows decoded one by one (a whole accept).
func TestQwen4PrefillLastN_matchesSequential(t *testing.T) {
	requireCUDADevice(t)
	for _, fx := range []struct {
		name  string
		micro bool
	}{{"qwen4-moe-tiny", false}, {"qwen4_moe-tiny", true}} {
		t.Run(fx.name, func(t *testing.T) {
			src := "../../decoder/testdata/" + fx.name
			if _, err := os.Stat(src + "/model.safetensors"); err != nil {
				t.Skipf("no qwen4_moe fixture at %s: %v", src, err)
			}
			dir := t.TempDir()
			var err error
			if fx.micro {
				err = qwen4RelayoutMicroCUDA(src, dir)
			} else {
				err = os.CopyFS(dir, os.DirFS(src))
			}
			if err != nil {
				t.Fatal(err)
			}
			knobs := decoder.Knobs{"GOINFER_CUDA_FAST_PREFILL": "0"}
			m, err := decoder.Load(dir, decoder.Options{Backend: "cuda", Quant: "int4", ResidentContext: 512, Knobs: &knobs})
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			r := mustResident(t, m)
			_, _, _, _, _, _, vocab := m.Dims()
			const prompt, after = 23, 4
			embs := make([][]float32, prompt+8+after)
			for i := range embs {
				embs[i] = m.EmbedResidentForTest((i*131 + 7) % vocab)
			}
			// decodeFrom decodes embs[from:to] one row at a time and returns each row's logits.
			decodeFrom := func(from, to int) [][]float32 {
				var out [][]float32
				for i := from; i < to; i++ {
					l, err := r.Forward(embs[i], i)
					if err != nil {
						t.Fatalf("decode[%d]: %v", i, err)
					}
					out = append(out, slices.Clone(l))
				}
				return out
			}
			for _, k := range []int{1, 2, 3, 5, 8} {
				r.Reset()
				ref := decodeFrom(0, prompt+k+after)[prompt:]
				for _, argmax := range []bool{false, true} {
					r.Reset()
					decodeFrom(0, prompt)
					// The pass's layers count on the pairs path (a pass of at most qwen4PairsMaxRows rows): a declined pass runs none.
					before := r.q4.pairsLayers
					var rows [][]float32
					var ids []int
					if argmax {
						ids, err = r.PrefillLastNArgmax(embs[prompt:prompt+k], prompt)
					} else {
						rows, err = r.PrefillLastN(embs[prompt:prompt+k], prompt)
					}
					if err != nil {
						t.Fatalf("k=%d argmax=%v: %v", k, argmax, err)
					}
					if r.q4.pairsLayers == before {
						t.Fatalf("VOID: k=%d argmax=%v ran no batched Qwen4 layer", k, argmax)
					}
					for j := range k {
						if argmax {
							if want := argmaxF32(ref[j]); ids[j] != want {
								t.Errorf("k=%d row %d: argmax %d, decode's %d", k, j, ids[j], want)
							}
						} else if d := firstDiffF32(rows[j], ref[j]); d >= 0 {
							t.Errorf("k=%d row %d: logit %d is %v, decode's %v", k, j, d, rows[j][d], ref[j][d])
						}
					}
					for j, l := range decodeFrom(prompt+k, prompt+k+after) {
						if d := firstDiffF32(l, ref[k+j]); d >= 0 {
							t.Errorf("k=%d argmax=%v: decode %d after the pass: logit %d is %v, want %v", k, argmax, j, d, l[d], ref[k+j][d])
						}
					}
				}
			}
		})
	}
}

// firstDiffF32 is the first index where a and b differ in bits (or length), -1 when they are identical.
func firstDiffF32(a, b []float32) int {
	if len(a) != len(b) {
		return 0
	}
	for i := range a {
		if math.Float32bits(a[i]) != math.Float32bits(b[i]) {
			return i
		}
	}
	return -1
}
