//go:build cuda && goinfer_testhooks

package cuda

import (
	"fmt"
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
			m, r := loadQwen4Fixture(t, fx.name, fx.micro)
			_, _, _, _, _, _, vocab := m.Dims()
			var err error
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

// qwen4Fixtures are the tiny Qwen4-MoE checkpoints: micro ones are relaid out for CUDA first.
var qwen4Fixtures = []struct {
	name  string
	micro bool
}{{"qwen4-moe-tiny", false}, {"qwen4_moe-tiny", true}}

// loadQwen4Fixture loads a tiny Qwen4-MoE fixture on CUDA (exact kernels), or skips when it is absent.
func loadQwen4Fixture(t *testing.T, name string, micro bool) (*decoder.Model, *cudaResident) {
	t.Helper()
	src := "../../decoder/testdata/" + name
	if _, err := os.Stat(src + "/model.safetensors"); err != nil {
		t.Skipf("no qwen4_moe fixture at %s: %v", src, err)
	}
	dir := t.TempDir()
	var err error
	if micro {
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
	t.Cleanup(func() { m.Close() })
	return m, mustResident(t, m)
}

// TestQwen4Verify_partialAcceptMatchesDecode: a Qwen4-MoE verify (VerifyLastNLogits) of w drafted rows, of which the loop keeps n
// (FoldVerified), leaves the model where decoding the prompt, those n rows and what follows one row at a time leaves it: the verify's
// first n rows' logits are decode's, and decode after it (a correction row, then more) gives decode's logits bit for bit. The kept
// rows fold at FlushFold, or inside the next verify's own scan. Each recurrent plant must fail it.
func TestQwen4Verify_partialAcceptMatchesDecode(t *testing.T) {
	requireCUDADevice(t)
	for _, fx := range qwen4Fixtures {
		t.Run(fx.name, func(t *testing.T) {
			m, r := loadQwen4Fixture(t, fx.name, fx.micro)
			if err := r.PrepareRecurrentSpec(8); err != nil {
				t.Fatalf("PrepareRecurrentSpec: %v", err)
			}
			if fails := qwen4PartialAcceptFailures(t, m, r); len(fails) > 0 {
				for _, f := range fails {
					t.Log(f)
				}
				t.Fatalf("%d failures", len(fails))
			}
			for _, p := range []struct {
				name  string
				plant int
			}{{"fold-skips-conv", dnSpecPlantFoldSkipsConv}, {"verify-writes-state", dnSpecPlantVerifyWritesState},
				{"verify-writes-ring", dnSpecPlantVerifyWritesRing}, {"verify-writes-tail", dnSpecPlantVerifyWritesTail}} {
				var fails []string
				withSpecPlant(r, p.plant, func() { fails = qwen4PartialAcceptFailures(t, m, r) })
				if len(fails) == 0 {
					t.Errorf("plant %s passed: the test cannot see it", p.name)
				} else {
					t.Logf("plant %s caught [expected]: %d failures; first: %s", p.name, len(fails), fails[0])
				}
			}
		})
	}
}

// qwen4PartialAcceptFailures runs the partial-accept cases on one model and returns every failure.
func qwen4PartialAcceptFailures(t *testing.T, m *decoder.Model, r *cudaResident) []string {
	t.Helper()
	_, _, _, _, _, _, vocab := m.Dims()
	const prompt, after = 21, 3
	emb := func(id int) []float32 { return m.EmbedResidentForTest(id % vocab) }
	// decode resets, decodes ids from position 0 one row at a time, and returns the logits of rows from..
	decode := func(ids []int, from int) [][]float32 {
		r.DropFold()
		r.Reset()
		var out [][]float32
		for i, id := range ids {
			l, err := r.Forward(emb(id), i)
			if err != nil {
				t.Fatalf("decode[%d]: %v", i, err)
			}
			if i >= from {
				out = append(out, slices.Clone(l))
			}
		}
		return out
	}
	ids := make([]int, prompt)
	for i := range ids {
		ids[i] = i*131 + 7
	}
	var fails []string
	for _, w := range []int{2, 4, 8} {
		drafts := make([]int, w)
		for i := range drafts {
			drafts[i] = (w*977 + i*313 + 5)
		}
		for n := 1; n <= w; n++ {
			tail := make([]int, after+3) // the correction row, more decode, and the next verify's rows
			for i := range tail {
				tail[i] = n*7919 + i*61 + 3
			}
			seq := slices.Concat(ids, drafts[:n], tail)
			ref := decode(seq, prompt)
			for _, fused := range []bool{false, true} {
				how := map[bool]string{false: "at FlushFold", true: "in the next verify"}[fused]
				decode(ids, prompt) // the prompt, one row at a time
				embs := make([][]float32, w)
				for i, id := range drafts {
					embs[i] = emb(id)
				}
				got, err := r.VerifyLastNLogits(embs, prompt)
				if err != nil {
					t.Fatalf("w=%d: verify: %v", w, err)
				}
				for i := range n {
					if d := firstDiffF32(got[i], ref[i]); d >= 0 {
						fails = append(fails, fmt.Sprintf("w=%d n=%d %s: verify row %d logit %d %v, decode %v", w, n, how, i, d, got[i][d], ref[i][d]))
						break
					}
				}
				if err := r.FoldVerified(n); err != nil {
					t.Fatalf("w=%d n=%d: fold: %v", w, n, err)
				}
				pos, cur := prompt+n, n
				if fused {
					next := [][]float32{emb(tail[0]), emb(tail[1]), emb(tail[2])}
					gotNext, err := r.VerifyLastNLogits(next, pos)
					if err != nil {
						t.Fatalf("w=%d n=%d: next verify: %v", w, n, err)
					}
					for i := range next {
						if d := firstDiffF32(gotNext[i], ref[cur+i]); d >= 0 {
							fails = append(fails, fmt.Sprintf("w=%d n=%d %s: next verify row %d logit %d %v, decode %v", w, n, how, i, d, gotNext[i][d], ref[cur+i][d]))
							break
						}
					}
					if err := r.FoldVerified(len(next)); err != nil {
						t.Fatalf("w=%d n=%d: next fold: %v", w, n, err)
					}
					pos, cur = pos+len(next), cur+len(next)
				}
				if err := r.FlushFold(); err != nil {
					t.Fatalf("w=%d n=%d: flush: %v", w, n, err)
				}
				for i := cur - n; i < len(tail); i++ {
					if cur >= len(ref) {
						break
					}
					l, err := r.Forward(emb(tail[i]), pos)
					if err != nil {
						t.Fatalf("w=%d n=%d: decode after: %v", w, n, err)
					}
					if d := firstDiffF32(l, ref[cur]); d >= 0 {
						fails = append(fails, fmt.Sprintf("w=%d n=%d %s: decode at %d after the fold: logit %d %v, decode %v", w, n, how, pos, d, l[d], ref[cur][d]))
						break
					}
					pos, cur = pos+1, cur+1
				}
			}
		}
	}
	return fails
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
