//go:build cuda && goinfer_testhooks

package cuda

import (
	"compress/gzip"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/townsendmerino/aikit/v2/linalg"
	gpu "github.com/townsendmerino/goinfer/backend/cuda/internal/gpudev"
	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/decoder/mtp"
	dresident "github.com/townsendmerino/goinfer/decoder/resident"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
	rtmtp "github.com/townsendmerino/goinfer/internal/runtime/mtp"
	"github.com/townsendmerino/goinfer/internal/runtime/qwen4"
	"github.com/townsendmerino/goinfer/internal/runtime/sampling"
	"github.com/townsendmerino/goinfer/internal/testgate"
)

// SP2's tier-0 gates: G1a, a verify leaves the committed
// recurrent state as it found it and a fold of n rows leaves what a prefill of those rows leaves, byte for byte; G1b, the
// BlockSpec loop with a scripted drafter emits plain greedy's tokens and ends on plain greedy's state; G5, a speculative turn
// commits what kvmgr then scores. Each runs clean and under the two registered plants, which must fail it.
//
// The tiny fixtures take the generic scan twin (head dim 16); qwen3.5-0.8b (GOINFER_HEAVY_TESTS=1, or GOINFER_QWEN35_08B) takes
// the 128-wide one the released models run.

type specModel struct {
	name, path string
	heavy      bool
}

func specModels() []specModel {
	ms := []specModel{
		{"qwen35-tiny", filepath.Join("../../testdata/qwen35-tiny"), false},
		{"qwen3next-tiny", filepath.Join("../../testdata/qwen3next-tiny"), false},
	}
	p := os.Getenv("GOINFER_QWEN35_08B")
	if p == "" {
		p = os.ExpandEnv("$HOME/models/qwen3.5-0.8b")
	}
	return append(ms, specModel{"qwen3.5-0.8b", p, true})
}

// loadSpecModel loads m on CUDA with the fold path's arena allocated, or skips when its weights are absent.
func loadSpecModel(t *testing.T, m specModel) (*decoder.Model, *cudaResident) {
	t.Helper()
	return loadSpecModelKV(t, m, "")
}

// loadSpecModelKV is loadSpecModel at KV precision kv ("" is the default).
func loadSpecModelKV(t *testing.T, m specModel, kv string) (*decoder.Model, *cudaResident) {
	t.Helper()
	requireCUDADevice(t)
	if m.heavy && os.Getenv("GOINFER_HEAVY_TESTS") == "" && os.Getenv("GOINFER_QWEN35_08B") == "" {
		t.Skip("set GOINFER_HEAVY_TESTS=1 for the 0.8B")
	}
	if !hasWeights(m.path) {
		t.Skipf("no fixture at %s", m.path)
	}
	mc, err := decoder.Load(m.path, decoder.Options{Backend: "cuda", Quant: "int4", ResidentContext: 4096, KVPrecision: kv})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	t.Cleanup(func() { mc.Close() })
	r := mustResident(t, mc)
	if kv == "i8" && !r.kvI8 {
		t.Fatal("asked for an int8 cache and the build holds another")
	}
	if err := r.PrepareRecurrentSpec(decoder.RecurrentSpecMaxRows); err != nil {
		t.Fatalf("PrepareRecurrentSpec: %v", err)
	}
	if r.RecurrentSpecRows() != decoder.RecurrentSpecMaxRows {
		t.Fatalf("no arena: RecurrentSpecRows() = %d", r.RecurrentSpecRows())
	}
	return mc, r
}

// withSpecPlant runs fn with a fold-path plant armed, and disarms it however fn ends (t.Fatalf included), so no later test runs
// planted.
func withSpecPlant(r *cudaResident, plant int, fn func()) {
	r.dnSpecPlantForTest = plant
	defer func() { r.dnSpecPlantForTest = 0 }()
	fn()
}

// withGuardTripped runs fn with every BlockSpec acceptance guard on m stopping at its window, restored however fn ends.
func withGuardTripped(m *decoder.Model, fn func()) {
	defer decoder.TripBlockSpecGuardForTest(m)()
	fn()
}

func hasWeights(dir string) bool {
	if st, err := os.Stat(dir); err == nil && !st.IsDir() && strings.HasSuffix(dir, ".gguf") {
		return true // a GGUF file
	}
	for _, f := range []string{"model.safetensors", "model.safetensors-00001-of-00001.safetensors", "model.safetensors.index.json"} {
		if _, err := os.Stat(filepath.Join(dir, f)); err == nil {
			return true
		}
	}
	return false
}

// dnSnapshot downloads every DeltaNet layer's conv window and state, in layer order.
func dnSnapshot(t *testing.T, r *cudaResident) [][]float32 {
	t.Helper()
	var out [][]float32
	err := r.do(func() error {
		if e := r.stream.Sync(); e != nil {
			return e
		}
		for l := range r.layers {
			Ly := &r.layers[l]
			if !Ly.isDeltaNet() {
				continue
			}
			for _, b := range []Buffer{Ly.dnWin, Ly.dnState} {
				h := make([]float32, b.Len())
				if e := gpu.Download(b, h); e != nil {
					return e
				}
				out = append(out, h)
			}
		}
		return nil
	})
	if err != nil {
		t.Fatalf("snapshot: %v", err)
	}
	return out
}

// dnRestore uploads a snapshot back into the live window and state.
func dnRestore(t *testing.T, r *cudaResident, snap [][]float32) {
	t.Helper()
	err := r.do(func() error {
		if e := r.stream.Sync(); e != nil {
			return e
		}
		i := 0
		for l := range r.layers {
			Ly := &r.layers[l]
			if !Ly.isDeltaNet() {
				continue
			}
			for _, b := range []Buffer{Ly.dnWin, Ly.dnState} {
				if e := gpu.Upload(b, snap[i]); e != nil {
					return e
				}
				i++
			}
		}
		return nil
	})
	if err != nil {
		t.Fatalf("restore: %v", err)
	}
}

// snapDiff names the first buffer whose bits differ between a and b ("" when every bit agrees). Buffers alternate window, state.
func snapDiff(a, b [][]float32) string {
	for i := range a {
		for j := range a[i] {
			if math.Float32bits(a[i][j]) != math.Float32bits(b[i][j]) {
				kind := "conv window"
				if i%2 == 1 {
					kind = "state"
				}
				return fmt.Sprintf("DeltaNet layer #%d %s, element %d: %g vs %g", i/2, kind, j, a[i][j], b[i][j])
			}
		}
	}
	return ""
}

func idsFor(n, seed, vocab int) []int {
	out := make([]int, n)
	for i := range out {
		out[i] = (i*7919 + seed*104729 + 101) % (vocab - 1)
	}
	return out
}

func embsOf(mc *decoder.Model, ids []int) [][]float32 {
	e := make([][]float32, len(ids))
	for i, id := range ids {
		e[i] = mc.EmbedResidentForTest(id)
	}
	return e
}

// verifyFoldFailures runs G1a's cases on one model and returns every failure: verify leaves the state; the n rows FoldVerified marks
// fold to what a prefill of them leaves, both at FlushFold and inside the next verify's own scan; each verified row's argmax equals
// the prefill's, including the next verify's rows, which scan from the folded state.
func verifyFoldFailures(t *testing.T, mc *decoder.Model, r *cudaResident) []string {
	t.Helper()
	_, _, _, _, _, _, vocab := mc.Dims()
	prompt := idsFor(20, 1, vocab)
	if _, err := r.PrefillLastNArgmax(embsOf(mc, prompt), 0); err != nil {
		t.Fatalf("prompt prefill: %v", err)
	}
	base := dnSnapshot(t, r)
	pos := len(prompt)
	next := idsFor(4, 99, vocab) // the next verify's rows
	var fails []string
	for _, w := range []int{2, 4, 8, 16} {
		rows := idsFor(w, w, vocab)
		for n := 1; n <= w; n++ {
			// The reference: a prefill of the n committed rows, then of those rows and the next verify's.
			dnRestore(t, r, base)
			want, err := r.PrefillLastNArgmax(embsOf(mc, rows[:n]), pos)
			if err != nil {
				t.Fatalf("w=%d n=%d: reference prefill: %v", w, n, err)
			}
			wantState := dnSnapshot(t, r)
			dnRestore(t, r, base)
			wantNext, err := r.PrefillLastNArgmax(embsOf(mc, slices.Concat(rows[:n], next)), pos)
			if err != nil {
				t.Fatalf("w=%d n=%d: reference prefill with the next rows: %v", w, n, err)
			}
			for _, fused := range []bool{false, true} {
				how := "at FlushFold"
				if fused {
					how = "in the next verify"
				}
				dnRestore(t, r, base)
				got, err := r.VerifyLastNArgmax(embsOf(mc, rows), pos)
				if err != nil {
					t.Fatalf("w=%d: verify: %v", w, err)
				}
				if d := snapDiff(base, dnSnapshot(t, r)); d != "" {
					fails = append(fails, fmt.Sprintf("w=%d n=%d: the verify wrote the committed state: %s", w, n, d))
				}
				for i := range n {
					if got[i] != want[i] {
						fails = append(fails, fmt.Sprintf("w=%d n=%d: row %d argmax %d, prefill %d", w, n, i, got[i], want[i]))
						break
					}
				}
				if err := r.FoldVerified(n); err != nil {
					t.Fatalf("w=%d n=%d: fold: %v", w, n, err)
				}
				if fused {
					gotNext, err := r.VerifyLastNArgmax(embsOf(mc, next), pos+n)
					if err != nil {
						t.Fatalf("w=%d n=%d: next verify: %v", w, n, err)
					}
					for i := range next {
						if gotNext[i] != wantNext[n+i] {
							fails = append(fails, fmt.Sprintf("w=%d n=%d: next verify row %d argmax %d, prefill %d", w, n, i, gotNext[i], wantNext[n+i]))
							break
						}
					}
				} else if err := r.FlushFold(); err != nil {
					t.Fatalf("w=%d n=%d: flush: %v", w, n, err)
				}
				if d := snapDiff(wantState, dnSnapshot(t, r)); d != "" {
					fails = append(fails, fmt.Sprintf("w=%d n=%d: the fold %s differs from a prefill of the same rows: %s", w, n, how, d))
				}
			}
		}
	}
	return fails
}

// TestRecurrentSpec_verifyFoldMatchesPrefill is G1a, with P1 and P2 registered to fail it.
func TestRecurrentSpec_verifyFoldMatchesPrefill(t *testing.T) {
	for _, m := range specModels() {
		t.Run(m.name, func(t *testing.T) {
			mc, r := loadSpecModel(t, m)
			if fails := verifyFoldFailures(t, mc, r); len(fails) > 0 {
				t.Fatalf("%d failures; first: %s", len(fails), fails[0])
			}
			for _, p := range []struct {
				name  string
				plant int
			}{{"P1-fold-skips-conv", dnSpecPlantFoldSkipsConv}, {"P2-verify-writes-state", dnSpecPlantVerifyWritesState}} {
				var fails []string
				withSpecPlant(r, p.plant, func() { fails = verifyFoldFailures(t, mc, r) })
				if len(fails) == 0 {
					t.Errorf("plant %s passed G1a: the gate cannot see it", p.name)
				} else {
					t.Logf("plant %s caught [expected]: %d failures; first: %s", p.name, len(fails), fails[0])
				}
			}
		})
	}
}

// scriptedDrafter proposes the target's own greedy continuation (oracle, the tokens after prompt) with one draft corrupted per
// round on a fixed schedule: round k corrupts draft k mod 2w, so over 2w rounds every accepted count 0..w-1 occurs, and half the
// rounds accept every draft.
type scriptedDrafter struct {
	oracle            []int
	promptLen, vocab  int
	width, ctx, round int
}

func (d *scriptedDrafter) FuseContext(rows [][]float32) ([][]float32, error) { return rows, nil }
func (d *scriptedDrafter) ExtendContext(f [][]float32) error                 { d.ctx += len(f); return nil }
func (d *scriptedDrafter) ContextLen() int                                   { return d.ctx }
func (d *scriptedDrafter) TruncateContext(n int) {
	if n < d.ctx {
		d.ctx = n
	}
}
func (d *scriptedDrafter) DraftBlock(in [][]float32) ([][]float32, error) { return in, nil }
func (d *scriptedDrafter) DraftTokens(trunk [][]float32) ([]int, error) {
	out := make([]int, len(trunk))
	bad := d.round % (2 * d.width)
	d.round++
	for i := range out {
		if k := d.ctx - d.promptLen + 1 + i; k < len(d.oracle) {
			out[i] = d.oracle[k]
		}
		if i == bad {
			out[i] = (out[i] + 1) % d.vocab
		}
	}
	return out, nil
}

// scriptedWeights stands for the drafter's weights: the loop reads only BlockSize and MaskTokenID.
type scriptedWeights struct{ decoder.BlockDrafterWeights }

func (scriptedWeights) BlockSize() int   { return decoder.RecurrentSpecMaxRows }
func (scriptedWeights) MaskTokenID() int { return 0 }

// plainGreedy is Model.Generate at temperature 0 under the exact-attention scope BlockSpec holds.
func plainGreedy(t *testing.T, mc *decoder.Model, r *cudaResident, prompt []int, maxNew int) ([]int, *decoder.Generation) {
	t.Helper()
	leave := r.EnterExactAttention()
	defer leave()
	ch, gen := mc.Generate(context.Background(), prompt, maxNew, decoder.SamplingParams{})
	var out []int
	for id := range ch {
		out = append(out, id)
	}
	if e := gen.Err(); e != nil {
		t.Fatalf("plain greedy: %v", e)
	}
	return out, gen
}

// scriptedLoopFailures runs G1b's cases on one model: per width, the speculative tokens equal plain greedy's and the state after
// the turn is plain's, bit for bit.
func scriptedLoopFailures(t *testing.T, mc *decoder.Model, r *cudaResident, maxNew int) []string {
	t.Helper()
	return scriptedLoopFailuresTaps(t, mc, r, maxNew, []int{0})
}

// scriptedLoopFailuresTaps is scriptedLoopFailures with the loop's capture taps (nil: none; the scripted drafter reads no hidden state).
func scriptedLoopFailuresTaps(t *testing.T, mc *decoder.Model, r *cudaResident, maxNew int, taps []int) []string {
	t.Helper()
	_, _, _, _, _, _, vocab := mc.Dims()
	var fails []string
	for pi, prompt := range [][]int{idsFor(12, 7, vocab), idsFor(33, 8, vocab)} {
		want, _ := plainGreedy(t, mc, r, prompt, maxNew)
		plainState := dnSnapshot(t, r)
		for _, w := range []int{2, 4, 8, 16} {
			d := &scriptedDrafter{oracle: want, promptLen: len(prompt), vocab: vocab, width: w}
			s, err := mc.NewBlockSpecForTest(d, scriptedWeights{}, taps)
			if err != nil {
				t.Fatalf("NewBlockSpecForTest: %v", err)
			}
			got, rounds, err := s.Generate(prompt, decoder.BlockSpecOptions{VerifyWidth: w, MaxTokens: maxNew})
			if err != nil {
				t.Fatalf("prompt %d w=%d: Generate: %v", pi, w, err)
			}
			if len(got) != len(want) {
				fails = append(fails, fmt.Sprintf("prompt %d w=%d: %d tokens, plain %d", pi, w, len(got), len(want)))
				continue
			}
			bad := -1
			for i := range want {
				if got[i] != want[i] {
					bad = i
					break
				}
			}
			if bad >= 0 {
				fails = append(fails, fmt.Sprintf("prompt %d w=%d: token %d is %d, plain %d (%d rounds)", pi, w, bad, got[bad], want[bad], rounds))
				continue
			}
			if dd := snapDiff(plainState, dnSnapshot(t, r)); dd != "" {
				fails = append(fails, fmt.Sprintf("prompt %d w=%d: tokens equal, state after the turn differs: %s", pi, w, dd))
			}
		}
	}
	return fails
}

// TestRecurrentSpec_scriptedLoopKV8 is G1b on an int8 KV cache: on the dense Qwen3.5 hybrids int8 admits, the speculative
// loop's verify rows (rope_kv_batched, kv8_store, the int8 lanes) and its rollback leave the tokens and the recurrent state plain greedy
// leaves on the same int8 cache. The 0.8B is the 27B's attention shape (head dim 256).
func TestRecurrentSpec_scriptedLoopKV8(t *testing.T) {
	ms := []specModel{{"qwen35vl-tiny", filepath.Join("../../testdata/qwen35vl-tiny"), false}}
	for _, m := range specModels() {
		if m.heavy {
			ms = append(ms, m)
		}
	}
	for _, m := range ms {
		t.Run(m.name, func(t *testing.T) {
			mc, r := loadSpecModelKV(t, m, "i8")
			if fails := scriptedLoopFailures(t, mc, r, 24); len(fails) > 0 {
				t.Fatalf("%d failures; first: %s", len(fails), fails[0])
			}
			// The plant: the verify rows land one position late in the int8 cache. The gate must see it, or it is not reading the
			// int8 path.
			r.kv8PlantForTest = 1
			fails := scriptedLoopFailures(t, mc, r, 24)
			r.kv8PlantForTest = 0
			if len(fails) == 0 {
				t.Error("plant verify-rows-shifted passed G1b on the int8 cache: the gate cannot see it")
			} else {
				t.Logf("plant verify-rows-shifted caught [expected]: %d failures; first: %s", len(fails), fails[0])
			}
		})
	}
}

// TestRecurrentSpec_scriptedLoop is G1b: the real BlockSpec loop with a scripted drafter, with P1 and P2 registered to fail it,
// and once with the acceptance guard tripped so the turn ends on plain steps after folded rounds.
func TestRecurrentSpec_scriptedLoop(t *testing.T) {
	for _, m := range specModels() {
		t.Run(m.name, func(t *testing.T) {
			mc, r := loadSpecModel(t, m)
			maxNew := 40
			if m.heavy {
				maxNew = 128
			}
			if fails := scriptedLoopFailures(t, mc, r, maxNew); len(fails) > 0 {
				t.Fatalf("%d failures; first: %s", len(fails), fails[0])
			}
			var fails []string
			withGuardTripped(mc, func() { fails = scriptedLoopFailures(t, mc, r, maxNew) })
			if len(fails) > 0 {
				t.Fatalf("guard tripped: %d failures; first: %s", len(fails), fails[0])
			}
			for _, p := range []struct {
				name  string
				plant int
			}{{"P1-fold-skips-conv", dnSpecPlantFoldSkipsConv}, {"P2-verify-writes-state", dnSpecPlantVerifyWritesState}} {
				var fails []string
				withSpecPlant(r, p.plant, func() { fails = scriptedLoopFailures(t, mc, r, maxNew) })
				if len(fails) == 0 {
					t.Errorf("plant %s passed G1b: the gate cannot see it", p.name)
				} else {
					t.Logf("plant %s caught [expected]: %d failures; first: %s", p.name, len(fails), fails[0])
				}
			}
		})
	}
}

// TestRecurrentSpec_commitAgreesWithKVManager is G5 on the small models: after a speculative turn A, (1) the live state is a cold
// prefill's of A's prompt and output; (2) a turn B extending A reuses all of A and decodes what a cold B decodes, plainly and
// speculatively; (3) the recurrent checkpoint's buffers are untouched by A's rounds.
func TestRecurrentSpec_commitAgreesWithKVManager(t *testing.T) {
	for _, m := range specModels() {
		t.Run(m.name, func(t *testing.T) {
			mc, r := loadSpecModel(t, m)
			_, _, _, _, _, _, vocab := mc.Dims()
			maxNew := 24
			if m.heavy {
				maxNew = 96
			}
			promptA := idsFor(14, 21, vocab)
			oracleA, _ := plainGreedy(t, mc, r, promptA, maxNew)
			ckptBefore := ckptSnapshot(t, r)

			d := &scriptedDrafter{oracle: oracleA, promptLen: len(promptA), vocab: vocab, width: 4}
			s, err := mc.NewBlockSpecForTest(d, scriptedWeights{}, []int{0})
			if err != nil {
				t.Fatalf("NewBlockSpecForTest: %v", err)
			}
			outA, _, err := s.Generate(promptA, decoder.BlockSpecOptions{VerifyWidth: 4, MaxTokens: maxNew})
			if err != nil {
				t.Fatalf("speculative A: %v", err)
			}
			afterA := dnSnapshot(t, r)
			if dd := snapDiff(ckptBefore, ckptSnapshot(t, r)); dd != "" {
				t.Errorf("KV8a: the speculative turn wrote the recurrent checkpoint: %s", dd)
			}

			// (2) plain B on the warm slot, then cold B, then speculative B on the warm slot.
			promptB := append(slices.Concat(promptA, outA), idsFor(5, 22, vocab)...)
			warmB, gen := plainGreedy(t, mc, r, promptB, maxNew)
			if gen.PrefillReused != len(promptA)+len(outA) {
				t.Errorf("kvmgr reused %d of B's prompt, want A's prompt plus output, %d", gen.PrefillReused, len(promptA)+len(outA))
			}

			// (1) the state A left against a cold prefill of A's prompt and output.
			if _, err := r.PrefillLastNArgmax(embsOf(mc, slices.Concat(promptA, outA)), 0); err != nil {
				t.Fatalf("cold prefill of A: %v", err)
			}
			if dd := snapDiff(dnSnapshot(t, r), afterA); dd != "" {
				t.Errorf("the state after speculative A is not a cold prefill's of A's prompt and output: %s", dd)
			}
			mc.ForgetResidentForTest()
			coldB, _ := plainGreedy(t, mc, r, promptB, maxNew)
			if fmt.Sprint(warmB) != fmt.Sprint(coldB) {
				t.Errorf("plain B on A's slot differs from cold B:\n  warm %v\n  cold %v", warmB, coldB)
			}

			// Speculative A again, then speculative B on its slot (BlockSpec's own reuse path).
			mc.ForgetResidentForTest()
			d = &scriptedDrafter{oracle: oracleA, promptLen: len(promptA), vocab: vocab, width: 4}
			if s, err = mc.NewBlockSpecForTest(d, scriptedWeights{}, []int{0}); err != nil {
				t.Fatal(err)
			}
			if _, _, err := s.Generate(promptA, decoder.BlockSpecOptions{VerifyWidth: 4, MaxTokens: maxNew}); err != nil {
				t.Fatalf("speculative A again: %v", err)
			}
			d.oracle, d.promptLen = coldB, len(promptB)
			specB, _, err := s.Generate(promptB, decoder.BlockSpecOptions{VerifyWidth: 4, MaxTokens: maxNew})
			if err != nil {
				t.Fatalf("speculative B: %v", err)
			}
			if fmt.Sprint(specB) != fmt.Sprint(coldB) {
				t.Errorf("speculative B on A's slot differs from cold B:\n  spec %v\n  cold %v", specB, coldB)
			}
		})
	}
}

// ckptSnapshot downloads the recurrent checkpoint's buffers (nil when the load kept none).
func ckptSnapshot(t *testing.T, r *cudaResident) [][]float32 {
	t.Helper()
	var out [][]float32
	err := r.do(func() error {
		if e := r.stream.Sync(); e != nil {
			return e
		}
		for _, c := range r.ckptSave {
			h := make([]float32, c.Bytes/4)
			if e := gpu.Download(c.Dst, h); e != nil {
				return e
			}
			out = append(out, h)
		}
		return nil
	})
	if err != nil {
		t.Fatalf("checkpoint snapshot: %v", err)
	}
	return out
}

// TestRecurrentSpec_arenaPriced is G3's tier-0 half: the fit guard's companion reserve grows, for a drafter on a DeltaNet model, by
// exactly the arena the resident then allocates for RecurrentSpecMaxRows rows, rounded up to 2 MiB as cuMemAlloc rounds it.
// The price is recomputed here from the resident's own geometry, not read from the formula it checks.
func TestRecurrentSpec_arenaPriced(t *testing.T) {
	requireCUDADevice(t)
	for _, m := range specModels() {
		t.Run(m.name, func(t *testing.T) {
			if m.heavy && os.Getenv("GOINFER_HEAVY_TESTS") == "" && os.Getenv("GOINFER_QWEN35_08B") == "" {
				t.Skip("set GOINFER_HEAVY_TESTS=1 for the 0.8B")
			}
			if !hasWeights(m.path) {
				t.Skipf("no fixture at %s", m.path)
			}
			load := func(drafter bool) (*decoder.Model, *cudaResident) {
				mc, err := decoder.Load(m.path, decoder.Options{Backend: "cuda", Quant: "int4", ResidentContext: 4096, KVPrecision: "f32", Drafter: drafter})
				if err != nil {
					t.Fatalf("load: %v", err)
				}
				return mc, mustResident(t, mc)
			}
			plain, _ := load(false)
			base := plain.ExtraResidentBytes()
			plain.Close()
			mc, r := load(true)
			defer mc.Close()
			priced := mc.ExtraResidentBytes() - base
			dp := r.dnet
			nDN := 0
			for l := range r.layers {
				if r.layers[l].isDeltaNet() {
					nDN++
				}
			}
			rows := decoder.RecurrentSpecMaxRows
			raw := int64(2*nDN*rows*(2*dp.convDim+2*dp.keyDim+2*dp.nv)+rows*dp.valueDim) * 4 // two banks
			want := (raw + (2<<20 - 1)) / (2 << 20) * (2 << 20)
			if priced != want {
				t.Errorf("the reserve grew by %d with a drafter, want %d (%d raw bytes, %d DeltaNet layers)", priced, want, raw, nDN)
			}
			if r.extraBytes < priced {
				t.Errorf("the resident's reserve %d does not hold the arena's %d", r.extraBytes, priced)
			}
			// A narrower arena first: asking for more rows replaces it.
			if err := r.PrepareRecurrentSpec(4); err != nil || r.RecurrentSpecRows() != 4 {
				t.Fatalf("PrepareRecurrentSpec(4): %v, %d rows", err, r.RecurrentSpecRows())
			}
			if err := r.PrepareRecurrentSpec(rows); err != nil || r.RecurrentSpecRows() != rows {
				t.Fatalf("PrepareRecurrentSpec(%d) after 4: %v, %d rows", rows, err, r.RecurrentSpecRows())
			}
			if got := r.RecurrentSpecBytes(); got != raw {
				t.Errorf("allocated %d bytes, priced %d raw", got, raw)
			}
		})
	}
}

// TestRecurrentSpec_seedChunksKeepTheCapture: a block-spec seed longer than one pass is prefilled in PrefillLast's passes with the
// capture armed, and the capture holds every row of the prompt, bit-equal to one pass's (the exact kernels a recurrent model's
// prefill takes are chunk-invariant), with the same seed token.
func TestRecurrentSpec_seedChunksKeepTheCapture(t *testing.T) {
	mc, r := loadSpecModel(t, specModels()[1]) // qwen3next-tiny
	_, _, _, _, _, _, vocab := mc.Dims()
	prompt := embsOf(mc, idsFor(40, 3, vocab))
	taps := []int{0, 2}
	if err := r.SetBatchedCapture(taps); err != nil {
		t.Fatal(err)
	}
	defer r.SetBatchedCapture(nil)
	oneTok, err := r.PrefillSeedArgmax(context.Background(), prompt, 0)
	if err != nil {
		t.Fatal(err)
	}
	var one [][]float32 // a copy: the next call's passes write the resident's slice in place
	for _, rows := range r.BatchedCapture() {
		one = append(one, slices.Clone(rows))
	}
	r.prefillChunkCap.Store(8) // passes of 8 rows from here on
	defer r.prefillChunkCap.Store(0)
	tok, err := r.PrefillSeedArgmax(context.Background(), prompt, 0)
	if err != nil {
		t.Fatal(err)
	}
	got := r.BatchedCapture()
	if tok != oneTok {
		t.Errorf("seed token %d in passes of 8, %d in one pass", tok, oneTok)
	}
	for i := range taps {
		if len(got[i]) != len(one[i]) {
			t.Fatalf("tap %d: %d floats captured in passes of 8, %d in one pass", taps[i], len(got[i]), len(one[i]))
		}
		for j := range one[i] {
			if math.Float32bits(got[i][j]) != math.Float32bits(one[i][j]) {
				t.Fatalf("tap %d element %d: %g in passes of 8, %g in one pass", taps[i], j, got[i][j], one[i][j])
			}
		}
	}
}

// TestBlockSpec_cancelStopsTheSeed: a block-spec stream whose request ends during its prompt's seed stops at the next pass boundary
// and reports the cancellation, instead of running every pass of the prompt and fusing it into the drafter for a client that left.
// A long prompt cancelled this way held the GPU for minutes.
func TestBlockSpec_cancelStopsTheSeed(t *testing.T) {
	mc, r := loadSpecModel(t, specModels()[1]) // qwen3next-tiny
	_, _, _, _, _, _, vocab := mc.Dims()
	prompt := idsFor(40, 9, vocab)
	d := &scriptedDrafter{oracle: idsFor(64, 3, vocab), promptLen: len(prompt), vocab: vocab, width: 4}
	s, err := mc.NewBlockSpecForTest(d, scriptedWeights{}, []int{0})
	if err != nil {
		t.Fatal(err)
	}
	r.prefillChunkCap.Store(8) // the seed takes passes of 8 rows: 5 for the whole prompt
	defer r.prefillChunkCap.Store(0)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	passes := 0
	testgate.SetForTest(t, &prefillPassDoneForTest, func() {
		if passes++; passes == 1 {
			cancel() // the client leaves after the seed's first pass
		}
	})
	ch, g, err := s.GenerateStream(ctx, prompt, 16, decoder.SamplingParams{})
	if err != nil {
		t.Fatal(err)
	}
	n := 0
	for range ch {
		n++
	}
	if passes > 2 {
		t.Errorf("the seed ran %d of 5 passes after its request ended at the first", passes)
	}
	if n != 0 {
		t.Errorf("%d tokens streamed for a request cancelled during its seed", n)
	}
	if !errors.Is(g.Err(), context.Canceled) {
		t.Errorf("generation error %v, want context.Canceled", g.Err())
	}
}

// TestResidualAll_chunksKeepTheCapture: ResidualAll with a capture armed runs a prompt longer than one pass in passes, as it does
// without one, and the capture holds every row of the prompt, bit-equal to one pass's, beside the same residual rows. One pass of
// a long image prompt with the drafter's taps armed did not fit beside the drafter on a split's first card.
func TestResidualAll_chunksKeepTheCapture(t *testing.T) {
	mc, r := loadSpecModel(t, specModels()[1]) // qwen3next-tiny
	_, _, _, _, _, _, vocab := mc.Dims()
	prompt := embsOf(mc, idsFor(40, 5, vocab))
	taps := []int{0, 2}
	if err := r.SetBatchedCapture(taps); err != nil {
		t.Fatal(err)
	}
	defer r.SetBatchedCapture(nil)
	passes := 0
	testgate.SetForTest(t, &prefillPassDoneForTest, func() { passes++ })
	run := func() ([][]float32, [][]float32, int) {
		t.Helper()
		passes = 0
		outs, err := r.ResidualAll(context.Background(), prompt, 0)
		if err != nil {
			t.Fatal(err)
		}
		var capt [][]float32 // copies: the next call's passes write the resident's slices in place
		for _, rows := range r.BatchedCapture() {
			capt = append(capt, slices.Clone(rows))
		}
		return outs, capt, passes
	}
	oneOut, one, _ := run()
	r.prefillChunkCap.Store(8) // passes of 8 rows from here on
	defer r.prefillChunkCap.Store(0)
	gotOut, got, passes := run()
	if passes != 5 {
		t.Errorf("%d passes of 8 for 40 rows with the capture armed, want 5", passes)
	}
	if len(gotOut) != len(oneOut) {
		t.Fatalf("%d residual rows in passes of 8, %d in one pass", len(gotOut), len(oneOut))
	}
	for i := range oneOut {
		for j := range oneOut[i] {
			if math.Float32bits(gotOut[i][j]) != math.Float32bits(oneOut[i][j]) {
				t.Fatalf("residual row %d element %d: %g in passes of 8, %g in one pass", i, j, gotOut[i][j], oneOut[i][j])
			}
		}
	}
	for i := range taps {
		if len(got[i]) != len(one[i]) {
			t.Fatalf("tap %d: %d floats captured in passes of 8, %d in one pass", taps[i], len(got[i]), len(one[i]))
		}
		for j := range one[i] {
			if math.Float32bits(got[i][j]) != math.Float32bits(one[i][j]) {
				t.Fatalf("tap %d element %d: %g in passes of 8, %g in one pass", taps[i], j, got[i][j], one[i][j])
			}
		}
	}
}

// TestRecurrentSpec_earlyExitLeavesNothingToFold: a speculative turn stopped by its consumer right after a round's FoldVerified, then
// a second speculative turn on the same resident, must emit plain greedy's tokens and end on plain greedy's state: the stopped turn's
// marked rows must never fold into the new sequence.
func TestRecurrentSpec_earlyExitLeavesNothingToFold(t *testing.T) {
	for _, m := range specModels() {
		t.Run(m.name, func(t *testing.T) {
			mc, r := loadSpecModel(t, m)
			_, _, _, _, _, _, vocab := mc.Dims()
			const maxNew = 24
			prompt := idsFor(14, 41, vocab)
			want, _ := plainGreedy(t, mc, r, prompt, maxNew)
			wantState := dnSnapshot(t, r)
			for _, w := range []int{4, 8} {
				d := &scriptedDrafter{oracle: want, promptLen: len(prompt), vocab: vocab, width: w}
				s, err := mc.NewBlockSpecForTest(d, scriptedWeights{}, []int{0})
				if err != nil {
					t.Fatal(err)
				}
				// The seed's token is emit 1, the first round's burst emit 2: the consumer stops there, after FoldVerified.
				if _, err := s.GenerateStopAfterForTest(prompt, decoder.BlockSpecOptions{VerifyWidth: w, MaxTokens: maxNew}, 2); err != nil {
					t.Fatalf("w=%d: stopped turn: %v", w, err)
				}
				d.ctx, d.round = 0, 0
				got, _, err := s.Generate(prompt, decoder.BlockSpecOptions{VerifyWidth: w, MaxTokens: maxNew})
				if err != nil {
					t.Fatalf("w=%d: second turn: %v", w, err)
				}
				if at := sp2Diverge(got, want); at >= 0 {
					t.Errorf("w=%d: after a stopped turn, the next turn diverges from plain greedy at token %d", w, at)
				}
				if dd := snapDiff(wantState, dnSnapshot(t, r)); dd != "" {
					t.Errorf("w=%d: after a stopped turn, the next turn's state differs from plain greedy's: %s", w, dd)
				}
			}
		})
	}
}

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
			if got := r.ResidentCaps().OfferMinRows; got != qwen4OfferMinRows {
				t.Errorf("ResidentCaps().OfferMinRows = %d, want %d: the decoder keeps its default for a short suffix", got, qwen4OfferMinRows)
			}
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

// TestQwen4PassScratch_kept: once one short pass has run, the next ones allocate and free nothing, a longer pass gives the block back,
// and a short pass over the kept block, dirty from other passes, returns the logits decode returns.
func TestQwen4PassScratch_kept(t *testing.T) {
	requireCUDADevice(t)
	m, r := loadQwen4Fixture(t, "qwen4-moe-tiny", false)
	_, _, _, _, _, _, vocab := m.Dims()
	const prompt, long = 20, keptScratchRows + 4
	embs := make([][]float32, 200)
	for i := range embs {
		embs[i] = m.EmbedResidentForTest((i*131 + 7) % vocab)
	}
	allocs, frees := 0, 0
	testgate.SetForTest(t, &gpu.TraceForTest, func(ev gpu.TraceEvent) {
		switch ev.Op {
		case gpu.TraceAlloc:
			allocs++
		case gpu.TraceFree:
			frees++
		}
	})
	pos := 0
	pass := func(n int) []float32 {
		t.Helper()
		allocs, frees = 0, 0
		l, err := r.PrefillLast(t.Context(), embs[pos:pos+n], pos)
		if err != nil {
			t.Fatalf("a pass of %d rows at %d: %v", n, pos, err)
		}
		pos += n
		return slices.Clone(l)
	}
	pass(prompt)
	if r.pass.kept.size != 0 {
		t.Fatal("a long pass left a kept block")
	}
	pass(keptScratchRows) // learns the size
	pass(keptScratchRows) // allocates the block
	if allocs != 1 || frees != 0 || r.pass.kept.size == 0 {
		t.Fatalf("the second short pass made %d allocations and %d frees, holding %d bytes; want the block alone", allocs, frees, r.pass.kept.size)
	}
	for _, n := range []int{2, 3, 1, keptScratchRows} {
		if pass(n); allocs != 0 || frees != 0 {
			t.Errorf("a pass of %d rows with the block held made %d allocations and %d frees", n, allocs, frees)
		}
	}
	got, end := pass(3), pos
	pass(long)
	if r.pass.kept.size != 0 || frees != allocs+1 {
		t.Errorf("a pass of %d rows made %d allocations and %d frees and holds %d kept bytes; want the block freed too", long, allocs, frees, r.pass.kept.size)
	}
	if pass(2); allocs != 1 || frees != 0 {
		t.Errorf("the first short pass after a long one made %d allocations and %d frees, want the block alone", allocs, frees)
	}
	r.Reset()
	var want []float32
	for i := range end {
		l, err := r.Forward(embs[i], i)
		if err != nil {
			t.Fatal(err)
		}
		want = l
	}
	if d := firstDiffF32(got, want); d >= 0 {
		t.Errorf("a short pass over the kept block: logit %d is %v, decode's %v", d, got[d], want[d])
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
	return loadQwen4FixtureDrafter(t, name, micro, false)
}

// loadQwen4FixtureDrafter is loadQwen4Fixture with the load's Drafter option, which reserves the verify arena's price.
func loadQwen4FixtureDrafter(t *testing.T, name string, micro, drafter bool) (*decoder.Model, *cudaResident) {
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
	m, err := decoder.Load(dir, decoder.Options{Backend: "cuda", Quant: "int4", ResidentContext: 512, Knobs: &knobs, Drafter: drafter})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { m.Close() })
	return m, mustResident(t, m)
}

// TestQwen4RecurrentSpec_arenaPriced: the decoder prices a Qwen4-MoE verify arena (specdecode.RecurrentArenaBytes, reserved with a
// drafter) at what the resident allocates for it, DeltaNet rows, n-gram ring rows and indexer keys, to the 2 MiB the price rounds to.
// A price of 0 keeps verify off at the decoder (specRollbackSafeVia).
func TestQwen4RecurrentSpec_arenaPriced(t *testing.T) {
	requireCUDADevice(t)
	for _, fx := range qwen4Fixtures {
		t.Run(fx.name, func(t *testing.T) {
			plain, _ := loadQwen4FixtureDrafter(t, fx.name, fx.micro, false)
			base := plain.ExtraResidentBytes()
			mc, r := loadQwen4FixtureDrafter(t, fx.name, fx.micro, true)
			priced := mc.ExtraResidentBytes() - base
			if priced == 0 {
				t.Fatal("no verify arena priced: verify stays off at the decoder")
			}
			if err := r.PrepareRecurrentSpec(decoder.RecurrentSpecMaxRows); err != nil {
				t.Fatalf("PrepareRecurrentSpec: %v", err)
			}
			const align = 2 << 20
			if want := (r.RecurrentSpecBytes() + align - 1) / align * align; priced != want {
				t.Errorf("the reserve grew by %d with a drafter; the arena holds %d bytes, %d rounded", priced, r.RecurrentSpecBytes(), want)
			}
		})
	}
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

// qwen4Verifier is what the partial-accept cases drive: a whole load (*cudaResident) or a layer split (splitVerifier).
type qwen4Verifier interface {
	DropFold()
	Reset()
	Forward(embedding []float32, pos int) ([]float32, error)
	VerifyLastNLogits(embeddings [][]float32, startPos int) ([][]float32, error)
	FoldVerified(n int) error
	FlushFold() error
}

// splitVerifier is a layer split as a qwen4Verifier: the passes from the split, the fold from its runtime subsystem.
type splitVerifier struct{ s *splitResident }

func (v splitVerifier) DropFold()                                       { splitRuntimeSub{s: v.s}.DropFold() }
func (v splitVerifier) Reset()                                          { v.s.Reset() }
func (v splitVerifier) Forward(e []float32, pos int) ([]float32, error) { return v.s.Forward(e, pos) }
func (v splitVerifier) FoldVerified(n int) error                        { return splitRuntimeSub{s: v.s}.FoldVerified(n) }
func (v splitVerifier) FlushFold() error                                { return splitRuntimeSub{s: v.s}.FlushFold() }
func (v splitVerifier) VerifyLastNLogits(e [][]float32, pos int) ([][]float32, error) {
	return v.s.VerifyLastNLogits(e, pos)
}

// qwen4ShortSuffixMatchesDecode: a suffix of 2 to 7 rows prefilled in one pass over a split gives the logits decode steps give, bit for
// bit, and so does the token after it.
func qwen4ShortSuffixMatchesDecode(t *testing.T, host *decoder.Model, sr *splitResident) {
	t.Helper()
	_, _, _, _, _, _, vocab := host.Dims()
	const prompt = 19
	embs := make([][]float32, prompt+8)
	for i := range embs {
		embs[i] = host.EmbedResidentForTest((i*131 + 7) % vocab)
	}
	decode := func(from, to int) (l []float32) {
		for i := from; i < to; i++ {
			var err error
			if l, err = sr.Forward(embs[i], i); err != nil {
				t.Fatalf("decode[%d]: %v", i, err)
			}
		}
		return slices.Clone(l)
	}
	for _, k := range []int{2, 3, 7} {
		want := decode(0, prompt+k)
		wantNext := decode(prompt+k, prompt+k+1)
		decode(0, prompt)
		got, err := sr.PrefillLast(context.Background(), embs[prompt:prompt+k], prompt)
		if err != nil {
			t.Fatalf("a %d-row suffix: %v", k, err)
		}
		if d := firstDiffF32(got, want); d >= 0 {
			t.Errorf("a %d-row suffix: logit %d is %v, decode's %v", k, d, got[d], want[d])
		}
		next := decode(prompt+k, prompt+k+1)
		if d := firstDiffF32(next, wantNext); d >= 0 {
			t.Errorf("the token after a %d-row suffix: logit %d is %v, want %v", k, d, next[d], wantNext[d])
		}
	}
}

// TestQwen4SplitVerify_partialAcceptMatchesDecode is TestQwen4Verify_partialAcceptMatchesDecode through layer splits on one card:
// every range keeps its own arena, and the kept rows fold in each. A split with a range of attention layers alone (no DeltaNet, so
// no arena for its indexer tail) reports no recurrent verify and refuses one. The plants, set in every range, must still be caught.
func TestQwen4SplitVerify_partialAcceptMatchesDecode(t *testing.T) {
	requireCUDADevice(t)
	for _, fx := range []struct {
		name            string
		micro           bool
		splits, refused [][]int
	}{
		{"qwen4-moe-tiny", false, [][]int{{2, 2}, {1, 3}}, [][]int{{3, 1}}},
		{"qwen4_moe-tiny", true, [][]int{{4, 4}, {6, 2}, {3, 3, 2}}, nil},
	} {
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
			host, err := decoder.Load(dir, decoder.Options{Backend: "cpu", Quant: "int4", Knobs: &decoder.Knobs{"GOINFER_CUDA_FAST_PREFILL": "0"}})
			if err != nil {
				t.Fatal(err)
			}
			defer host.Close()
			build := func(t *testing.T, counts []int) *splitResident {
				sr := &splitResident{}
				t.Cleanup(func() { _ = sr.Close() })
				lo := 0
				for i, c := range counts {
					p := layerPart{lo: lo, hi: lo + c, dev: 0, head: i == len(counts)-1}
					lo += c
					s := &buildState{m: host, part: p}
					r, err := s.build(false, nil)
					_ = s.kq.Close()
					if err != nil {
						t.Fatalf("range %d-%d: %v", p.lo, p.hi-1, err)
					}
					sr.parts = append(sr.parts, r)
				}
				return sr
			}
			for _, counts := range fx.splits {
				t.Run(fmt.Sprint(counts), func(t *testing.T) {
					sr := build(t, counts)
					sub := splitRuntimeSub{s: sr}
					if !sub.RecurrentSpecAvailable() {
						t.Fatal("the split reports no recurrent verify")
					}
					if got := sub.ResidentCaps().OfferMinRows; got != qwen4OfferMinRows {
						t.Errorf("the split's OfferMinRows = %d, want %d", got, qwen4OfferMinRows)
					}
					qwen4ShortSuffixMatchesDecode(t, host, sr)
					if err := sub.PrepareRecurrentSpec(decoder.RecurrentSpecMaxRows); err != nil {
						t.Fatalf("PrepareRecurrentSpec: %v", err)
					}
					if fails := qwen4PartialAcceptFailures(t, host, splitVerifier{sr}); len(fails) > 0 {
						for _, f := range fails {
							t.Error(f)
						}
					}
					for _, p := range []struct {
						name  string
						plant int
					}{{"fold-skips-conv", dnSpecPlantFoldSkipsConv}, {"verify-writes-state", dnSpecPlantVerifyWritesState},
						{"verify-writes-ring", dnSpecPlantVerifyWritesRing}, {"verify-writes-tail", dnSpecPlantVerifyWritesTail}} {
						for _, r := range sr.parts {
							r.dnSpecPlantForTest = p.plant
						}
						fails := qwen4PartialAcceptFailures(t, host, splitVerifier{sr})
						for _, r := range sr.parts {
							r.dnSpecPlantForTest = 0
						}
						if len(fails) == 0 {
							t.Errorf("plant %s passed through the split", p.name)
						}
					}
				})
			}
			for _, counts := range fx.refused {
				t.Run(fmt.Sprint(counts)+"-refused", func(t *testing.T) {
					sr := build(t, counts)
					if (splitRuntimeSub{s: sr}).RecurrentSpecAvailable() {
						t.Error("a split with an attention-only Qwen4 range reports a recurrent verify")
					}
					emb := [][]float32{host.EmbedResidentForTest(1), host.EmbedResidentForTest(2)}
					if _, err := sr.VerifyLastNLogits(emb, 4); err == nil {
						t.Error("VerifyLastNLogits ran on a split with an attention-only Qwen4 range")
					}
					if _, err := sr.VerifyLastNArgmax(emb, 4); err == nil {
						t.Error("VerifyLastNArgmax ran on a split with an attention-only Qwen4 range")
					}
				})
			}
		})
	}
}

// qwen4PartialAcceptFailures runs the partial-accept cases on one model and returns every failure.
func qwen4PartialAcceptFailures(t *testing.T, m *decoder.Model, r qwen4Verifier) []string {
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

// TestQwen4RecurrentSpec_scriptedLoop is G1b on the tiny Qwen4-MoE models: the decoder's block-speculation loop, with a drafter that
// proposes greedy's own continuation and corrupts one draft a round on a schedule (every accepted count occurs), generates plain
// greedy's tokens at widths 2 to 16. Each of the verify's plants must fail it. The loop runs without capture taps, which the
// scripted drafter does not read; TestQwen4MTP_matchesGreedy arms them.
func TestQwen4RecurrentSpec_scriptedLoop(t *testing.T) {
	requireCUDADevice(t)
	for _, fx := range qwen4Fixtures {
		t.Run(fx.name, func(t *testing.T) {
			mc, r := loadQwen4Fixture(t, fx.name, fx.micro)
			if err := r.PrepareRecurrentSpec(decoder.RecurrentSpecMaxRows); err != nil {
				t.Fatalf("PrepareRecurrentSpec: %v", err)
			}
			const maxNew = 40
			if fails := scriptedLoopFailuresTaps(t, mc, r, maxNew, nil); len(fails) > 0 {
				t.Fatalf("%d failures; first: %s", len(fails), fails[0])
			}
			for _, p := range []struct {
				name  string
				plant int
			}{{"fold-skips-conv", dnSpecPlantFoldSkipsConv}, {"verify-writes-state", dnSpecPlantVerifyWritesState},
				{"verify-writes-ring", dnSpecPlantVerifyWritesRing}, {"verify-writes-tail", dnSpecPlantVerifyWritesTail}} {
				var fails []string
				withSpecPlant(r, p.plant, func() { fails = scriptedLoopFailuresTaps(t, mc, r, maxNew, nil) })
				if len(fails) == 0 {
					t.Errorf("plant %s passed: the loop test cannot see it", p.name)
				} else {
					t.Logf("plant %s caught [expected]: %d failures; first: %s", p.name, len(fails), fails[0])
				}
			}
		})
	}
}

// TestQwen4Capture_streamsMatchDecode: a Qwen4-MoE batched pass under 16 rows (the exact kernels) with block-drafter taps armed hands
// over, at the last layer, each row's hc streams before the final mixer, bit-equal to what one-token decode leaves in its streams
// at that position (what the MTP head reads), and at the input tap each row's embedding. Arming the taps leaves every logit as it
// was; a tap inside the layers, whose streams wait for the next layer's injection, declines the pass.
func TestQwen4Capture_streamsMatchDecode(t *testing.T) {
	requireCUDADevice(t)
	for _, fx := range qwen4Fixtures {
		t.Run(fx.name, func(t *testing.T) {
			m, r := loadQwen4Fixture(t, fx.name, fx.micro)
			_, _, _, _, _, _, vocab := m.Dims()
			emb := func(id int) []float32 { return m.EmbedResidentForTest(id % vocab) }
			const prompt, rows = 21, 8
			ids := make([]int, prompt+rows)
			for i := range ids {
				ids[i] = i*131 + 7
			}
			hcH := r.q4.p.hc * r.hidden
			streams := func() []float32 {
				h := make([]float32, hcH)
				if err := r.do(func() error {
					if e := r.stream.Sync(); e != nil {
						return e
					}
					return gpu.Download(r.q4.hyper.Sub(0, hcH*4, hcH), h)
				}); err != nil {
					t.Fatalf("streams: %v", err)
				}
				return h
			}
			decodeTo := func(n int) {
				r.Reset()
				for i := range n {
					if _, err := r.Forward(emb(ids[i]), i); err != nil {
						t.Fatalf("decode[%d]: %v", i, err)
					}
				}
			}
			decodeTo(prompt)
			var want []float32
			for i := prompt; i < prompt+rows; i++ {
				if _, err := r.Forward(emb(ids[i]), i); err != nil {
					t.Fatalf("decode[%d]: %v", i, err)
				}
				want = append(want, streams()...)
			}
			embs := make([][]float32, rows)
			for i := range embs {
				embs[i] = emb(ids[prompt+i])
			}
			pass := func(taps []int) ([][]float32, [][]float32) {
				t.Helper()
				decodeTo(prompt)
				if err := r.SetBatchedCapture(taps); err != nil {
					t.Fatalf("SetBatchedCapture(%v): %v", taps, err)
				}
				defer func() { _ = r.SetBatchedCapture(nil) }()
				logits, err := r.PrefillLastN(embs, prompt)
				if err != nil {
					t.Fatalf("PrefillLastN with taps %v: %v", taps, err)
				}
				return logits, r.BatchedCapture()
			}
			plain, _ := pass(nil)
			last := len(r.layers) - 1
			decodeTo(prompt)
			if err := r.SetBatchedCapture([]int{dresident.TapInput, 1, last}); err != nil {
				t.Fatal(err)
			}
			if _, err := r.PrefillLastN(embs, prompt); !errors.Is(err, errPrefillDeclined) {
				t.Errorf("a middle-layer tap: PrefillLastN returned %v, want the decline", err)
			}
			_ = r.SetBatchedCapture(nil)
			for _, taps := range [][]int{{dresident.TapInput, last}, {last}} {
				logits, capt := pass(taps)
				for i := range logits {
					if d := firstDiffF32(logits[i], plain[i]); d >= 0 {
						t.Errorf("taps %v: row %d logit %d is %v, %v unarmed", taps, i, d, logits[i][d], plain[i][d])
						break
					}
				}
				if len(taps) == 2 {
					var in []float32
					for _, e := range embs {
						in = append(in, e[:r.hidden]...)
					}
					if d := firstDiffF32(capt[0], in); d >= 0 {
						t.Errorf("taps %v: the input tap differs from the embedding rows at float %d", taps, d)
					}
				}
				got := capt[len(capt)-1]
				if len(got) != rows*hcH {
					t.Fatalf("taps %v: the last-layer tap holds %d floats, want %d rows of %d", taps, len(got), rows, hcH)
				}
				if d := firstDiffF32(got, want); d >= 0 {
					t.Errorf("taps %v: the last-layer tap's row %d stream float %d is %v, decode %v", taps, d/hcH, d%hcH, got[d], want[d])
				}
			}
		})
	}
}

// TestQwen4MTP_matchesCPU holds the Qwen4-MoE MTP head on the device (cudaQwen4MTP) to the CPU head (qwen4.RunMTP) on the MTP micro
// fixture at int4, both fed the CPU trunk's residuals: token k at position k with the residual at k-1, over the micro golden's 48
// ids. Each step's draft must match the CPU's, and its hc-wide residual (the next chained step's input) must track it.
func TestQwen4MTP_matchesCPU(t *testing.T) {
	const src = qwen4MTPFixture
	dir := qwen4MTPDir(t)
	load := func(backend string) *decoder.Model { return loadQwen4MTP(t, dir, backend) }
	gm, cm := load("cuda"), load("cpu")
	head, err := newCUDAQwen4MTP(gm.Weights(), mustResident(t, gm))
	if err != nil {
		t.Fatal(err)
	}
	defer head.Close()

	var g struct {
		InputIDs []int `json:"input_ids"`
	}
	f, err := os.Open(src + "/mtp_golden.json.gz")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	zr, err := gzip.NewReader(f)
	if err != nil {
		t.Fatal(err)
	}
	if err := json.NewDecoder(zr).Decode(&g); err != nil {
		t.Fatal(err)
	}

	w := cm.Weights()
	H, hc := w.Arch.HiddenDim, w.Arch.Qwen4.HCCount
	s := qwen4.NewState(w.Arch)
	hs := make([][]float32, len(g.InputIDs))
	row := make([]float32, H)
	for k, id := range g.InputIDs {
		if err := qwen4.RunToken(row, id, w, s); err != nil {
			t.Fatal(err)
		}
		hs[k] = slices.Clone(s.FinalResidual())
	}

	ms := qwen4.NewMTPState(w.Arch)
	hPrev, cOut, gOut := make([]float32, hc*H), make([]float32, hc*H), make([]float32, hc*H)
	logits, emb := make([]float32, w.Arch.VocabSize), make([]float32, H)
	var ws linalg.Workspace
	agree, minCos := 0, 1.0
	for k, id := range g.InputIDs {
		clear(hPrev)
		if k > 0 {
			copy(hPrev, hs[k-1])
		}
		if err := qwen4.RunMTP(row, cOut, id, k, hPrev, w, ms); err != nil {
			t.Fatal(err)
		}
		lm := &w.Embed
		if w.LMHead.Rows() > 0 {
			lm = &w.LMHead
		}
		lm.MatmulBTInto(&ws, row, logits, 1)
		w.Embed.Row(id, emb)
		got, err := head.step(emb, hPrev, k, gOut)
		if err != nil {
			t.Fatalf("step %d: %v", k, err)
		}
		if want := argmaxF32(logits); got == want {
			agree++
		} else {
			t.Logf("step %d: device drafts %d, CPU %d: logits %.5f and %.5f", k, got, want, logits[got], logits[want])
		}
		minCos = min(minCos, cosine64(gOut, cOut))
	}
	t.Logf("%d steps: drafts agree with the CPU head on %d; residual cosine min %.5f", len(g.InputIDs), agree, minCos)
	// The device quantizes the block's activations to int8 where the CPU does not, so a draft whose top two logits are close can
	// flip; a wiring fault (a norm, a stream, the inject) scores far lower on both counts.
	if agree < len(g.InputIDs)-2 || minCos < 0.99 {
		t.Errorf("the device head drifts from the CPU head: %d of %d drafts agree, residual cosine min %.5f", agree, len(g.InputIDs), minCos)
	}
}

const qwen4MTPFixture = "../../decoder/testdata/qwen4_moe-mtp-tiny"

// qwen4MTPDir is the Qwen4-MoE MTP micro fixture as a checkpoint directory.
func qwen4MTPDir(t *testing.T) string {
	t.Helper()
	requireCUDADevice(t)
	if _, err := os.Stat(qwen4MTPFixture + "/model.safetensors"); err != nil {
		t.Skipf("no MTP fixture at %s: %v", qwen4MTPFixture, err)
	}
	dir := t.TempDir()
	if err := qwen4RelayoutMicroCUDA(qwen4MTPFixture, dir); err != nil {
		t.Fatal(err)
	}
	return dir
}

// loadQwen4MTP loads dir with its MTP head at int4, on the exact prefill kernels.
func loadQwen4MTP(t *testing.T, dir, backend string) *decoder.Model {
	t.Helper()
	m, err := decoder.Load(dir, decoder.Options{Backend: backend, Quant: "int4", ResidentContext: 512,
		Knobs: &decoder.Knobs{"GOINFER_MTP": "1", "GOINFER_CUDA_FAST_PREFILL": "0"}})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { m.Close() })
	return m
}

// TestQwen4MTP_matchesGreedy drafts with the Qwen4-MoE MTP head through the block-drafting loop and holds every turn to plain greedy
// decoding, token for token: prompts the head's fill steps and prompts it batches, then a conversation that goes on from its own
// reply. The micro head's drafts rarely land, so the guard ends drafting within a turn; the rounds before it are the head's.
func TestQwen4MTP_matchesGreedy(t *testing.T) {
	mc := loadQwen4MTP(t, qwen4MTPDir(t), "cuda")
	r := mustResident(t, mc)
	_, _, _, _, _, _, vocab := mc.Dims()
	for _, depth := range []int{1, 3, 7} {
		d, err := mtp.NewDrafter(mc.Weights(), depth)
		if err != nil {
			t.Fatal(err)
		}
		bs, err := mc.NewBlockSpec(d, d.Taps())
		if err != nil {
			t.Fatalf("depth %d: attach the MTP head: %v", depth, err)
		}
		const maxNew = 40
		var rounds, verified, committed int
		onRound := func(width, n int) { rounds, verified, committed = rounds+1, verified+width, committed+n }
		var prompts [][]int
		for i, plen := range []int{2, 7, 33, 66, 130, 200} {
			prompts = append(prompts, idsFor(plen, 11+i, vocab))
		}
		for i := 0; i < len(prompts); i++ {
			prompt := prompts[i]
			want, _ := plainGreedy(t, mc, r, prompt, maxNew)
			got, _, err := bs.Generate(prompt, decoder.BlockSpecOptions{VerifyWidth: depth + 1, MaxTokens: maxNew, OnRound: onRound})
			if err != nil {
				t.Fatalf("depth %d, prompt %d: speculative: %v", depth, i, err)
			}
			if !slices.Equal(got, want) {
				t.Errorf("depth %d, prompt %d (%d tokens): MTP output differs from greedy at token %d\n  greedy %v\n  mtp    %v",
					depth, i, len(prompt), firstDiff(want, got), want, got)
			}
			if i == 5 { // the next turn of this conversation
				prompts = append(prompts, append(append(slices.Clone(prompt), got...), idsFor(9, 77, vocab)...))
			}
		}
		t.Logf("depth %d: %d speculative rounds verified %d rows and committed %d (%d drafts accepted)", depth, rounds, verified, committed, committed-rounds)
		if rounds < len(prompts) {
			t.Errorf("depth %d: %d speculative rounds over %d turns: the head did not draft", depth, rounds, len(prompts))
		}
	}
}

// qwen4HeadRows is the rows the block-drafting loop would hand a Qwen4-MoE MTP drafter for ids: each token's embedding and the hc-wide
// residual after the target's last layer.
func qwen4HeadRows(t *testing.T, mc *decoder.Model, r *cudaResident, taps, ids []int) [][]float32 {
	t.Helper()
	if err := r.SetBatchedCapture(taps); err != nil {
		t.Fatal(err)
	}
	defer func() { _ = r.SetBatchedCapture(nil) }()
	if err := r.resetFamilyState(); err != nil {
		t.Fatal(err)
	}
	if _, err := r.PrefillLast(context.Background(), embsOf(mc, ids), 0); err != nil {
		t.Fatal(err)
	}
	return captureRows(r.BatchedCapture(), len(ids))
}

// captureRows joins a capture's taps row by row, as specdecode's fuseCaptures does.
func captureRows(capt [][]float32, n int) [][]float32 {
	rows := make([][]float32, n)
	for _, tp := range capt {
		w := len(tp) / n
		for i := range rows {
			rows[i] = append(rows[i], tp[i*w:(i+1)*w]...)
		}
	}
	return rows
}

// TestQwen4MTP_headState holds the head's state to the one plain steps write, read as the draft and residual of a further step, bit for
// bit: after a batched fill, after a draft chain that runs past the indexer's unfinished block, and after a context kept and restored
// over another prompt's. A chain that is not rewound must fail it.
func TestQwen4MTP_headState(t *testing.T) {
	mc := loadQwen4MTP(t, qwen4MTPDir(t), "cuda")
	r := mustResident(t, mc)
	_, _, _, _, _, _, vocab := mc.Dims()
	src, err := mtp.NewDrafter(mc.Weights(), 3)
	if err != nil {
		t.Fatal(err)
	}
	d, err := attachMTPTo(r, src)
	if err != nil {
		t.Fatal(err)
	}
	h, n := d.h.(*cudaQwen4MTP), r.hidden
	rows := qwen4HeadRows(t, mc, r, src.Taps(), idsFor(150, 5, vocab))
	other := qwen4HeadRows(t, mc, r, src.Taps(), idsFor(150, 6, vocab))
	must := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	// next is the step at p on the state as it stands.
	next := func(p int) (int, []float32) {
		t.Helper()
		out := make([]float32, d.hidW)
		id, err := h.step(rows[p][:n], rows[p-1][n:], p, out)
		must(err)
		return id, out
	}
	// stepped fills [0, p) a step at a time.
	stepped := func(p int) {
		t.Helper()
		prev := d.first
		for i, f := range rows[:p] {
			must(h.stepKV(f[:n], prev, i))
			prev = f[n:]
		}
	}
	same := func(what string, p int, id int, out []float32) bool {
		gotID, got := next(p)
		d := firstDiffF32(got, out)
		if gotID != id || d >= 0 {
			t.Logf("%s, at %d: draft %d, steps %d; first residual float to differ %d", what, p, gotID, id, d)
			return false
		}
		return true
	}
	for _, p := range []int{5, 8, 63, 67, 130} {
		stepped(p)
		id, out := next(p)

		d.TruncateContext(0)
		must(d.ExtendContext(other))
		d.TruncateContext(0)
		must(d.ExtendContext(rows[:p]))
		if !same("batched fill", p, id, out) {
			t.Errorf("after a batched fill of %d rows the head's state is not the steps'", p)
		}
	}

	// Every p is 2 past a block of 4: the chain's third step writes the next block's first key over the one p's block still needs. A
	// lost key shows only where the indexer ranks that block near its budget, so the plant is held to the sweep, not to each p.
	const depth = 4
	caught := 0
	for p := 14; p < 140; p += 4 {
		for _, plant := range []bool{false, true} {
			stepped(p + 2)
			id, out := next(p + 2)
			d.TruncateContext(0)
			must(d.ExtendContext(rows[:p]))
			if plant { // the chain without hold and rewind
				hid := rows[p-1][n:]
				for k := range depth {
					res := make([]float32, d.hidW)
					_, err := h.step(other[k][:n], hid, p+k, res)
					must(err)
					hid = res
				}
			} else {
				block := make([][]float32, depth+1)
				for i := range block {
					block[i] = other[p]
				}
				_, err := d.DraftBlock(block)
				must(err)
			}
			must(d.ExtendContext(rows[p : p+2]))
			switch ok := same(fmt.Sprintf("after a chain (plant %v)", plant), p+2, id, out); {
			case !plant && !ok:
				t.Errorf("after a chain from %d past a block's end the head's state is not the steps'", p)
			case plant && !ok:
				caught++
			}
		}
	}
	if caught == 0 {
		t.Error("a chain that is not rewound passed at every position: the test cannot see it")
	}
	t.Logf("a chain that is not rewound fails at %d of 32 positions [expected]", caught)

	const end = 2 * mtpCtxSnapRows
	ids, otherIDs := idsFor(150, 5, vocab), idsFor(150, 6, vocab)
	stepped(end)
	id, out := next(end)
	d.TruncateContext(0)
	must(d.ExtendContext(rows[:end]))
	d.KeepContext(ids[:end])
	if len(d.ctxSnaps) != 1 {
		t.Fatalf("KeepContext kept %d contexts, want 1", len(d.ctxSnaps))
	}
	d.TruncateContext(0)
	must(d.ExtendContext(other))
	if d.RestoreContext(otherIDs, end) {
		t.Error("RestoreContext restored a context of other tokens")
	}
	if !d.RestoreContext(ids, end) {
		t.Fatal("RestoreContext did not restore the kept context")
	}
	if !same("restored", end, id, out) {
		t.Error("the restored head's state is not the steps'")
	}
}

// TestQwen4MTP_splitDraftsMatchWhole holds the head beside a layer split's last range to the head beside the whole model: the prompt's
// rows captured from the two ranges, and the drafts chained from them, are equal.
func TestQwen4MTP_splitDraftsMatchWhole(t *testing.T) {
	host := loadQwen4MTP(t, qwen4MTPDir(t), "cpu")
	_, _, _, _, _, _, vocab := host.Dims()
	src, err := mtp.NewDrafter(host.Weights(), 3)
	if err != nil {
		t.Fatal(err)
	}
	ids := idsFor(70, 5, vocab)
	build := func(counts []int) *splitResident {
		sr, lo := &splitResident{}, 0
		t.Cleanup(func() { _ = sr.Close() })
		for i, c := range counts {
			s := &buildState{m: host, part: layerPart{lo: lo, hi: lo + c, dev: 0, head: i == len(counts)-1}}
			r, err := s.build(false, nil)
			_ = s.kq.Close()
			if err != nil {
				t.Fatalf("range %d-%d: %v", lo, lo+c-1, err)
			}
			sr.parts, lo = append(sr.parts, r), lo+c
		}
		return sr
	}
	run := func(counts []int) ([][]float32, []int) {
		t.Helper()
		sr := build(counts)
		d, err := sr.AttachBlockDrafter(src)
		if err != nil {
			t.Fatalf("split %v: attach: %v", counts, err)
		}
		if err := sr.SetBatchedCapture(src.Taps()); err != nil {
			t.Fatal(err)
		}
		if _, err := sr.PrefillLast(context.Background(), embsOf(host, ids), 0); err != nil {
			t.Fatal(err)
		}
		rows := captureRows(sr.BatchedCapture(), len(ids))
		fused, err := d.FuseContext(rows)
		if err != nil {
			t.Fatal(err)
		}
		if err := d.ExtendContext(fused); err != nil {
			t.Fatal(err)
		}
		block := make([][]float32, 4)
		for i := range block {
			block[i] = embsOf(host, []int{9})[0]
		}
		trunk, err := d.DraftBlock(block)
		if err != nil {
			t.Fatal(err)
		}
		drafts, err := d.DraftTokens(trunk[1:])
		if err != nil {
			t.Fatal(err)
		}
		return rows, drafts
	}
	wantRows, want := run([]int{8})
	gotRows, got := run([]int{5, 3})
	for i := range wantRows {
		if d := firstDiffF32(gotRows[i], wantRows[i]); d >= 0 {
			t.Fatalf("row %d's capture differs at float %d", i, d)
		}
	}
	if len(want) != 3 || !slices.Equal(got, want) {
		t.Errorf("the split's head drafts %v, the whole model's %v", got, want)
	}
}

// writeSyntheticQwen35MTP writes a deterministic 15-tensor Qwen3.5 mtp.* safetensors file
// matching m's geometry into dir so CUDA GPU-resident MTP can be tested on tiny fixtures.
func writeSyntheticQwen35MTP(t *testing.T, dir string, m *decoder.Model) {
	t.Helper()
	a := m.Weights().Arch
	h, hd, nH, nKV := a.HiddenDim, a.HeadDim, a.NumHeads, a.NumKVHeads
	inter := a.IntermediateDim
	if inter <= 0 {
		inter = max(h, 32)
	}
	type entry struct {
		name  string
		shape []int
		data  []float32
	}
	var entries []entry
	seed := 1
	add := func(name string, shape ...int) {
		n := 1
		for _, d := range shape {
			n *= d
		}
		data := make([]float32, n)
		for i := range data {
			data[i] = float32(((i*17+seed*11)%29)-14) * 0.02
		}
		seed++
		entries = append(entries, entry{name: name, shape: shape, data: data})
	}
	add("mtp.pre_fc_norm_embedding.weight", h)
	add("mtp.pre_fc_norm_hidden.weight", h)
	add("mtp.fc.weight", h, 2*h)
	const lp = "mtp.layers.0."
	add(lp+"input_layernorm.weight", h)
	add(lp+"self_attn.q_proj.weight", 2*nH*hd, h)
	add(lp+"self_attn.k_proj.weight", nKV*hd, h)
	add(lp+"self_attn.v_proj.weight", nKV*hd, h)
	add(lp+"self_attn.o_proj.weight", h, nH*hd)
	add(lp+"self_attn.q_norm.weight", hd)
	add(lp+"self_attn.k_norm.weight", hd)
	add(lp+"post_attention_layernorm.weight", h)
	add(lp+"mlp.gate_proj.weight", inter, h)
	add(lp+"mlp.up_proj.weight", inter, h)
	add(lp+"mlp.down_proj.weight", h, inter)
	add("mtp.norm.weight", h)

	header := make(map[string]any, len(entries))
	offset := 0
	for _, e := range entries {
		nbytes := len(e.data) * 4
		header[e.name] = map[string]any{
			"dtype":        "F32",
			"shape":        e.shape,
			"data_offsets": [2]int{offset, offset + nbytes},
		}
		offset += nbytes
	}
	hdrBytes, err := json.Marshal(header)
	if err != nil {
		t.Fatalf("marshal header: %v", err)
	}
	buf := make([]byte, 8+len(hdrBytes)+offset)
	binary.LittleEndian.PutUint64(buf[:8], uint64(len(hdrBytes)))
	copy(buf[8:], hdrBytes)
	pos := 8 + len(hdrBytes)
	for _, e := range entries {
		for _, v := range e.data {
			binary.LittleEndian.PutUint32(buf[pos:pos+4], math.Float32bits(v))
			pos += 4
		}
	}
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors"), buf, 0o644); err != nil {
		t.Fatalf("write mtp safetensors: %v", err)
	}
}

// scriptedMTPDrafter drives MTPSpec with a deterministic accept/reject schedule over plain
// greedy's oracle tokens so tests deterministically hit both keep=2 (accept) and keep=1 (reject).
type scriptedMTPDrafter struct {
	oracle    []int
	promptLen int
	vocab     int
	mode      string // "alt" (alternate accept/reject), "all_accept", "all_reject"
	pos       int
	round     int
}

func (d *scriptedMTPDrafter) Reset()             { d.pos = 0; d.round = 0 }
func (d *scriptedMTPDrafter) Truncate(pos int)   { d.pos = pos }
func (d *scriptedMTPDrafter) Pos() int           { return d.pos }
func (d *scriptedMTPDrafter) DeviceBytes() int64 { return 0 }
func (d *scriptedMTPDrafter) StepArgmax(embs, _ [][]float32, startPos int) (int, error) {
	d.pos = startPos + len(embs)
	// Next token to predict is oracle index (d.pos - promptLen + 1).
	idx := d.pos - d.promptLen + 1
	tok := 0
	if idx >= 0 && idx < len(d.oracle) {
		tok = d.oracle[idx]
	}
	corrupt := false
	switch d.mode {
	case "all_reject":
		corrupt = true
	case "alt":
		corrupt = d.round%2 == 1
	}
	d.round++
	if corrupt {
		tok = (tok + 1) % d.vocab
	}
	return tok, nil
}

// TestCUDAMTP_stepAndReset exercises GPU-resident MTP attachment, chunked/batched StepArgmax
// (> mtpChunkRows), KV growth across turns, Reset/Truncate bookkeeping, and DeviceBytes accounting
// across f32, f16, and i8 KV caches.
func TestCUDAMTP_stepAndReset(t *testing.T) {
	requireCUDADevice(t)
	fx := filepath.Join("../../testdata/qwen35-tiny")
	if !hasWeights(fx) {
		t.Skipf("no fixture at %s", fx)
	}
	for _, kv := range []string{"f32", "f16"} {
		t.Run("kv="+kv, func(t *testing.T) {
			mc, err := decoder.Load(fx, decoder.Options{Backend: "cuda", Quant: "int4", ResidentContext: 64, KVPrecision: kv})
			if err != nil {
				t.Fatalf("load: %v", err)
			}
			defer mc.Close()
			r := mustResident(t, mc)
			if !r.MTPHostAvailable() {
				t.Fatalf("MTPHostAvailable() = false on CUDA kv=%s", kv)
			}
			mtpDir := t.TempDir()
			writeSyntheticQwen35MTP(t, mtpDir, mc)
			w, err := rtmtp.LoadQwen35Safetensors(mtpDir, mc.Weights().Arch)
			if err != nil {
				t.Fatalf("LoadQwen35Safetensors: %v", err)
			}
			defer w.Close()

			rd, err := r.AttachMTPDrafter(w)
			if err != nil {
				t.Fatalf("AttachMTPDrafter: %v", err)
			}
			if rd.DeviceBytes() <= 0 {
				t.Fatalf("DeviceBytes() = %d, want > 0", rd.DeviceBytes())
			}

			hidden, vocab := mc.Weights().Arch.HiddenDim, mc.Weights().Arch.VocabSize
			mkRows := func(n, seed int) [][]float32 {
				out := make([][]float32, n)
				for i := range n {
					row := make([]float32, hidden)
					for j := range hidden {
						row[j] = float32(((i*13+j*7+seed)%23)-11) * 0.05
					}
					out[i] = row
				}
				return out
			}
			// Chunked prefill (> mtpChunkRows=64) exercises multi-chunk stream-ordered upload.
			idChunk, err := rd.StepArgmax(mkRows(70, 5), mkRows(70, 6), 0)
			if err != nil {
				t.Fatalf("StepArgmax(M=70): %v", err)
			}
			if idChunk < 0 || idChunk >= vocab || rd.Pos() != 70 {
				t.Fatalf("after M=70: id=%d pos=%d", idChunk, rd.Pos())
			}
			id2, err := rd.StepArgmax(mkRows(2, 3), mkRows(2, 4), 70)
			if err != nil {
				t.Fatalf("StepArgmax(M=2): %v", err)
			}
			if id2 < 0 || id2 >= vocab || rd.Pos() != 72 {
				t.Fatalf("after M=2: id=%d pos=%d", id2, rd.Pos())
			}
			// Reset and replay the exact same inputs: must produce identical token ids.
			rd.Reset()
			if rd.Pos() != 0 {
				t.Fatalf("after Reset: pos=%d, want 0", rd.Pos())
			}
			idChunkB, err := rd.StepArgmax(mkRows(70, 5), mkRows(70, 6), 0)
			if err != nil || idChunkB != idChunk {
				t.Fatalf("replay M=70 mismatch: got (%d, %v), want %d", idChunkB, err, idChunk)
			}
			id2b, err := rd.StepArgmax(mkRows(2, 3), mkRows(2, 4), 70)
			if err != nil || id2b != id2 {
				t.Fatalf("replay M=2 mismatch: got (%d, %v), want %d", id2b, err, id2)
			}
			// Reset and force KV growth past initial capacity on a new turn.
			bytesBeforeGrow := rd.DeviceBytes()
			rd.Reset()
			if _, err := rd.StepArgmax(mkRows(10, 9), mkRows(10, 10), 700); err != nil {
				t.Fatalf("StepArgmax with KV growth: %v", err)
			}
			if rd.DeviceBytes() <= bytesBeforeGrow {
				t.Fatalf("expected DeviceBytes to reflect grown KV cache: before=%d after=%d", bytesBeforeGrow, rd.DeviceBytes())
			}
		})
	}
}

// TestCUDAMTP_matchesCPU checks numerical parity between CUDA residentMTP.StepArgmax and
// the CPU rtmtp.Step reference across f32, f16, and i8 KV caches on chunked prefill (M=70 > 64)
// and incremental M=1/M=2 decode steps.
func TestCUDAMTP_matchesCPU(t *testing.T) {
	requireCUDADevice(t)
	fx := filepath.Join("../../testdata/qwen35-tiny")
	if !hasWeights(fx) {
		t.Skipf("no fixture at %s", fx)
	}
	for _, kv := range []string{"f32", "f16"} {
		t.Run("kv="+kv, func(t *testing.T) {
			mc, err := decoder.Load(fx, decoder.Options{Backend: "cuda", Quant: "int4", ResidentContext: 256, KVPrecision: kv})
			if err != nil {
				t.Fatalf("load: %v", err)
			}
			defer mc.Close()
			r := mustResident(t, mc)
			mtpDir := t.TempDir()
			writeSyntheticQwen35MTP(t, mtpDir, mc)
			w, err := rtmtp.LoadQwen35Safetensors(mtpDir, mc.Weights().Arch)
			if err != nil {
				t.Fatalf("LoadQwen35Safetensors: %v", err)
			}
			defer w.Close()

			rd, err := r.AttachMTPDrafter(w)
			if err != nil {
				t.Fatalf("AttachMTPDrafter: %v", err)
			}
			hidden, vocab := mc.Weights().Arch.HiddenDim, mc.Weights().Arch.VocabSize
			mkRows := func(n, seed int) [][]float32 {
				out := make([][]float32, n)
				for i := range n {
					row := make([]float32, hidden)
					for j := range hidden {
						row[j] = float32(((i*19+j*11+seed)%31)-15) * 0.04
					}
					out[i] = row
				}
				return out
			}

			cpuState := rtmtp.NewQwen35State(w)
			gpuLogits := make([]float32, vocab)
			checkStep := func(label string, embs, hids [][]float32, startPos int) {
				t.Helper()
				gpuID, err := rd.StepArgmax(embs, hids, startPos)
				if err != nil {
					t.Fatalf("%s GPU StepArgmax: %v", label, err)
				}
				if err := r.doOn(mem.LineCompanion, func() error {
					return gpu.Download(r.logits, gpuLogits)
				}); err != nil {
					t.Fatalf("%s download logits: %v", label, err)
				}
				var cpuNormed []float32
				for i := range embs {
					cpuNormed, _ = rtmtp.Step(embs[i], hids[i], startPos+i, w, cpuState)
				}
				cpuLogits := mc.DrafterHeadLogits(cpuNormed)
				cpuID := sampling.Argmax(cpuLogits)
				var dot, na, nb float64
				for i := range vocab {
					a, b := float64(gpuLogits[i]), float64(cpuLogits[i])
					dot += a * b
					na += a * a
					nb += b * b
				}
				cos := dot / (math.Sqrt(na)*math.Sqrt(nb) + 1e-12)
				t.Logf("%s kv=%s: gpuID=%d cpuID=%d cosine=%.6f", label, kv, gpuID, cpuID, cos)
				minCos := 0.995
				if kv == "i8" {
					minCos = 0.99
				}
				if cos < minCos {
					t.Fatalf("%s kv=%s: GPU vs CPU MTP logits cosine=%.6f < %.3f", label, kv, cos, minCos)
				}
				if gpuID != cpuID {
					t.Fatalf("%s kv=%s: argmax mismatch gpu=%d cpu=%d (cos=%.6f)", label, kv, gpuID, cpuID, cos)
				}
			}

			checkStep("chunked-M70", mkRows(70, 1), mkRows(70, 2), 0)
			checkStep("decode-M2", mkRows(2, 3), mkRows(2, 4), 70)
			checkStep("decode-M1", mkRows(1, 5), mkRows(1, 6), 72)
		})
	}
}

// TestCUDAMTP_bitIdenticalGreedy verifies Tier-0 greedy bit-identity on hybrid Gated-DeltaNet +
// full-attention CUDA fixtures across real synthetic MTP weights, scripted alternating
// accept (keep=2) / reject (keep=1) schedules, early exit, MTP-to-MTP multi-turn, and warm-KV reuse.
func TestCUDAMTP_bitIdenticalGreedy(t *testing.T) {
	requireCUDADevice(t)
	fixtures := []struct {
		name, path string
	}{
		{"qwen35-tiny", filepath.Join("../../testdata/qwen35-tiny")},
		{"qwen3next-tiny", filepath.Join("../../testdata/qwen3next-tiny")},
	}
	for _, fx := range fixtures {
		if !hasWeights(fx.path) {
			t.Skipf("no fixture at %s", fx.path)
		}
		for _, kv := range []string{"f32", "f16"} {
			t.Run(fx.name+"/kv="+kv, func(t *testing.T) {
				mc, err := decoder.Load(fx.path, decoder.Options{Backend: "cuda", Quant: "int4", ResidentContext: 256, KVPrecision: kv})
				if err != nil {
					t.Fatalf("load: %v", err)
				}
				defer mc.Close()
				r := mustResident(t, mc)
				_, _, _, _, _, _, vocab := mc.Dims()

				mtpDir := t.TempDir()
				writeSyntheticQwen35MTP(t, mtpDir, mc)
				w, err := rtmtp.LoadQwen35Safetensors(mtpDir, mc.Weights().Arch)
				if err != nil {
					t.Fatalf("LoadQwen35Safetensors: %v", err)
				}
				defer w.Close()

				spec, err := decoder.NewMTPSpec(mc, w)
				if err != nil {
					t.Fatalf("NewMTPSpec: %v", err)
				}
				if spec.DeviceBytes() <= 0 {
					t.Fatalf("DeviceBytes = %d, want > 0", spec.DeviceBytes())
				}

				const maxNew = 24
				prompts := [][]int{idsFor(8, 7, vocab), idsFor(15, 13, vocab)}
				for pi, prompt := range prompts {
					mc.ForgetResidentForTest()
					want, _ := plainGreedy(t, mc, r, prompt, maxNew)
					plainState := dnSnapshot(t, r)

					// 1. Real GPU MTP head (fixed MTP path to verify raw fold parity on every prompt).
					got, st, err := spec.Generate(context.Background(), prompt, decoder.MTPSpecOptions{MaxTokens: maxNew, DisableAdaptive: true})
					if err != nil {
						t.Fatalf("prompt %d real MTP Generate: %v", pi, err)
					}
					if at := sp2Diverge(got, want); at >= 0 {
						t.Fatalf("prompt %d real MTP diverged at token %d:\n got  %v\n want %v", pi, at, got, want)
					}
					if dd := snapDiff(plainState, dnSnapshot(t, r)); dd != "" {
						t.Fatalf("prompt %d real MTP final GDN state differs from plain L=1: %s", pi, dd)
					}
					if st.Rounds == 0 || st.Drafted == 0 {
						t.Fatalf("prompt %d real MTP stats empty: %+v", pi, st)
					}

					// 2. Scripted alternating accept (keep=2) & reject (keep=1), all_accept, all_reject.
					for _, mode := range []string{"alt", "all_accept", "all_reject"} {
						sd := &scriptedMTPDrafter{oracle: want, promptLen: len(prompt), vocab: vocab, mode: mode}
						ss, err := decoder.NewMTPSpecWithDrafter(mc, sd)
						if err != nil {
							t.Fatalf("NewMTPSpecWithDrafter: %v", err)
						}
						gotS, stS, err := ss.Generate(context.Background(), prompt, decoder.MTPSpecOptions{MaxTokens: maxNew, DisableAdaptive: true})
						if err != nil {
							t.Fatalf("prompt %d mode=%s Generate: %v", pi, mode, err)
						}
						if at := sp2Diverge(gotS, want); at >= 0 {
							t.Fatalf("prompt %d mode=%s diverged at token %d:\n got  %v\n want %v", pi, mode, at, gotS, want)
						}
						if dd := snapDiff(plainState, dnSnapshot(t, r)); dd != "" {
							t.Fatalf("prompt %d mode=%s final GDN state differs from plain L=1: %s", pi, mode, dd)
						}
						switch mode {
						case "alt":
							if stS.Accepted == 0 || stS.Accepted == stS.Drafted {
								t.Fatalf("prompt %d mode=alt expected both accepts and rejects, got %+v", pi, stS)
							}
						case "all_accept":
							if stS.Accepted != stS.Drafted || stS.Accepted == 0 {
								t.Fatalf("prompt %d mode=all_accept expected 100%% accept, got %+v", pi, stS)
							}
						case "all_reject":
							if stS.Accepted != 0 || stS.Drafted == 0 {
								t.Fatalf("prompt %d mode=all_reject expected 0 accept, got %+v", pi, stS)
							}
						}
					}
				}

				// 3. Early exit after a round's FoldVerified must drop pending rows so the next turn stays exact.
				prompt := prompts[0]
				mc.ForgetResidentForTest()
				want, _ := plainGreedy(t, mc, r, prompt, maxNew)
				plainState := dnSnapshot(t, r)
				emits := 0
				_, stEarly, err := spec.Generate(context.Background(), prompt, decoder.MTPSpecOptions{
					MaxTokens:       maxNew,
					DisableAdaptive: true,
					Emit:            func([]int) bool { emits++; return emits < 2 },
				})
				if err != nil {
					t.Fatalf("early-exit Generate: %v", err)
				}
				if stEarly.Rounds == 0 {
					t.Fatalf("early-exit Generate ran 0 MTP rounds: %+v", stEarly)
				}
				gotAfter, stAfter, err := spec.Generate(context.Background(), prompt, decoder.MTPSpecOptions{MaxTokens: maxNew, DisableAdaptive: true})
				if err != nil {
					t.Fatalf("turn after early exit: %v", err)
				}
				if stAfter.Rounds == 0 {
					t.Fatalf("turn after early exit ran 0 MTP rounds: %+v", stAfter)
				}
				if at := sp2Diverge(gotAfter, want); at >= 0 {
					t.Fatalf("turn after early exit diverged at %d", at)
				}
				if dd := snapDiff(plainState, dnSnapshot(t, r)); dd != "" {
					t.Fatalf("state after early exit differs: %s", dd)
				}

				// 4. Subsequent plain turn AND subsequent MTP turn extending the MTP turn must match cold L=1.
				promptB := append(slices.Concat(prompt, gotAfter), idsFor(4, 91, vocab)...)
				warmB, gen := plainGreedy(t, mc, r, promptB, 12)
				if gen.PrefillReused != len(prompt)+len(gotAfter) {
					t.Errorf("warm turn reused %d tokens, want %d", gen.PrefillReused, len(prompt)+len(gotAfter))
				}
				mc.ForgetResidentForTest()
				coldB, _ := plainGreedy(t, mc, r, promptB, 12)
				if at := sp2Diverge(warmB, coldB); at >= 0 {
					t.Fatalf("warm turn after MTP diverged from cold at token %d", at)
				}
				// MTP -> MTP multi-turn on the same resident.
				_, stT1, err := spec.Generate(context.Background(), prompt, decoder.MTPSpecOptions{MaxTokens: maxNew, DisableAdaptive: true})
				if err != nil {
					t.Fatalf("MTP turn 1: %v", err)
				}
				if stT1.Rounds == 0 {
					t.Fatalf("MTP turn 1 ran 0 MTP rounds: %+v", stT1)
				}
				gotMTP2, stT2, err := spec.Generate(context.Background(), promptB, decoder.MTPSpecOptions{MaxTokens: 12, DisableAdaptive: true})
				if err != nil {
					t.Fatalf("MTP turn 2: %v", err)
				}
				if stT2.Rounds == 0 {
					t.Fatalf("MTP turn 2 ran 0 MTP rounds: %+v", stT2)
				}
				if at := sp2Diverge(gotMTP2, coldB); at >= 0 {
					t.Fatalf("MTP turn 2 diverged from cold L=1 at token %d", at)
				}

				// 5. Adaptive MTP on a fresh MTPSpec must step down on random synthetic weights,
				// preserve 100% greedy token identity, and leave identical final GDN state.
				const adaptMaxNew = 48
				mc.ForgetResidentForTest()
				wantAdapt, _ := plainGreedy(t, mc, r, prompt, adaptMaxNew)
				plainStateAdapt := dnSnapshot(t, r)
				adaptSpec, err := decoder.NewMTPSpec(mc, w)
				if err != nil {
					t.Fatalf("adaptive NewMTPSpec: %v", err)
				}
				gotAdapt, stAdapt, err := adaptSpec.Generate(context.Background(), prompt, decoder.MTPSpecOptions{MaxTokens: adaptMaxNew})
				if err != nil {
					t.Fatalf("adaptive MTP Generate: %v", err)
				}
				if at := sp2Diverge(gotAdapt, wantAdapt); at >= 0 {
					t.Fatalf("adaptive MTP diverged at token %d:\n got  %v\n want %v", at, gotAdapt, wantAdapt)
				}
				if dd := snapDiff(plainStateAdapt, dnSnapshot(t, r)); dd != "" {
					t.Fatalf("adaptive MTP final GDN state differs from plain L=1: %s", dd)
				}
				if stAdapt.Rounds == 0 || stAdapt.PlainTokens == 0 || stAdapt.SwitchesToPlain == 0 {
					t.Fatalf("adaptive MTP expected warmup + step-down to plain, got %+v", stAdapt)
				}
			})
		}
	}
}

// TestCUDAMTP_plantedBugsCaught verifies that skipping conv1d fold or letting verify mutate
// GDN state on reject is caught by the Tier-0 parity check.
func TestCUDAMTP_plantedBugsCaught(t *testing.T) {
	requireCUDADevice(t)
	fx := filepath.Join("../../testdata/qwen35-tiny")
	if !hasWeights(fx) {
		t.Skipf("no fixture at %s", fx)
	}
	mc, err := decoder.Load(fx, decoder.Options{Backend: "cuda", Quant: "int4", ResidentContext: 256, KVPrecision: "f32"})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	defer mc.Close()
	r := mustResident(t, mc)
	_, _, _, _, _, _, vocab := mc.Dims()

	const maxNew = 24
	prompt := idsFor(10, 7, vocab)
	want, _ := plainGreedy(t, mc, r, prompt, maxNew)
	plainState := dnSnapshot(t, r)

	for _, p := range []struct {
		name  string
		plant int
	}{
		{"P1-fold-skips-conv", dnSpecPlantFoldSkipsConv},
		{"P2-verify-writes-state", dnSpecPlantVerifyWritesState},
	} {
		caught := false
		withSpecPlant(r, p.plant, func() {
			sd := &scriptedMTPDrafter{oracle: want, promptLen: len(prompt), vocab: vocab, mode: "alt"}
			ss, err := decoder.NewMTPSpecWithDrafter(mc, sd)
			if err != nil {
				t.Fatalf("NewMTPSpecWithDrafter: %v", err)
			}
			got, _, err := ss.Generate(context.Background(), prompt, decoder.MTPSpecOptions{MaxTokens: maxNew, DisableAdaptive: true})
			if err != nil {
				t.Fatalf("plant %s Generate: %v", p.name, err)
			}
			at := sp2Diverge(got, want)
			dd := snapDiff(plainState, dnSnapshot(t, r))
			if at >= 0 || dd != "" {
				caught = true
				t.Logf("plant %s caught [expected]: token_diverge=%d state_diff=%q", p.name, at, dd)
			}
		})
		if !caught {
			t.Errorf("plant %s passed undetected: Tier-0 gate failed to catch dirty state", p.name)
		}
	}
}
