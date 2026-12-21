//go:build cuda && goinfer_testhooks

package cuda

import (
	"compress/gzip"
	"context"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/townsendmerino/aikit/v2/linalg"

	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/decoder/mtp"
)

// P26b: an image turn on a Gated-DeltaNet hybrid runs its prefill AND decode on the CUDA resident, through
// GenerateQwenVL's resident m-RoPE prefill branch, which a recurrent family could not enter before (it had no hybrid m-RoPE prefill and
// no way to upload recurrent state). The tiny Qwen3.5 vision-language fixture, the same image prompt and features on both sides, both at
// int4 so the only difference is where it runs.
//
// What this asserts, and why each part is not circular:
//   - the GPU run reports ImgPrefillResident (the new branch ran) and the CPU run does not (it is the reference, not the same path);
//   - the m-RoPE layout the resident used is the interleaved one (mode 1), so a resident rotating by the wrong rule would diverge;
//   - the greedy continuation after the image is the same on both: that exercises the recurrent state the resident prefill built,
//     the m-RoPE decode position (pos + delta) and the KV, since every decode token depends on all three;
//   - a SECOND request on the same resident (the same image, a new question) still matches the CPU: the resident's recorded ids for a
//     recurrent family are only ever a strict extension (residentReuseLen), and nothing here may let a stale record resume from state
//     the first turn left behind.
func TestGenerateQwenVL_hybridResidentPrefillMatchesCPU(t *testing.T) {
	requireCUDADevice(t)
	path := filepath.Join("../../testdata/qwen35vl-tiny")
	rawG, err := os.ReadFile(filepath.Join("../../testdata/qwen35vl_tiny_image_golden.json"))
	if err != nil {
		t.Skipf("no golden: %v", err)
	}
	if _, err := os.Stat(filepath.Join(path, "model.safetensors")); err != nil {
		t.Skipf("no fixture at %s", path)
	}
	var g struct {
		InputIDs      []int     `json:"input_ids"`
		ImageToken    int       `json:"image_token_id"`
		ImageStart    int       `json:"image_token_start"`
		NImageTokens  int       `json:"n_image_tokens"`
		GridTHW       [][3]int  `json:"grid_thw"`
		ImageFeatures []float32 `json:"image_features"`
	}
	if err := json.Unmarshal(rawG, &g); err != nil {
		t.Fatal(err)
	}
	const merge = 2 // vision_config.spatial_merge_size

	gpuM, err := decoder.Load(path, decoder.Options{Backend: "cuda", Quant: "int4", ResidentContext: 4096})
	if err != nil {
		t.Fatalf("load (cuda): %v", err)
	}
	defer gpuM.Close()
	r, ok := gpuM.ResidentForwardForTest().(*cudaResident)
	if !ok {
		t.Skipf("not CUDA-resident (%T)", gpuM.ResidentForwardForTest())
	}
	if !r.HybridMRoPEPrefill() {
		t.Skip("the resident does not claim hybrid m-RoPE prefill on this build")
	}
	if r.mropeMode != 1 {
		t.Fatalf("m-RoPE mode %d for the interleaved Qwen3.5 layout, want 1", r.mropeMode)
	}
	cpuM, err := decoder.Load(path, decoder.Options{Quant: "int4"})
	if err != nil {
		t.Fatalf("load (cpu): %v", err)
	}
	defer cpuM.Close()

	run := func(m *decoder.Model, ids []int, hash uint64) ([]int, *decoder.Generation) {
		stream, gen := m.GenerateQwenVL(context.Background(), ids, g.ImageStart, g.NImageTokens, hash,
			func() ([]float32, error) { return g.ImageFeatures, nil }, g.GridTHW, merge, g.ImageToken, 8, decoder.SamplingParams{})
		var out []int
		for id := range stream {
			out = append(out, id)
		}
		if e := gen.Err(); e != nil {
			t.Fatalf("generation: %v", e)
		}
		return out, gen
	}

	// The continuation above is a coarse check on a tiny random model (it did not react to a wrong m-RoPE layout in the mutation run),
	// so the last-token LOGITS of the resident prefill are held to the CPU prefill's too. The 0.9999 bar is the one the HF-golden tests
	// use for the same fixture (decoder/qwen35vl_test.go); dropping the image rotation reads ~0.99 there.
	mropePos, err := decoder.MRopePositionsForTest(g.InputIDs, g.ImageToken, g.GridTHW, merge)
	if err != nil {
		t.Fatal(err)
	}
	wantLogits, err := cpuM.PrefillLogitsQwenVLForTest(context.Background(), g.InputIDs, g.ImageFeatures, g.ImageStart, g.NImageTokens, mropePos, cpuM.NewCache(len(g.InputIDs)+8))
	if err != nil {
		t.Fatalf("cpu prefill: %v", err)
	}
	r.Reset()
	gotLogits, _, err := gpuM.ResidentMRoPEPrefillForTest(context.Background(), r, g.InputIDs, g.ImageFeatures, g.ImageStart, g.NImageTokens, mropePos)
	if err != nil {
		t.Fatalf("resident m-RoPE prefill: %v", err)
	}
	if c := logitCos(gotLogits, wantLogits); c < 0.9999 {
		t.Errorf("resident vs CPU last-token logits cosine %.6f < 0.9999 (same int4 weights, same image features)", c)
	} else {
		t.Logf("resident vs CPU last-token logits cosine %.6f", c)
	}

	// A second turn: the same image and prompt followed by extra text, so it is a strict extension of the first prompt's ids.
	second := slices.Concat(g.InputIDs, []int{5, 6, 7})
	for turn, ids := range [][]int{g.InputIDs, second} {
		want, cg := run(cpuM, ids, 0xfeed)
		got, gg := run(gpuM, ids, 0xfeed)
		if cg.ImgPrefillResident {
			t.Fatalf("turn %d: the CPU reference reports a resident prefill; the comparison would be a path against itself", turn+1)
		}
		if !gg.ImgPrefillResident {
			t.Fatalf("turn %d: the resident prefill did not run (ImgPrefillResident=false), so this compares the CPU path with itself", turn+1)
		}
		if !slices.Equal(got, want) {
			t.Errorf("turn %d: resident continuation %v, CPU %v (same int4 weights, same image features and prompt)", turn+1, got, want)
		}
	}
}

// TestGenerateQwenVL_hybridKV8ImagePrefill: on an int8 KV cache the hybrid's image prompt prefills on the device (the m-RoPE
// kernel's int8 twin, then kv8_store), and the first attention layer's cache after it is the f32 build's quantized per (position, head),
// bit for bit, image rows included: the DeltaNet layers before it run the same f32 arithmetic at either precision. The last-token logits
// stay within the smoke bar of f32's, and a two-turn image conversation runs on the int8 resident. A planted skip of the store after the
// m-RoPE rotation must fail the identity.
func TestGenerateQwenVL_hybridKV8ImagePrefill(t *testing.T) {
	requireCUDADevice(t)
	path := filepath.Join("../../testdata/qwen35vl-tiny")
	rawG, err := os.ReadFile(filepath.Join("../../testdata/qwen35vl_tiny_image_golden.json"))
	if err != nil {
		t.Skipf("no golden: %v", err)
	}
	var g struct {
		InputIDs      []int     `json:"input_ids"`
		ImageToken    int       `json:"image_token_id"`
		ImageStart    int       `json:"image_token_start"`
		NImageTokens  int       `json:"n_image_tokens"`
		GridTHW       [][3]int  `json:"grid_thw"`
		ImageFeatures []float32 `json:"image_features"`
	}
	if err := json.Unmarshal(rawG, &g); err != nil {
		t.Fatal(err)
	}
	const merge = 2
	load := func(kv string) (*decoder.Model, *cudaResident) {
		t.Helper()
		m, err := decoder.Load(path, decoder.Options{Backend: "cuda", Quant: "int4", ResidentContext: 4096, KVPrecision: kv})
		if err != nil {
			t.Fatalf("load (%s): %v", kv, err)
		}
		t.Cleanup(func() { m.Close() })
		r, ok := m.ResidentForwardForTest().(*cudaResident)
		if !ok {
			t.Fatalf("not CUDA-resident at %s KV: %s", kv, m.ResidentDecline())
		}
		if !r.HybridMRoPEPrefill() {
			t.Fatalf("the %s resident does not claim hybrid m-RoPE prefill", kv)
		}
		return m, r
	}
	m32, r32 := load("f32")
	m8, r8 := load("i8")
	if !r8.kvI8 {
		t.Fatal("asked for an int8 cache and the build holds another")
	}
	mropePos, err := decoder.MRopePositionsForTest(g.InputIDs, g.ImageToken, g.GridTHW, merge)
	if err != nil {
		t.Fatal(err)
	}
	prefill := func(m *decoder.Model, r *cudaResident) []float32 {
		t.Helper()
		r.Reset()
		lg, _, err := m.ResidentMRoPEPrefillForTest(context.Background(), r, g.InputIDs, g.ImageFeatures, g.ImageStart, g.NImageTokens, mropePos)
		if err != nil {
			t.Fatalf("resident m-RoPE prefill (int8 %v): %v", r.kvI8, err)
		}
		return lg
	}
	want, got := prefill(m32, r32), prefill(m8, r8)
	if c := logitCos(got, want); c < 0.99 {
		t.Errorf("int8 against f32 last-token logits cosine %.6f < 0.99", c)
	} else {
		t.Logf("int8 against f32 last-token logits cosine %.6f", c)
	}

	kl := slices.IndexFunc(r8.layers, func(L cudaLayer) bool { return !L.noKV() })
	nPos := len(g.InputIDs)
	identity := func(r8 *cudaResident) string {
		var k32, v32 []float32
		var k8, v8 []int8
		var ks, vs []float32
		if err := r32.do(func() (e error) { k32, v32, e = r32.kvRowsForTest(r32.kvSlot, kl, 0, nPos); return e }); err != nil {
			t.Fatal(err)
		}
		if err := r8.do(func() (e error) {
			if e = r8.stream.Sync(); e != nil {
				return e
			}
			k8, v8, ks, vs, e = r8.kv8RowsForTest(r8.kvSlot, kl, 0, nPos)
			return e
		}); err != nil {
			t.Fatal(err)
		}
		Ly := &r8.layers[kl]
		q := make([]int8, Ly.hd)
		for _, c := range []struct {
			name string
			f    []float32
			q    []int8
			sc   []float32
		}{{"K", k32, k8, ks}, {"V", v32, v8, vs}} {
			for p := range nPos {
				for h := range Ly.nKV {
					off := p*Ly.kvDim + h*Ly.hd
					sc := linalg.QuantizeRowInt8(c.f[off:off+Ly.hd], q)
					if math.Float32bits(sc) != math.Float32bits(c.sc[p*Ly.nKV+h]) || !slices.Equal(q, c.q[off:off+Ly.hd]) {
						return fmt.Sprintf("layer %d %s, position %d (image rows %d-%d), head %d: not the f32 row quantized", kl, c.name, p,
							g.ImageStart, g.ImageStart+g.NImageTokens-1, h)
					}
				}
			}
		}
		return ""
	}
	if d := identity(r8); d != "" {
		t.Fatal(d)
	}
	t.Logf("layer %d's int8 cache is the f32 cache quantized at all %d positions, %d of them image rows", kl, nPos, g.NImageTokens)

	// On a fresh load: the first load's cache already holds the right rows, which a skipped store would leave in place.
	mp, rp := load("i8")
	rp.kv8PlantForTest = 2
	prefill(mp, rp)
	rp.kv8PlantForTest = 0
	if d := identity(rp); d == "" {
		t.Error("plant m-RoPE-store-skipped passed the identity: the gate cannot see it")
	} else {
		t.Logf("plant m-RoPE-store-skipped caught [expected]: %s", d)
	}

	for turn, ids := range [][]int{g.InputIDs, slices.Concat(g.InputIDs, []int{5, 6, 7})} {
		stream, gen := m8.GenerateQwenVL(context.Background(), ids, g.ImageStart, g.NImageTokens, 0xfeed,
			func() ([]float32, error) { return g.ImageFeatures, nil }, g.GridTHW, merge, g.ImageToken, 8, decoder.SamplingParams{})
		n := 0
		for range stream {
			n++
		}
		if e := gen.Err(); e != nil {
			t.Fatalf("turn %d on the int8 cache: %v", turn+1, e)
		}
		if !gen.ImgPrefillResident {
			t.Fatalf("turn %d: the image prefill did not run on the int8 resident", turn+1)
		}
		t.Logf("turn %d: %d tokens, image prefill on the int8 resident", turn+1, n)
	}
}

func logitCos(a, b []float32) float64 {
	var dot, na, nb float64
	for i := range a {
		dot += float64(a[i]) * float64(b[i])
		na += float64(a[i]) * float64(a[i])
		nb += float64(b[i]) * float64(b[i])
	}
	return dot / (math.Sqrt(na)*math.Sqrt(nb) + 1e-30)
}

// A hybrid's image conversation on the resident resumes from its recurrent checkpoint: a turn that repeats the last prompt (the
// image included) with a different reply and more text prefills only from the last prompt's end and runs no tower, a turn that adds
// a second image after that point runs the tower once and still resumes, and each turn's greedy continuation is the same prompt's
// prefilled whole on the resident.
func TestGenerateQwenVL_hybridImageTurnsResume(t *testing.T) {
	requireCUDADevice(t)
	path := filepath.Join("../../testdata/qwen35vl-tiny")
	rawG, err := os.ReadFile(filepath.Join("../../testdata/qwen35vl_tiny_image_golden.json"))
	if err != nil {
		t.Skipf("no golden: %v", err)
	}
	if _, err := os.Stat(filepath.Join(path, "model.safetensors")); err != nil {
		t.Skipf("no fixture at %s", path)
	}
	var g struct {
		InputIDs      []int     `json:"input_ids"`
		ImageToken    int       `json:"image_token_id"`
		ImageStart    int       `json:"image_token_start"`
		NImageTokens  int       `json:"n_image_tokens"`
		GridTHW       [][3]int  `json:"grid_thw"`
		ImageFeatures []float32 `json:"image_features"`
	}
	if err := json.Unmarshal(rawG, &g); err != nil {
		t.Fatal(err)
	}
	const merge = 2
	gpuM, err := decoder.Load(path, decoder.Options{Backend: "cuda", Quant: "int4", ResidentContext: 4096})
	if err != nil {
		t.Fatalf("load (cuda): %v", err)
	}
	defer gpuM.Close()
	r, ok := gpuM.ResidentForwardForTest().(*cudaResident)
	if !ok {
		t.Skipf("not CUDA-resident (%T)", gpuM.ResidentForwardForTest())
	}
	if !r.HybridMRoPEPrefill() || r.RecurrentCheckpointBytes() <= 0 {
		t.Skip("the resident has no hybrid m-RoPE prefill or keeps no recurrent checkpoint on this build")
	}
	// The whole-prompt references run on a model of their own, so the conversation's resident state and checkpoint are each turn's
	// own: every resume restores what the turn before it saved, after a resumed prefill of its own.
	coldM, err := decoder.Load(path, decoder.Options{Backend: "cuda", Quant: "int4", ResidentContext: 4096})
	if err != nil {
		t.Fatalf("load (cuda, reference): %v", err)
	}
	defer coldM.Close()
	text := func(seed, n int) []int { // ids clear of the image and vision-start tokens
		ids := make([]int, n)
		for i := range ids {
			ids[i] = (seed + i*37 + 3) % 200
		}
		return ids
	}
	type image struct {
		pos  int
		hash uint64
	}
	towerCalls := 0
	refs := 0
	readOnly := false
	run := func(m *decoder.Model, ids []int, imgs []image) ([]int, *decoder.Generation) {
		t.Helper()
		ctx := context.Background()
		if readOnly && m == gpuM { // a client's side request: it reads the conversation's cache and must leave it as it found it
			ctx = decoder.WithKVScope(ctx, decoder.KVScope{ReadOnly: true})
		}
		if m == coldM { // a namespace of its own each time: the reference reuses nothing, and leaves the conversation's slot alone
			refs++
			ctx = decoder.WithKVScope(ctx, decoder.KVScope{Namespace: fmt.Sprintf("reference %d", refs)})
		}
		var spans []decoder.ImageSpan
		var grids [][3]int
		for _, im := range imgs {
			spans = append(spans, decoder.ImageSpan{Pos: im.pos, Len: g.NImageTokens, Hash: im.hash})
			grids = append(grids, g.GridTHW[0])
		}
		features := func() ([]float32, [][]float32, error) {
			towerCalls++
			var all []float32
			for range imgs {
				all = append(all, g.ImageFeatures...)
			}
			return all, nil, nil
		}
		stream, gen := m.GenerateQwenVLDeepstackSpans(ctx, ids, spans, features, grids, merge, g.ImageToken, 8, decoder.SamplingParams{})
		var out []int
		for id := range stream {
			out = append(out, id)
		}
		if e := gen.Err(); e != nil {
			t.Fatalf("generation: %v", e)
		}
		return out, gen
	}
	// Each turn runs as the conversation's next turn, resumed where it can be, and on the reference model prefilled whole; the two
	// continuations must be the same tokens. restoredAt is where the turn must restore a checkpoint (0: none, the live state or a
	// cold prefill), and every turn saves one for the next.
	turn := func(name string, ids []int, imgs []image, wantReused, wantTower, restoredAt int) []int {
		t.Helper()
		towerCalls = 0
		got, gen := run(gpuM, ids, imgs)
		calls := towerCalls
		if !gen.ImgPrefillResident {
			t.Fatalf("%s: not the resident prefill (%s)", name, gen.ImgPrefillDecline)
		}
		if gen.PrefillReused != wantReused || calls != wantTower || gen.CheckpointRestored != restoredAt || !gen.CheckpointSaved {
			t.Errorf("%s: reused %d rows with %d tower calls, checkpoint restored at %d (declined %q), saved %v; want %d, %d, %d, saved",
				name, gen.PrefillReused, calls, gen.CheckpointRestored, gen.CheckpointDeclined, gen.CheckpointSaved, wantReused, wantTower, restoredAt)
		}
		cold, cg := run(coldM, ids, imgs)
		if cg.PrefillReused != 0 || !cg.ImgPrefillResident {
			t.Fatalf("%s: the reference reused %d rows (resident %v); it must prefill whole on the resident", name, cg.PrefillReused, cg.ImgPrefillResident)
		}
		if !slices.Equal(got, cold) {
			t.Errorf("%s: resumed continuation %v, whole-prompt prefill's %v", name, got, cold)
		}
		t.Logf("%s: %d rows, reused %d, restored at %d, %d tower calls; %v", name, len(ids), gen.PrefillReused, gen.CheckpointRestored, calls, got)
		return got
	}

	img1 := image{pos: g.ImageStart, hash: 0xfeed}
	p1 := slices.Concat(g.InputIDs, text(1, 64))
	turn("turn 1", p1, []image{img1}, 0, 1, 0)
	p2 := slices.Concat(p1, text(2, 2), text(3, 64)) // a reply other than the one generated, then a new message
	turn("turn 2", p2, []image{img1}, len(p1), 0, len(p1))
	// A read-only side request (a client's next-message suggestion): turn 2's prompt, a reply, and an ask the next turn never
	// carries. It restores turn 2's checkpoint and saves none, so turn 3 below still restores at the end of turn 2's prompt and
	// matches its whole-prompt reference; a side request that saved its own state past the ask would leave turn 3 nothing to resume.
	readOnly = true
	pS := slices.Concat(p2, text(7, 2), text(8, 30))
	gotS, genS := run(gpuM, pS, []image{img1})
	readOnly = false
	if !genS.ImgPrefillResident || genS.PrefillReused != len(p2) || genS.CheckpointRestored != len(p2) || genS.CheckpointSaved {
		t.Errorf("read-only side request: resident %v, reused %d, restored at %d, saved %v; want resident, %d, %d, not saved",
			genS.ImgPrefillResident, genS.PrefillReused, genS.CheckpointRestored, genS.CheckpointSaved, len(p2), len(p2))
	}
	if coldS, _ := run(coldM, pS, []image{img1}); !slices.Equal(gotS, coldS) {
		t.Errorf("read-only side request: %v, whole-prompt prefill's %v", gotS, coldS)
	}
	img2 := image{pos: len(p2) + 40, hash: 0xbeef}
	p3 := slices.Concat(p2, text(4, 40), slices.Repeat([]int{g.ImageToken}, g.NImageTokens), text(5, 64))
	gen3 := turn("turn 3, a second image", p3, []image{img1, img2}, len(p2), 1, len(p2))
	// A strict extension: turn 3's prompt, the reply exactly as generated, and more text. The live state goes on, with no restore.
	p4 := slices.Concat(p3, gen3, text(6, 64)) // all four turns within the fixture's 512 positions
	turn("turn 4, a strict extension", p4, []image{img1, img2}, len(p3)+len(gen3), 0, 0)
}

// An image turn decodes with the model's MTP head drafting (BlockSpec.GenerateQwenVLDeepstackSpans). The drafter's context is the
// image prefill's captured rows, and every verify row rotates at its m-RoPE position past the image (SetRopeShift; the image here
// moves text positions by -240), so a greedy drafted turn's tokens are the plain decode's from a cold prefill of the same prompt.
// Turn 2 resumes at Keep's cut with the drafter's context carried from turn 1; turn 3 drafts sampled. A verify rotating at the
// slot's position, or a drafter fed the wrong rows, still verifies but diverges from the plain tokens or accepts nothing. Needs
// qwen3.5-0.8b with its MTP head:
//
//	GOINFER_QWEN35_08B=qwen3.5-0.8b-mtp-q8_0.gguf go test -tags 'cuda goinfer_testhooks' -run HybridImageTurnsDraft .
func TestGenerateQwenVL_hybridImageTurnsDraft(t *testing.T) {
	requireCUDADevice(t)
	path := os.Getenv("GOINFER_QWEN35_08B")
	if path == "" {
		t.Skip("GOINFER_QWEN35_08B is not set")
	}
	m, err := decoder.Load(path, decoder.Options{Backend: "cuda", Quant: "int4", RequireBackend: true, ResidentContext: 4096,
		Knobs: &decoder.Knobs{"GOINFER_PREFILL_CHUNK": "256", "GOINFER_MTP": "1"}, KVHostBytes: 1 << 30})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	defer m.Close()
	r := mustResident(t, m)
	if !r.HybridMRoPEPrefill() || r.RecurrentCheckpointBytes() <= 0 {
		t.Skip("the resident has no hybrid m-RoPE prefill or keeps no recurrent checkpoint on this build")
	}
	d, err := mtp.NewDrafter(m.Weights(), 3)
	if err != nil {
		t.Skipf("no MTP head: %v", err)
	}
	spec, err := m.NewBlockSpec(d, d.Taps())
	if err != nil {
		t.Fatalf("attach the MTP head: %v", err)
	}
	hidden, _, _, _, _, _, vocab := m.Dims()
	imageToken := vocab - 1
	text := func(seed, n int) []int {
		ids := make([]int, n)
		for i := range ids {
			ids[i] = (seed + i*53 + 11) % (vocab - 1)
		}
		return ids
	}
	const side = 16
	feats := make([]float32, side*side*hidden)
	for i := range feats {
		feats[i] = float32(i%193)/193*0.05 - 0.025
	}
	turn := func(name string, drafted bool, ns string, ids []int, keep int, sp decoder.SamplingParams) ([]int, *decoder.Generation) {
		t.Helper()
		gen := m.GenerateQwenVLDeepstackSpans
		if drafted {
			gen = spec.GenerateQwenVLDeepstackSpans
		}
		ctx := decoder.WithKVScope(t.Context(), decoder.KVScope{Keep: keep, Namespace: ns})
		features := func() ([]float32, [][]float32, error) { return feats, nil, nil }
		toks, g := gen(ctx, ids, []decoder.ImageSpan{{Pos: 100, Len: side * side, Hash: 0x52}}, features, [][3]int{{1, 2 * side, 2 * side}}, 2,
			imageToken, 48, sp)
		var out []int
		for tok := range toks {
			out = append(out, tok)
		}
		if err := g.Err(); err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if !g.ImgPrefillResident {
			t.Errorf("%s: not resident (%s)", name, g.ImgPrefillDecline)
		}
		st := g.Spec
		switch {
		case drafted && (st == nil || st.Rounds == 0 || st.Drafted == 0):
			t.Errorf("%s: did not draft (%+v)", name, st)
		case st != nil:
			t.Logf("%s: %d rows, reused %d; %d tokens in %d rounds, %d of %d drafts accepted; %v", name, len(ids), g.PrefillReused, len(out),
				st.Rounds, st.Accepted, st.Drafted, out)
		default:
			t.Logf("%s: %d rows, reused %d; %v", name, len(ids), g.PrefillReused, out)
		}
		return out, g
	}
	block := slices.Repeat([]int{imageToken}, side*side)
	p1 := slices.Concat(text(1, 100), block, text(2, 2300), text(3, 4))
	k1 := len(p1) - 4
	d1, _ := turn("turn 1, drafted", true, "draft", p1, k1, decoder.SamplingParams{})
	p2 := slices.Concat(p1[:k1], text(4, 3), text(5, 300))
	k2 := len(p2) - 4
	d2, g2 := turn("turn 2, drafted, resumed", true, "draft", p2, k2, decoder.SamplingParams{})
	if g2.PrefillReused == 0 {
		t.Errorf("turn 2 resumed nothing")
	}
	p3 := slices.Concat(p2[:k2], text(6, 3), text(7, 200))
	if _, g3 := turn("turn 3, drafted, sampled", true, "draft", p3, len(p3)-4, decoder.SamplingParams{Temperature: 0.4, Seed: 7}); g3.PrefillReused == 0 {
		t.Errorf("turn 3 resumed nothing")
	}
	if plain, _ := turn("turn 1, plain", false, "plain 1", p1, 0, decoder.SamplingParams{}); !slices.Equal(d1, plain) {
		t.Errorf("turn 1: drafted %v, plain %v", d1, plain)
	}
	if plain, _ := turn("turn 2, plain", false, "plain 2", p2, 0, decoder.SamplingParams{}); !slices.Equal(d2, plain) {
		t.Errorf("turn 2: drafted %v, plain %v", d2, plain)
	}
}

// A conversation's first image turn resumes from its text turn: the text turn left a host snapshot of its prompt, the image arrives
// past it, and the image turn restores the snapshot (rows before the image only) and prefills from there, as a served chat whose
// user shows the model a picture after some text. Its tokens are those of the same prompt prefilled whole. Needs qwen3.5-0.8b with
// its MTP head, as served:
//
//	GOINFER_QWEN35_08B=qwen3.5-0.8b-mtp-q8_0.gguf go test -tags 'cuda goinfer_testhooks' -run HybridFirstImageResumesText .
func TestGenerateQwenVL_hybridFirstImageResumesText(t *testing.T) {
	requireCUDADevice(t)
	path := os.Getenv("GOINFER_QWEN35_08B")
	if path == "" {
		t.Skip("GOINFER_QWEN35_08B is not set")
	}
	m, err := decoder.Load(path, decoder.Options{Backend: "cuda", Quant: "int4", RequireBackend: true, ResidentContext: 4096,
		Knobs: &decoder.Knobs{"GOINFER_PREFILL_CHUNK": "256", "GOINFER_MTP": "1"}, KVHostBytes: 1 << 30})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	defer m.Close()
	r := mustResident(t, m)
	if !r.HybridMRoPEPrefill() || r.RecurrentCheckpointBytes() <= 0 {
		t.Skip("the resident has no hybrid m-RoPE prefill or keeps no recurrent checkpoint on this build")
	}
	d, err := mtp.NewDrafter(m.Weights(), 3)
	if err != nil {
		t.Skipf("no MTP head: %v", err)
	}
	spec, err := m.NewBlockSpec(d, d.Taps())
	if err != nil {
		t.Fatalf("attach the MTP head: %v", err)
	}
	hidden, _, _, _, _, _, vocab := m.Dims()
	imageToken := vocab - 1
	text := func(seed, n int) []int {
		ids := make([]int, n)
		for i := range ids {
			ids[i] = (seed + i*53 + 11) % (vocab - 1)
		}
		return ids
	}
	const side = 16
	feats := make([]float32, side*side*hidden)
	for i := range feats {
		feats[i] = float32(i%193)/193*0.05 - 0.025
	}
	drain := func(toks <-chan int, g *decoder.Generation) []int {
		var out []int
		for tok := range toks {
			out = append(out, tok)
		}
		if err := g.Err(); err != nil {
			t.Fatal(err)
		}
		return out
	}
	image := func(ns string, ids []int, pos, keep int) ([]int, *decoder.Generation) {
		t.Helper()
		ctx := decoder.WithKVScope(t.Context(), decoder.KVScope{Keep: keep, Namespace: ns})
		toks, g := spec.GenerateQwenVLDeepstackSpans(ctx, ids, []decoder.ImageSpan{{Pos: pos, Len: side * side, Hash: 0x52}},
			func() ([]float32, [][]float32, error) { return feats, nil, nil }, [][3]int{{1, 2 * side, 2 * side}}, 2, imageToken, 32,
			decoder.SamplingParams{})
		out := drain(toks, g)
		if !g.ImgPrefillResident {
			t.Fatalf("%s: not resident (%s)", ns, g.ImgPrefillDecline)
		}
		return out, g
	}

	// Turn 1, text alone: its prefill leaves a snapshot at a pass boundary before Keep.
	p1 := text(1, 2400)
	k1 := len(p1) - 4
	toks, g1, err := spec.GenerateStream(decoder.WithKVScope(t.Context(), decoder.KVScope{Keep: k1, Namespace: "chat"}), p1, 16, decoder.SamplingParams{})
	if err != nil {
		t.Fatal(err)
	}
	drain(toks, g1)

	// Turn 2: a reply other than the one generated, then a message with the conversation's first image.
	at := k1 + 3 + 40
	p2 := slices.Concat(p1[:k1], text(4, 3), text(5, 40), slices.Repeat([]int{imageToken}, side*side), text(6, 120))
	got, g2 := image("chat", p2, at, len(p2)-4)
	t.Logf("turn 2: %d rows, image at %d, reused %d (checkpoint at %d)", len(p2), at, g2.PrefillReused, g2.CheckpointRestored)
	if g2.PrefillReused == 0 || g2.PrefillReused > at {
		t.Errorf("the first image turn reused %d rows; want the text turn's snapshot, before the image at %d", g2.PrefillReused, at)
	}
	cold, gc := image("cold", p2, at, 0)
	if gc.PrefillReused != 0 {
		t.Fatalf("the reference reused %d rows; it must prefill whole", gc.PrefillReused)
	}
	if !slices.Equal(got, cold) {
		t.Errorf("resumed %v, whole-prompt prefill %v", got, cold)
	}
}

// TestGenerateQwenVL_hybridImageTurnResumesAtKeep: a thinking template's next turn does not render the last prompt's generation tail
// back, so it parts from the prompt a few tokens before its end, where the scope's Keep says. An image turn saves its checkpoint at
// Keep's cut, not at the prompt's end, so that next turn restores there: it runs no tower, prefills from the cut, and its greedy tokens
// are the same prompt's from a cold prefill. A cut needs a prompt past the snapshot minimum (2048 rows), more than the tiny fixture's
// positions, so this runs on qwen3.5-0.8b (a GGUF or a checkpoint folder), with features of the right width standing in for a tower:
//
//	GOINFER_QWEN35_08B=qwen3.5-0.8b go test -tags 'cuda goinfer_testhooks' -run HybridImageTurnResumesAtKeep .
func TestGenerateQwenVL_hybridImageTurnResumesAtKeep(t *testing.T) {
	requireCUDADevice(t)
	path := os.Getenv("GOINFER_QWEN35_08B")
	if path == "" {
		t.Skip("GOINFER_QWEN35_08B is not set")
	}
	m, err := decoder.Load(path, decoder.Options{Backend: "cuda", Quant: "int4", RequireBackend: true, ResidentContext: 4096,
		Knobs: &decoder.Knobs{"GOINFER_PREFILL_CHUNK": "256"}, KVHostBytes: 1 << 30})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	defer m.Close()
	r := mustResident(t, m)
	if !r.HybridMRoPEPrefill() || r.RecurrentCheckpointBytes() <= 0 {
		t.Skip("the resident has no hybrid m-RoPE prefill or keeps no recurrent checkpoint on this build")
	}
	tailMin := max(8, r.PrefillTailMinRows()) // the decoder's final-pass minimum, or the resident's when larger
	hidden, _, _, _, _, _, vocab := m.Dims()
	imageToken := vocab - 1
	text := func(seed, n int) []int {
		ids := make([]int, n)
		for i := range ids {
			ids[i] = (seed + i*53 + 11) % (vocab - 1)
		}
		return ids
	}
	const side = 16
	feats := make([]float32, side*side*hidden)
	for i := range feats {
		feats[i] = float32(i%193)/193*0.05 - 0.025
	}
	towerCalls := 0
	ns := ""
	turn := func(name string, ids []int, imgPos, keep, wantReused int) []int {
		t.Helper()
		sc := decoder.KVScope{Keep: keep, Namespace: ns}
		if keep < 0 { // the reference: a namespace of its own, so it prefills whole and leaves the conversation's slot alone
			sc = decoder.KVScope{Namespace: "reference " + ns}
		}
		ctx := decoder.WithKVScope(t.Context(), sc)
		features := func() ([]float32, [][]float32, error) { towerCalls++; return feats, nil, nil }
		toks, g := m.GenerateQwenVLDeepstackSpans(ctx, ids, []decoder.ImageSpan{{Pos: imgPos, Len: side * side, Hash: 0x51}}, features,
			[][3]int{{1, 2 * side, 2 * side}}, 2, imageToken, 8, decoder.SamplingParams{})
		var out []int
		for tok := range toks {
			out = append(out, tok)
		}
		if err := g.Err(); err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if !g.ImgPrefillResident || g.PrefillReused != wantReused {
			t.Errorf("%s: resident %v (%s), reused %d, want %d", name, g.ImgPrefillResident, g.ImgPrefillDecline, g.PrefillReused, wantReused)
		}
		t.Logf("%s: %d rows, keep %d, reused %d; %v", name, len(ids), keep, g.PrefillReused, out)
		return out
	}
	block := slices.Repeat([]int{imageToken}, side*side)
	p1 := slices.Concat(text(1, 100), block, text(2, 2300), text(3, 4)) // the last 4 tokens: the generation tail
	keep := len(p1) - 4
	turn("turn 1", p1, 100, keep, 0)
	p2 := slices.Concat(p1[:keep], text(4, 3), text(5, 300)) // the reply rendered back, then a new message
	towerCalls = 0
	resumed := turn("turn 2, parting at Keep", p2, 100, len(p2)-4, min(keep, len(p1)-tailMin))
	if towerCalls != 0 {
		t.Errorf("turn 2 ran the tower %d times over an image the slot holds", towerCalls)
	}
	if cold := turn("turn 2, whole-prompt reference", p2, 100, -1, 0); !slices.Equal(resumed, cold) {
		t.Errorf("resumed at the cut %v, cold %v", resumed, cold)
	}

	// The image right before the generation tail, fewer rows than the final-pass minimum after it: the cut would fall inside the
	// image block, which no turn can restore, so it goes to the block's start; the next turn restores there and runs the tower once.
	ns = "image last"
	q1 := slices.Concat(text(11, 2400), block, text(13, 4))
	turn("image last, turn 1", q1, 2400, len(q1)-4, 0)
	q2 := slices.Concat(q1[:len(q1)-4], text(14, 3), text(15, 300))
	towerCalls = 0
	resumedB := turn("image last, turn 2", q2, 2400, len(q2)-4, 2400)
	if towerCalls != 1 {
		t.Errorf("image last, turn 2 ran the tower %d times, want once (the image lies past the restore)", towerCalls)
	}
	if coldB := turn("image last, reference", q2, 2400, -1, 0); !slices.Equal(resumedB, coldB) {
		t.Errorf("image last: resumed at the block's start %v, cold %v", resumedB, coldB)
	}
}

// qwen4VLSrc is the micro Qwen4-MoE image checkpoint (scripts/qwen4/pin_micro_vision.py) and its transformers golden.
const qwen4VLSrc = "../../decoder/testdata/qwen4_moe-vl-tiny"

type qwen4VLCase struct {
	ids      []int
	imgTok   int
	imgStart int
	nImg     int
	grid     [][3]int
	feats    []float32
	cont     []int // transformers' greedy continuation (bf16 weights, f32 forward)
	mropePos [][3]int
}

func readQwen4VLCase(t *testing.T) qwen4VLCase {
	t.Helper()
	f, err := os.Open(qwen4VLSrc + "/golden.json.gz")
	if err != nil {
		t.Skipf("no qwen4_moe image golden: %v", err)
	}
	defer f.Close()
	gz, err := gzip.NewReader(f)
	if err != nil {
		t.Fatal(err)
	}
	var g struct {
		InputIDs      []int       `json:"input_ids"`
		ImageToken    int         `json:"image_token_id"`
		ImageStart    int         `json:"image_token_start"`
		NImageTokens  int         `json:"n_image_tokens"`
		GridTHW       [][3]int    `json:"grid_thw"`
		ImageFeatures [][]float32 `json:"image_features"`
		Continuation  []int       `json:"continuation"`
	}
	if err := json.NewDecoder(gz).Decode(&g); err != nil {
		t.Fatal(err)
	}
	c := qwen4VLCase{ids: g.InputIDs, imgTok: g.ImageToken, imgStart: g.ImageStart, nImg: g.NImageTokens, grid: g.GridTHW, cont: g.Continuation}
	for _, r := range g.ImageFeatures {
		c.feats = append(c.feats, r...)
	}
	if c.mropePos, err = decoder.MRopePositionsForTest(c.ids, c.imgTok, c.grid, 2); err != nil {
		t.Fatal(err)
	}
	return c
}

// positions is the m-RoPE table of ids (the image prompt's ids, then text), and the delta past the image.
func (c qwen4VLCase) positions(t *testing.T, ids []int) [][3]int {
	t.Helper()
	p, err := decoder.MRopePositionsForTest(ids, c.imgTok, c.grid, 2)
	if err != nil {
		t.Fatal(err)
	}
	return p
}

// qwen4VLDelta is the decode rotation offset past the image: a text row at index i rotates at i+delta.
func (c qwen4VLCase) delta() int {
	last := c.mropePos[len(c.mropePos)-1]
	return last[0] + 1 - len(c.ids)
}

func qwen4VLDir(t *testing.T) string {
	t.Helper()
	if _, err := os.Stat(qwen4VLSrc + "/model.safetensors"); err != nil {
		t.Skipf("no qwen4_moe image fixture: %v", err)
	}
	dir := t.TempDir()
	if err := qwen4RelayoutMicroCUDA(qwen4VLSrc, dir); err != nil {
		t.Fatal(err)
	}
	return dir
}

// TestQwen4VL_residentMatchesCPU: an image turn on the resident (the m-RoPE prefill through the Qwen4-MoE pass, then decode by
// ForwardMRoPE) against the CPU forward, which TestQwen4VL_imageParity holds to transformers. The two differ by int4 activation
// rounding, which moves a near tie in the indexer's selection or the routing now and then, so a row is held to argmax agreement
// and cosine >= 0.99 (the text parity's bar), and the rotation is proven by a control: the same prefill with the image rows at
// their index positions (no m-RoPE table) must sit clearly further from the CPU. Every prompt row from the image's end is a prefix
// prefill, whole and in chunks of 8 that cut the image and the indexer's blocks; the continuation decodes 8 tokens, each step
// against the CPU prefill of the longer prompt; and GenerateQwenVL takes the resident route and streams the resident's tokens.
// The control works through the indexer's selection: the micro model's attention rotation (4 frequencies at theta 1e7) barely
// moves its logits, and with every expert routed and the budget past the prompt the two prefills differ by less than the noise.
func TestQwen4VL_residentMatchesCPU(t *testing.T) {
	requireCUDADevice(t)
	c := readQwen4VLCase(t)
	end := c.imgStart + c.nImg
	scalar := make([][3]int, len(c.ids))
	for i := range scalar {
		scalar[i] = [3]int{i, i, i}
	}
	{
		dir := qwen4VLDir(t)
		cpuM, err := decoder.Load(dir, decoder.Options{Backend: "cpu", Quant: "int4"})
		if err != nil {
			t.Fatal(err)
		}
		defer cpuM.Close()
		cpuLogits := func(ids []int) []float32 {
			l, err := cpuM.PrefillLogitsQwenVLForTest(context.Background(), ids, c.feats, c.imgStart, c.nImg, c.positions(t, ids), cpuM.NewCache(len(ids)))
			if err != nil {
				t.Fatalf("cpu prefill of %d tokens: %v", len(ids), err)
			}
			return slices.Clone(l)
		}
		want := make([][]float32, len(c.ids)+1)
		for n := end; n <= len(c.ids); n++ {
			want[n] = cpuLogits(c.ids[:n])
		}
		for _, arm := range []struct {
			name  string
			knobs decoder.Knobs
		}{
			{"exact", decoder.Knobs{"GOINFER_CUDA_FAST_PREFILL": "0"}},
			{"exact-chunk8", decoder.Knobs{"GOINFER_CUDA_FAST_PREFILL": "0", "GOINFER_PREFILL_CHUNK": "8"}},
			{"fast", decoder.Knobs{"GOINFER_CUDA_FAST_PREFILL_FLOOR": "0"}},
		} {
			t.Run(arm.name, func(t *testing.T) {
				gpuM, err := decoder.Load(dir, decoder.Options{Backend: "cuda", Quant: "int4", ResidentContext: 512, Knobs: &arm.knobs})
				if err != nil {
					t.Fatal(err)
				}
				defer gpuM.Close()
				r := mustResident(t, gpuM)
				if !r.HybridMRoPEPrefill() {
					t.Fatal("the Qwen4-MoE resident does not claim the hybrid m-RoPE prefill")
				}
				if r.mropeMode != 1 {
					t.Fatalf("m-RoPE mode %d for Qwen4-MoE's interleaved layout, want 1", r.mropeMode)
				}
				prefill := func(n int, table [][3]int) []float32 {
					r.Reset()
					l, _, err := gpuM.ResidentMRoPEPrefillForTest(context.Background(), r, c.ids[:n], c.feats, c.imgStart, c.nImg, table[:n])
					if err != nil {
						t.Fatalf("resident m-RoPE prefill of %d tokens: %v", n, err)
					}
					return slices.Clone(l)
				}
				var sumGood, sumCtl float64
				worst, rows := 1.0, 0
				for n := end; n <= len(c.ids); n++ {
					got, ctl := prefill(n, c.mropePos), prefill(n, scalar)
					cs, cc := logitCos(got, want[n]), logitCos(ctl, want[n])
					sumGood, sumCtl, worst, rows = sumGood+cs, sumCtl+cc, min(worst, cs), rows+1
					if cs < 0.99 || argmaxF32(got) != argmaxF32(want[n]) {
						t.Errorf("prompt row %d: cosine %.6f, argmax %d (cpu %d)", n-1, cs, argmaxF32(got), argmaxF32(want[n]))
					}
				}
				good, ctl := sumGood/float64(rows), sumCtl/float64(rows)
				t.Logf("%d prompt rows: mean cosine %.6f (worst %.6f); with no m-RoPE table %.6f", rows, good, worst, ctl)
				if 1-ctl < 4*(1-good) {
					t.Errorf("the rotation is not shown: mean cosine %.6f with the table, %.6f without (want the miss 4x the noise)", good, ctl)
				}

				logits := prefill(len(c.ids), c.mropePos)
				ids := slices.Clone(c.ids)
				for i := range 8 {
					next := argmaxF32(logits)
					ids = append(ids, next)
					pos := len(ids) - 1
					if logits, err = r.ForwardMRoPE(gpuM.EmbedResidentForTest(next), pos, pos+c.delta()); err != nil {
						t.Fatalf("decode step %d: %v", i, err)
					}
					cpu := cpuLogits(ids)
					if cs := logitCos(logits, cpu); cs < 0.99 {
						t.Errorf("decode step %d: cosine %.6f, argmax %d (cpu %d)", i, cs, argmaxF32(logits), argmaxF32(cpu))
					} else if argmaxF32(logits) != argmaxF32(cpu) {
						t.Logf("decode step %d: cosine %.6f, argmax %d (cpu %d): a near tie", i, cs, argmaxF32(logits), argmaxF32(cpu))
					}
				}
				stream, gen := gpuM.GenerateQwenVL(context.Background(), c.ids, c.imgStart, c.nImg, 1,
					func() ([]float32, error) { return c.feats, nil }, c.grid, 2, c.imgTok, 8, decoder.SamplingParams{})
				var got []int
				for id := range stream {
					got = append(got, id)
				}
				if e := gen.Err(); e != nil {
					t.Fatalf("generation: %v", e)
				}
				if !gen.ImgPrefillResident {
					t.Errorf("GenerateQwenVL did not prefill the image on the resident (decline: %q)", gen.ImgPrefillDecline)
				}
				if trace := ids[len(c.ids):]; !slices.Equal(got, trace[:len(got)]) || len(got) == 0 {
					t.Errorf("GenerateQwenVL streamed %v, the resident's own prefill and decode %v", got, trace)
				}
				t.Logf("continuation %v (transformers' %v)", got, c.cont)
			})
		}
	}
}

// TestQwen4VL_splitMatchesWhole: the image turn's m-RoPE prefill and its ForwardMRoPE decode on a layer split give the whole
// model's logits bit for bit, each range rotating its own attention and indexer by the table.
func TestQwen4VL_splitMatchesWhole(t *testing.T) {
	requireCUDADevice(t)
	c := readQwen4VLCase(t)
	host, err := decoder.Load(qwen4VLDir(t), decoder.Options{Backend: "cpu", Quant: "int4", Knobs: &decoder.Knobs{"GOINFER_CUDA_FAST_PREFILL": "0"}})
	if err != nil {
		t.Fatal(err)
	}
	defer host.Close()
	H := host.Config().HiddenDim
	rows := make([][]float32, len(c.ids))
	for i, id := range c.ids {
		rows[i] = host.EmbedResidentForTest(id)
		if i >= c.imgStart && i < c.imgStart+c.nImg {
			k := i - c.imgStart
			copy(rows[i][:H], c.feats[k*H:(k+1)*H])
		}
	}
	type runner struct {
		prefill func(context.Context, [][]float32, int, [][3]int) ([]float32, error)
		forward func([]float32, int, int) ([]float32, error)
		reset   func()
	}
	trace := func(r runner) [][]float32 {
		r.reset()
		l, err := r.prefill(context.Background(), rows, 0, c.mropePos)
		if err != nil {
			t.Fatalf("m-RoPE prefill: %v", err)
		}
		out := [][]float32{slices.Clone(l)}
		for i := range 8 {
			pos := len(c.ids) + i
			if l, err = r.forward(host.EmbedResidentForTest(argmaxF32(l)), pos, pos+c.delta()); err != nil {
				t.Fatalf("decode step %d: %v", i, err)
			}
			out = append(out, slices.Clone(l))
		}
		return out
	}
	s := &buildState{m: host}
	whole, err := s.build(false, nil)
	_ = s.kq.Close()
	if err != nil {
		t.Fatal(err)
	}
	if !whole.HybridMRoPEPrefill() {
		whole.Close()
		t.Fatal("the whole model does not claim the hybrid m-RoPE prefill")
	}
	want := trace(runner{whole.PrefillMRoPELast, whole.ForwardMRoPE, whole.Reset})
	whole.Close()
	nLayers := host.Config().NumLayers
	for _, counts := range [][]int{{4, 4}, {3, 3, 2}} {
		t.Run(fmt.Sprint(counts), func(t *testing.T) {
			sr := &splitResident{}
			defer sr.Close()
			lo := 0
			for i, n := range counts {
				p := layerPart{lo: lo, hi: lo + n, dev: 0, head: i == len(counts)-1}
				lo += n
				s := &buildState{m: host, part: p}
				r, err := s.build(false, nil)
				_ = s.kq.Close()
				if err != nil {
					t.Fatalf("range %d-%d: %v", p.lo, p.hi-1, err)
				}
				sr.parts = append(sr.parts, r)
			}
			if lo != nLayers {
				t.Fatalf("the split covers %d of %d layers", lo, nLayers)
			}
			if !sr.hybridMRoPEPrefill() {
				t.Fatal("the split does not claim the hybrid m-RoPE prefill")
			}
			got := trace(runner{sr.PrefillMRoPELast, sr.ForwardMRoPE, sr.Reset})
			for i := range want {
				if !slices.EqualFunc(want[i], got[i], func(a, b float32) bool { return math.Float32bits(a) == math.Float32bits(b) }) {
					t.Errorf("logit row %d (0 the prefill's, then decode) differs from the whole model's: cosine %.8f", i, logitCos(got[i], want[i]))
				}
			}
		})
	}
}

// TestQwen4VL_imageTurnResumesSnapshot: Qwen4-MoE keeps no recurrent checkpoint, but its host prefix snapshots carry its state, so a
// conversation's image turn restores its text turn's snapshot and prefills from there, on one device and on a layer split. Its tokens
// are those of the same prompt prefilled whole, and the text turn after it, which carries a note in the image's place, resumes too.
func TestQwen4VL_imageTurnResumesSnapshot(t *testing.T) {
	requireCUDADevice(t)
	c := readQwen4VLCase(t)
	dir := qwen4VLDir(t)
	cfgPath := dir + "/config.json" // a snapshot needs a prompt of 2048 rows, more than the fixture's 512 positions
	cfg, err := os.ReadFile(cfgPath)
	if err != nil {
		t.Fatal(err)
	}
	long := strings.Replace(string(cfg), `"max_position_embeddings": 512`, `"max_position_embeddings": 4096`, 1)
	if long == string(cfg) {
		t.Fatal("the fixture's config no longer says max_position_embeddings 512")
	}
	if err := os.WriteFile(cfgPath, []byte(long), 0o644); err != nil {
		t.Fatal(err)
	}
	for _, arm := range []struct{ name, split string }{{"one device", ""}, {"split", "even"}} {
		t.Run(arm.name, func(t *testing.T) {
			knobs := decoder.Knobs{"GOINFER_CUDA_FAST_PREFILL": "0", "GOINFER_PREFILL_CHUNK": "256"}
			if arm.split != "" {
				knobs["GOINFER_CUDA_SPLIT"] = arm.split
			}
			m, err := decoder.Load(dir, decoder.Options{Backend: "cuda", Quant: "int4", RequireBackend: true, ResidentContext: 4096, Knobs: &knobs, KVHostBytes: 1 << 30})
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			if _, ok := m.ResidentForwardForTest().(*splitResident); ok != (arm.split != "") {
				t.Fatalf("GOINFER_CUDA_SPLIT=%q built %T", arm.split, m.ResidentForwardForTest())
			}
			text := func(seed, n int) []int {
				ids := make([]int, n)
				for i := range ids {
					ids[i] = (seed+i*53)%200 + 2 // below the fixture's special and image ids
				}
				return ids
			}
			drain := func(toks <-chan int, g *decoder.Generation) []int {
				t.Helper()
				var out []int
				for id := range toks {
					out = append(out, id)
				}
				if err := g.Err(); err != nil {
					t.Fatal(err)
				}
				return out
			}
			said := func(ns string, ids []int) *decoder.Generation {
				t.Helper()
				ctx := decoder.WithKVScope(t.Context(), decoder.KVScope{Keep: len(ids) - 4, Namespace: ns})
				toks, g := m.Generate(ctx, ids, 8, decoder.SamplingParams{})
				drain(toks, g)
				return g
			}
			image := func(ns string, ids []int, pos int) ([]int, *decoder.Generation) {
				t.Helper()
				ctx := decoder.WithKVScope(t.Context(), decoder.KVScope{Namespace: ns})
				toks, g := m.GenerateQwenVL(ctx, ids, pos, c.nImg, 1, func() ([]float32, error) { return c.feats, nil }, c.grid, 2, c.imgTok, 24, decoder.SamplingParams{})
				out := drain(toks, g)
				if !g.ImgPrefillResident {
					t.Fatalf("%s: the image turn did not prefill on the resident (%s)", ns, g.ImgPrefillDecline)
				}
				return out, g
			}

			p1 := text(1, 2400)
			said("chat", p1)
			at := len(p1) - 4 + 60
			p2 := slices.Concat(p1[:len(p1)-4], text(7, 60), slices.Repeat([]int{c.imgTok}, c.nImg), text(9, 120))
			got, g := image("chat", p2, at)
			if g.PrefillReused < 2048 || g.PrefillReused > at || g.KVSnapRestored != g.PrefillReused {
				t.Errorf("the image turn reused %d rows (%d from a snapshot); want the text turn's snapshot, before the image at %d", g.PrefillReused, g.KVSnapRestored, at)
			}
			cold, gc := image("cold", p2, at)
			if gc.PrefillReused != 0 {
				t.Fatalf("the reference reused %d rows; it must prefill whole", gc.PrefillReused)
			}
			if len(got) == 0 || !slices.Equal(got, cold) {
				t.Errorf("resumed %v, whole-prompt prefill %v", got, cold)
			}
			p3 := slices.Concat(p1[:len(p1)-4], text(7, 60), text(11, 20), text(9, 120), text(13, 40))
			if g := said("chat", p3); g.PrefillReused < 2048 || g.PrefillReused > at {
				t.Errorf("the text turn after the image reused %d rows, want the snapshot before row %d", g.PrefillReused, at)
			}
		})
	}
}

// An image turn on a Qwen3.5+ MoE hybrid (qwen3_5_moe-tiny: three Gated-DeltaNet layers, one full-attention layer, every layer's FFN
// routed) prefills and decodes on the CUDA resident, fully resident and through the expert cache with two slots of four experts, against
// the CPU at int4 over the same prompt and image features (standing in for a tower, as the fixture is text-only; its config's
// mrope_section, which a text turn never reads, is set to [2 1 1] to fit its rotary half of 4). Each arm must claim the
// hybrid m-RoPE prefill and rotate by the interleaved layout; its last-token logits after the image must be within 0.9999 cosine of the
// CPU's and drop below that with the image rows rotated as text (the plant); two turns, the second a strict extension, must take the
// resident prefill and give the CPU's greedy continuation. The expert-cache arm's logits must be bit-identical to the resident arm's,
// with misses counted.
func TestGenerateQwenVL_moeHybridResidentPrefillMatchesCPU(t *testing.T) {
	requireCUDADevice(t)
	path := moeHybridImageFixture(t)
	cpuM, err := decoder.Load(path, decoder.Options{Quant: "int4"})
	if err != nil {
		t.Fatalf("load (cpu): %v", err)
	}
	defer cpuM.Close()
	hidden, _, _, _, _, _, vocab := cpuM.Dims()
	const side, merge = 4, 2
	imageToken := vocab - 1
	text := func(seed, n int) []int {
		ids := make([]int, n)
		for i := range ids {
			ids[i] = (seed + i*53 + 11) % (vocab - 1)
		}
		return ids
	}
	feats := make([]float32, side*side*hidden)
	for i := range feats {
		feats[i] = float32((i*37)%193)/193*0.5 - 0.25
	}
	grid := [][3]int{{1, merge * side, merge * side}}
	const imgStart = 12
	ids := slices.Concat(text(1, imgStart), slices.Repeat([]int{imageToken}, side*side), text(2, 10))
	mropePos, err := decoder.MRopePositionsForTest(ids, imageToken, grid, merge)
	if err != nil {
		t.Fatal(err)
	}
	textPos, err := decoder.MRopePositionsForTest(ids, -1, nil, merge) // every row rotated as text: the plant
	if err != nil {
		t.Fatal(err)
	}
	wantLogits, err := cpuM.PrefillLogitsQwenVLForTest(context.Background(), ids, feats, imgStart, side*side, mropePos, cpuM.NewCache(len(ids)+8))
	if err != nil {
		t.Fatalf("cpu prefill: %v", err)
	}
	run := func(m *decoder.Model, ids []int) ([]int, *decoder.Generation) {
		stream, gen := m.GenerateQwenVL(context.Background(), ids, imgStart, side*side, 0xfeed,
			func() ([]float32, error) { return feats, nil }, grid, merge, imageToken, 8, decoder.SamplingParams{})
		var out []int
		for id := range stream {
			out = append(out, id)
		}
		if e := gen.Err(); e != nil {
			t.Fatalf("generation: %v", e)
		}
		return out, gen
	}
	var residentLogits []float32
	for _, arm := range []struct {
		name  string
		cache bool
	}{{"resident", false}, {"expert cache, 2 slots", true}} {
		o := decoder.Options{Backend: "cuda", Quant: "int4", ResidentContext: 512, MoECacheExperts: arm.cache}
		if arm.cache {
			o.MoECacheSlots = 2
		}
		gpuM, err := decoder.Load(path, o)
		if err != nil {
			t.Fatalf("%s: load (cuda): %v", arm.name, err)
		}
		r := mustResident(t, gpuM)
		if !r.HybridMRoPEPrefill() {
			gpuM.Close()
			t.Fatalf("%s: the resident does not claim the hybrid m-RoPE prefill for an MoE hybrid", arm.name)
		}
		if !decoder.HybridImagePrefillDeclared("cuda", true) {
			t.Errorf("%s: the resident claims an MoE hybrid's image prefill and the support table does not declare it", arm.name)
		}
		if arm.cache && (!r.cacheExperts || r.cacheSlots != 2) {
			gpuM.Close()
			t.Fatalf("%s: the expert cache did not engage with 2 slots (cacheExperts=%v, slots=%d)", arm.name, r.cacheExperts, r.cacheSlots)
		}
		if r.mropeMode != 1 {
			gpuM.Close()
			t.Fatalf("%s: m-RoPE mode %d for the interleaved Qwen3.5 layout, want 1", arm.name, r.mropeMode)
		}
		r.Reset()
		got, _, err := gpuM.ResidentMRoPEPrefillForTest(context.Background(), r, ids, feats, imgStart, side*side, mropePos)
		if err != nil {
			gpuM.Close()
			t.Fatalf("%s: resident m-RoPE prefill: %v", arm.name, err)
		}
		got = slices.Clone(got)
		c := logitCos(got, wantLogits)
		r.Reset()
		planted, _, err := gpuM.ResidentMRoPEPrefillForTest(context.Background(), r, ids, feats, imgStart, side*side, textPos)
		if err != nil {
			gpuM.Close()
			t.Fatalf("%s: resident m-RoPE prefill (plant): %v", arm.name, err)
		}
		cp := logitCos(planted, wantLogits)
		t.Logf("%s: resident vs CPU last-token logits cosine %.6f; image rows rotated as text %.6f", arm.name, c, cp)
		if c < 0.9999 {
			t.Errorf("%s: resident vs CPU last-token logits cosine %.6f < 0.9999 (same int4 weights, same image features)", arm.name, c)
		}
		if cp >= 0.9999 {
			t.Errorf("%s: the image rows rotated as text stay at cosine %.6f: the gate cannot see the image rotation", arm.name, cp)
		}
		if !arm.cache {
			residentLogits = got
		} else {
			for j := range got {
				if math.Float32bits(got[j]) != math.Float32bits(residentLogits[j]) {
					t.Errorf("%s: logit %d is %v, the resident arm's %v: the cache must not change a bit", arm.name, j, got[j], residentLogits[j])
					break
				}
			}
		}
		r.Reset()
		for turn, ids := range [][]int{ids, slices.Concat(ids, text(3, 3))} {
			want, cg := run(cpuM, ids)
			got, gg := run(gpuM, ids)
			if cg.ImgPrefillResident {
				t.Fatalf("%s, turn %d: the CPU reference reports a resident prefill", arm.name, turn+1)
			}
			if !gg.ImgPrefillResident {
				t.Fatalf("%s, turn %d: the resident prefill did not run (%s)", arm.name, turn+1, gg.ImgPrefillDecline)
			}
			if !slices.Equal(got, want) {
				t.Errorf("%s, turn %d: resident continuation %v, CPU %v", arm.name, turn+1, got, want)
			} else {
				t.Logf("%s, turn %d: %v, the CPU's", arm.name, turn+1, got)
			}
		}
		if arm.cache {
			if _, misses := r.CacheStatsForTest(); misses == 0 {
				t.Errorf("%s: the cache never missed: the arm did not exercise a copied-in expert", arm.name)
			}
		}
		gpuM.Close()
	}
}

// moeHybridImageFixture is decoder/testdata/qwen3_5_moe-tiny in a temporary directory, its weights linked and its config's mrope_section
// set to [2 1 1] (the rotary half of its 32-wide heads at partial_rotary_factor 0.25 is 4).
func moeHybridImageFixture(t *testing.T) string {
	t.Helper()
	src, err := filepath.Abs("../../decoder/testdata/qwen3_5_moe-tiny")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(src, "model.safetensors")); err != nil {
		t.Fatalf("the tracked fixture is missing: %v", err)
	}
	raw, err := os.ReadFile(filepath.Join(src, "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	var cfg map[string]any
	if err := json.Unmarshal(raw, &cfg); err != nil {
		t.Fatal(err)
	}
	rp, ok := cfg["rope_parameters"].(map[string]any)
	if !ok {
		t.Fatal("the fixture's config has no rope_parameters")
	}
	rp["mrope_section"] = []int{2, 1, 1}
	dir := t.TempDir()
	out, err := json.Marshal(cfg)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "config.json"), out, 0o644); err != nil {
		t.Fatal(err)
	}
	for _, f := range []string{"model.safetensors", "generation_config.json"} {
		if err := os.Symlink(filepath.Join(src, f), filepath.Join(dir, f)); err != nil {
			t.Fatal(err)
		}
	}
	return dir
}
