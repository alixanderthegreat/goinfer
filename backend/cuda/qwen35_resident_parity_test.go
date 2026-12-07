//go:build cuda && goinfer_testhooks

package cuda

import (
	"context"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"

	gc "github.com/eitamring/gocudrv/cuda"
	"github.com/townsendmerino/goinfer/decoder"
)

// Whole-model parity for the Gated-DeltaNet hybrid ON CUDA: the resident runner vs the
// CPU program walker, fed the SAME fixed token sequence, logits compared as the run gets long.
//
// Long is the point. Three of every four layers carry a recurrent state that COMPOUNDS, so the
// wiring errors this family invites — a mixer misroute, a conv ring slip, the state left un-reset,
// the value-head → key-head GVA map inverted — do not show as a bad first token. They show as a
// cosine that decays. A single-token check would pass on all of them.
//
// The gated softmax layers are gated here too, and they are the half the residency PLAN did not
// anticipate: q_proj is double width ([query ‖ gate] per head) and the context is scaled by
// sigmoid(gate) before o_proj. Reading that weight as an ordinary q_proj produces plausible logits
// from the wrong tensor, which is exactly what an argmax-only check would wave through.
func TestQwen35ResidentParityCUDA(t *testing.T) {
	if os.Getenv("GOINFER_DNET_PARITY_CUDA") == "" {
		t.Skip("qwen3.5 DeltaNet resident parity (set GOINFER_DNET_PARITY_CUDA=1)")
	}
	if err := gc.Init(); err != nil {
		t.Skipf("cuInit failed (no driver): %v", err)
	}
	if _, err := gc.GetDevice(0); err != nil {
		t.Skipf("no CUDA device: %v", err)
	}
	// BOTH siblings. The MoE one is load-bearing twice over: it is the only CUDA coverage of a
	// DeltaNet mixer paired with a sparse FFN in the same layer, AND the only coverage of the
	// SIGMOID-GATED shared expert (qwen3_5_moe carries shared_expert_gate, inherited from
	// Qwen2-MoE) that FeatMoEGatedShared claims. That feature is declared on the strength of
	// this subtest, not ahead of it.
	// int4 for the MoE one, and that is a real constraint rather than a convenience: this
	// backend's stacked-expert GEMVs are W4A8 only and decline int8 experts outright. The dense
	// sibling has no experts, so it runs at the same int8int8 the WebGPU gate uses.
	for _, fx := range []struct{ name, quant string }{
		{"qwen3_5-tiny", "int8int8"},
		{"qwen3_5_moe-tiny", "int4"},
	} {
		t.Run(fx.name, func(t *testing.T) {
			qwen35ResidentParityCUDA(t, "../../decoder/testdata/"+fx.name, fx.quant)
		})
	}
	if ck := os.Getenv("GOINFER_DNET_CKPT_CUDA"); ck != "" { // a bigger/real checkpoint, opt-in
		t.Run("env", func(t *testing.T) { qwen35ResidentParityCUDA(t, ck, "int8int8") })
	}
}

func qwen35ResidentParityCUDA(t *testing.T, ckpt, quant string) {
	if _, err := os.Stat(ckpt + "/model.safetensors"); err != nil {
		// Stat the weights, not the directory, so a partial or absent external fixture skips cleanly.
		t.Skipf("no qwen3_5 fixture at %s (committed tiny fixtures are in decoder/testdata; refforward's docs/anchors.md names their pin script): %v", ckpt, err)
	}
	if v := os.Getenv("GOINFER_DNET_QUANT_CUDA"); v != "" {
		quant = v
	}

	mRes, err := decoder.Load(ckpt, decoder.Options{Backend: "cuda", Quant: quant})
	if err != nil {
		t.Fatalf("load cuda: %v", err)
	}
	defer mRes.Close()
	rf := mRes.ResidentForwardForTest()
	if rf == nil {
		// Non-vacuity: this test is worthless if it silently measures CPU-vs-CPU, and a declined
		// residency is exactly how that happens.
		t.Fatalf("qwen3.5 did not go resident (BuildResident refused) — decode path %q; decline: %s", mRes.DecodePath(), mRes.ResidentDecline())
	}
	t.Logf("resident decode path: %s", mRes.DecodePath())

	// The CPU arm runs at the SAME weight quant, so what is being measured is WIRING, not the
	// int8 gap. The resident path still quantizes activations the CPU keeps in f32, which is the
	// floor this cosine sits on — it should be flat, not decaying.
	mCPU, err := decoder.Load(ckpt, decoder.Options{Backend: "cpu", Quant: quant})
	if err != nil {
		t.Fatalf("load cpu: %v", err)
	}
	defer mCPU.Close()

	ntok := 128
	if v := os.Getenv("GOINFER_DNET_NTOK_CUDA"); v != "" {
		if n, e := strconv.Atoi(v); e == nil {
			ntok = n
		}
	}
	_, _, _, _, _, _, vocab := mCPU.Dims()
	checks := map[int]bool{1: true, 2: true, 4: true, 8: true, 16: true, 64: true, 128: true, 512: true}

	cache := mCPU.NewCache(ntok + 1)
	rf.Reset()
	worst, first, agree := 1.0, 1.0, 0
	var firstRun [][]float32 // the resident's own opening logits, for the replay check below
	for i := range ntok {
		tok := (i*131 + 7) % vocab
		lc, err := mCPU.ForwardForTest(tok, cache)
		if err != nil {
			t.Fatalf("cpu forward[%d]: %v", i, err)
		}
		lr, err := rf.Forward(mRes.EmbedResidentForTest(tok), i)
		if err != nil {
			t.Fatalf("resident forward[%d]: %v", i, err)
		}
		if len(firstRun) < 16 {
			firstRun = append(firstRun, slices.Clone(lr))
		}
		if argmaxF32(lc) == argmaxF32(lr) {
			agree++
		}
		cos, maxAbs := cosF32(lc, lr)
		if i == 0 {
			first = cos
		}
		if cos < worst {
			worst = cos
		}
		if checks[i+1] || i+1 == ntok {
			t.Logf("  tok %4d: cosine=%.6f maxAbs=%.4g argmax_match=%v", i+1, cos, maxAbs, argmaxF32(lc) == argmaxF32(lr))
		}
	}
	t.Logf("  worst cosine over %d tokens: %.6f (tok1 %.6f, drift %.4f); argmax agree %d/%d",
		ntok, worst, first, first-worst, agree, ntok)

	// DRIFT is the wiring signal, and it is checked separately from the absolute floor on
	// purpose: a recurrence that is merely coarse sits flat and low, while one that is wired
	// wrong decays. Conflating the two into a single floor loses that distinction — and it is
	// the distinction that says whether to widen a tolerance or go find a bug.
	if first-worst > 0.02 {
		t.Errorf("cosine DRIFTS over the run: tok1 %.6f → worst %.6f (Δ%.4f). The recurrent state "+
			"compounds; a decaying cosine is a wiring error, not quantization noise", first, worst, first-worst)
	}
	if worst < 0.95 {
		t.Errorf("worst cosine %.6f < 0.95 — below the resident-path floor the other families hold", worst)
	}

	// SECOND GENERATION on the same model — a REPLAY, not another CPU comparison.
	//
	// The recurrent state compounds and is NOT positional, so unlike a KV cache the next sequence
	// cannot simply overwrite it; it has to be zeroed (audit C-01). The first loop cannot see
	// that: the state buffers are allocated zeroed, so a runner that never resets still passes
	// its first generation.
	//
	// Comparing generation 2 against the CPU does not see it either — measured. Deleting the
	// DeltaNet arm of residentDecoder.Reset and re-running left the cosine above 0.95, because
	// the decay gate shrinks the stale state faster than 16 tokens of comparison can notice. So
	// this replays the FIRST run's opening tokens and requires the resident to reproduce ITS OWN
	// logits. Same inputs + same (reset) state ⇒ the same output, to f32 determinism — a bound
	// nothing but leftover state can break, and one no tolerance argument can absorb.
	const replay = 16
	rf.Reset()
	worstReplay := 1.0
	for i := range replay {
		lr, err := rf.Forward(mRes.EmbedResidentForTest((i*131+7)%vocab), i)
		if err != nil {
			t.Fatalf("resident replay[%d]: %v", i, err)
		}
		if cos, _ := cosF32(firstRun[i], lr); cos < worstReplay {
			worstReplay = cos
		}
	}
	t.Logf("  replay of the first %d tokens after Reset: worst self-cosine %.9f", replay, worstReplay)
	if worstReplay < 0.9999999 {
		t.Errorf("replaying the same tokens after Reset gives DIFFERENT logits (worst self-cosine "+
			"%.9f): the recurrent state carried over from the first sequence. residentDecoder.Reset "+
			"must zero {win, dnState}, not just Mamba's {win, ssm}", worstReplay)
	}
}

// Olmo Hybrid on CUDA against the CPU. The family's DeltaNet layers
// widen the write gate to [0, 2) (NegEigval) and run the output norm at an epsilon of their own (ONormEps); the bar is the one
// the other DeltaNet families hold in TestQwen35ResidentParityCUDA: worst cosine >= 0.95, drift <= 0.02, and the replay after
// Reset reproducing the first run. Each setting is then dropped at the build (dnSettingPlantForTest) and the run is scored
// again against the same CPU logits.

const olmoParityTokens = 128

// olmoParity is one CUDA run against the CPU's logits at the same tokens.
type olmoParity struct {
	worst, first, replay float64
	agree                int
}

func (p olmoParity) red() bool {
	return p.first-p.worst > 0.02 || p.worst < 0.95 || p.replay < 0.9999999
}

func olmoCPULogits(t *testing.T, ckpt, quant string) ([][]float32, int) {
	t.Helper()
	m, err := decoder.Load(ckpt, decoder.Options{Backend: "cpu", Quant: quant})
	if err != nil {
		t.Fatalf("load cpu: %v", err)
	}
	defer m.Close()
	_, _, _, _, _, _, vocab := m.Dims()
	cache := m.NewCache(olmoParityTokens + 1)
	out := make([][]float32, olmoParityTokens)
	for i := range olmoParityTokens {
		l, err := m.ForwardForTest((i*131+7)%vocab, cache)
		if err != nil {
			t.Fatalf("cpu forward[%d]: %v", i, err)
		}
		out[i] = slices.Clone(l)
	}
	return out, vocab
}

func olmoCUDARun(t *testing.T, ckpt, quant string, cpu [][]float32, vocab, plant int) olmoParity {
	t.Helper()
	dnSettingPlantForTest = plant
	defer func() { dnSettingPlantForTest = 0 }()
	m, err := decoder.Load(ckpt, decoder.Options{Backend: "cuda", Quant: quant})
	if err != nil {
		t.Fatalf("load cuda: %v", err)
	}
	defer m.Close()
	rf := m.ResidentForwardForTest()
	if rf == nil {
		t.Fatalf("olmo_hybrid did not go resident on CUDA (path %q): %s", m.DecodePath(), m.ResidentDecline())
	}
	rf.Reset()
	p := olmoParity{worst: 1, first: 1, replay: 1}
	var opening [][]float32
	for i := range olmoParityTokens {
		lr, err := rf.Forward(m.EmbedResidentForTest((i*131+7)%vocab), i)
		if err != nil {
			t.Fatalf("resident forward[%d]: %v", i, err)
		}
		if len(opening) < 16 {
			opening = append(opening, slices.Clone(lr))
		}
		if argmaxF32(cpu[i]) == argmaxF32(lr) {
			p.agree++
		}
		cos, _ := cosF32(cpu[i], lr)
		if i == 0 {
			p.first = cos
		}
		p.worst = min(p.worst, cos)
	}
	rf.Reset()
	for i := range opening {
		lr, err := rf.Forward(m.EmbedResidentForTest((i*131+7)%vocab), i)
		if err != nil {
			t.Fatalf("resident replay[%d]: %v", i, err)
		}
		cos, _ := cosF32(opening[i], lr)
		p.replay = min(p.replay, cos)
	}
	return p
}

// olmoParityWithPlants runs the CPU once, the unplanted CUDA build and each plant; it returns the plants' results.
func olmoParityWithPlants(t *testing.T, ckpt, quant string) map[string]olmoParity {
	t.Cleanup(func() { dnSettingPlantForTest = 0 })
	cpu, vocab := olmoCPULogits(t, ckpt, quant)
	base := olmoCUDARun(t, ckpt, quant, cpu, vocab, 0)
	t.Logf("%s at %s, %d tokens: worst cosine %.6f (tok1 %.6f, drift %.4f), argmax agree %d/%d, replay self-cosine %.9f",
		ckpt, quant, olmoParityTokens, base.worst, base.first, base.first-base.worst, base.agree, olmoParityTokens, base.replay)
	if base.red() {
		t.Errorf("olmo_hybrid on CUDA fails the DeltaNet families' bar against the CPU (worst >= 0.95, drift <= 0.02, replay >= 0.9999999)")
	}
	plants := map[string]olmoParity{}
	for _, pl := range []struct {
		name string
		kind int
	}{{"NegEigval dropped", dnSettingPlantDropNegEigval}, {"ONormEps dropped", dnSettingPlantDropONormEps}} {
		p := olmoCUDARun(t, ckpt, quant, cpu, vocab, pl.kind)
		t.Logf("plant %q: worst cosine %.6f (tok1 %.6f, drift %.4f), argmax agree %d/%d, red=%v",
			pl.name, p.worst, p.first, p.first-p.worst, p.agree, olmoParityTokens, p.red())
		plants[pl.name] = p
	}
	return plants
}

// O-2: the tiny fixture. Both plants must be red (the ONormEps one too, which O-2 read at 0.620; the kernel chain carries it as
// well, O-1).
func TestOlmoHybridResidentParityCUDA_tiny(t *testing.T) {
	const ckpt = "../../testdata/olmo_hybrid-tiny"
	requireDeviceAndFixture(t, ckpt)
	if _, err := os.Stat(ckpt + "/model.safetensors"); err != nil {
		t.Skipf("no olmo_hybrid-tiny weights: %v", err)
	}
	plants := olmoParityWithPlants(t, ckpt, "int8int8")
	for _, name := range []string{"NegEigval dropped", "ONormEps dropped"} {
		if !plants[name].red() {
			t.Errorf("the %s plant is not red at the family bar on olmo_hybrid-tiny", name)
		}
	}
}

// O-3: a real checkpoint, named by GOINFER_OLMO_HYBRID_CKPT (from ~/models, never the archive), at int4 on both sides. Both
// plants are logged; neither is required red.
func TestOlmoHybridResidentParityCUDA_real(t *testing.T) {
	ckpt := os.Getenv("GOINFER_OLMO_HYBRID_CKPT")
	if ckpt == "" {
		t.Skip("set GOINFER_OLMO_HYBRID_CKPT to a real Olmo Hybrid checkpoint")
	}
	requireDeviceAndFixture(t, ckpt)
	olmoParityWithPlants(t, ckpt, "int4")
}

// O-4: olmo_hybrid-tiny builds resident on CUDA under the KV options the admission census's olmo_hybrid cells read, which
// OP4cu-c1's table declined: the default, the resident cache at f32, and the CPU-side KV cache at i8 and f16 (KVQuant, serve's
// --kv mapped onto the CPU cache). A resident cache at f16 or i8 (KVPrecision) is refused at load for this family before the
// build, by the f16 KV family list and the missing CUDA int8 KV cache, on main as here; the test requires those two refused by
// the KV cache.
func TestOlmoHybridResident_kvOptions(t *testing.T) {
	const ckpt = "../../testdata/olmo_hybrid-tiny"
	requireDeviceAndFixture(t, ckpt)
	if _, err := os.Stat(ckpt + "/model.safetensors"); err != nil {
		t.Skipf("no olmo_hybrid-tiny weights: %v", err)
	}
	for _, c := range []struct {
		name     string
		o        decoder.Options
		required bool
	}{
		{"default", decoder.Options{}, true},
		{"KVPrecision f32", decoder.Options{KVPrecision: "f32"}, true},
		{"KVQuant i8", decoder.Options{KVQuant: "i8"}, true},
		{"KVQuant f16", decoder.Options{KVQuant: "f16"}, true},
		{"KVPrecision f16", decoder.Options{KVPrecision: "f16"}, false},
		{"KVPrecision i8", decoder.Options{KVPrecision: "i8"}, false},
	} {
		o := c.o
		o.Backend, o.Quant = "cuda", "int8int8"
		m, err := decoder.Load(ckpt, o)
		if err != nil {
			if c.required {
				t.Errorf("%s: load: %v", c.name, err)
			} else if !strings.Contains(err.Error(), "cannot be delivered on the cuda KV cache") {
				t.Errorf("%s: refused at load, but not by the KV cache: %v", c.name, err)
			} else {
				t.Logf("%s: refused at load by the KV cache, as on main (not this change's): %v", c.name, err)
			}
			continue
		}
		if !c.required {
			m.Close()
			t.Errorf("%s: loaded; the resident KV cache refuses it for this family", c.name)
			continue
		}
		if m.ResidentForwardForTest() == nil {
			t.Errorf("%s: not resident (path %q): %s", c.name, m.DecodePath(), m.ResidentDecline())
		} else {
			t.Logf("%s: resident, path %s", c.name, m.DecodePath())
		}
		m.Close()
	}
}

// W16A32 on CUDA (w16.go) against the CPU over the same bf16 weights, on a synthetic dense Qwen3.5 BF16 GGUF
// (decoder.WriteQwen35BF16TinyGGUFForTest: three Gated-DeltaNet layers and a gated full-attention layer). Both sides multiply
// the file's bf16 weights by f32 activations, so the logits differ only by f32 summation order, and greedy decoding must agree
// token for token. The bars: every argmax equal, worst cosine >= qwen35BF16MinCos, worst max|diff|/max|logit| <= qwen35BF16MaxRel.
// The same file loaded int8int8 on CUDA is the contrast: its error must be far above the bf16 path's, or the comparison could
// not tell the two apart.

const (
	qwen35BF16Tokens = 96
	qwen35BF16MinCos = 0.99999
	qwen35BF16MaxRel = 1e-4
)

func qwen35BF16Fixture(t *testing.T) string {
	t.Helper()
	p := filepath.Join(t.TempDir(), "testdata/qwen35-bf16-tiny.gguf") // a written fixture, the heavy tier's small group
	if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := decoder.WriteQwen35BF16TinyGGUFForTest(p); err != nil {
		t.Fatal(err)
	}
	return p
}

// qwen35Compare is one resident run against the CPU's logits at the CPU's own greedy tokens.
type qwen35Compare struct {
	worstCos, worstRel float64
	agree, n           int
}

// compareResidentToCPU feeds both models the CPU's greedy tokens from tok0 and scores the resident's logits at every position.
func compareResidentToCPU(t *testing.T, mRes, mCPU *decoder.Model, n, tok0 int) qwen35Compare {
	t.Helper()
	rf := mRes.ResidentForwardForTest()
	rf.Reset()
	cache := mCPU.NewCache(n + 1)
	c := qwen35Compare{worstCos: 1, n: n}
	tok := tok0
	for i := range n {
		lc, err := mCPU.ForwardForTest(tok, cache)
		if err != nil {
			t.Fatalf("cpu forward[%d]: %v", i, err)
		}
		lr, err := rf.Forward(mRes.EmbedResidentForTest(tok), i)
		if err != nil {
			t.Fatalf("resident forward[%d]: %v", i, err)
		}
		cos, maxAbs := cosF32(lc, lr)
		var maxRef float64
		for _, v := range lc {
			maxRef = max(maxRef, math.Abs(float64(v)))
		}
		c.worstCos, c.worstRel = min(c.worstCos, cos), max(c.worstRel, maxAbs/maxRef)
		if argmaxF32(lc) == argmaxF32(lr) {
			c.agree++
		}
		tok = argmaxF32(lc)
	}
	return c
}

func TestQwen35BF16Resident_matchesCPU(t *testing.T) {
	requireCUDADevice(t)
	path := qwen35BF16Fixture(t)
	mRes, err := decoder.Load(path, decoder.Options{Backend: "cuda", Quant: "bf16"})
	if err != nil {
		t.Fatalf("load cuda bf16: %v", err)
	}
	defer mRes.Close()
	r, ok := mRes.ResidentForwardForTest().(*cudaResident)
	if !ok {
		t.Fatalf("the bf16 load did not go resident on CUDA: %s", mRes.ResidentDecline())
	}
	if !r.w16 {
		t.Fatal("the resident of a bf16 load is not W16A32")
	}
	// Every projection is held as the load's own precision: bf16 matrices, the f32 DeltaNet gate projections, a bf16 head.
	deltas, attns := 0, 0
	for l := range r.layers {
		Ly := &r.layers[l]
		var ws []cudaWQ
		if Ly.isDeltaNet() {
			deltas++
			ws = []cudaWQ{Ly.dnQKV, Ly.dnZ, Ly.dnOut}
			if Ly.dnA.kind != "f32" || Ly.dnB.kind != "f32" {
				t.Errorf("layer %d: DeltaNet gate projections are %q/%q, want f32", l, Ly.dnA.kind, Ly.dnB.kind)
			}
		} else {
			attns++
			ws = []cudaWQ{Ly.q, Ly.k, Ly.v, Ly.o}
		}
		for _, w := range append(ws, Ly.g, Ly.u, Ly.d) {
			if w.kind != "bf16" {
				t.Errorf("layer %d: a projection is %q, want bf16", l, w.kind)
			}
		}
	}
	if deltas != 3 || attns != 1 {
		t.Errorf("%d DeltaNet and %d attention layers, want 3 and 1", deltas, attns)
	}
	if r.lmW.kind != "bf16" {
		t.Errorf("the LM head is %q, want bf16", r.lmW.kind)
	}
	// The device holds what the plan priced: the weight arena is exactly the walk's, and the plan's dense bytes are the arena less
	// its per-buffer alignment (an int8 upload of the same weights would hold about half the plan's bytes).
	s := r.wArenaStats
	plan := mRes.ResidentDenseWeightBytesFor("cuda")
	t.Logf("weight arena %d bytes (%d used, %d missed); plan's dense weight bytes %d", s.size, s.used, s.missed, plan)
	if s.missed != 0 || s.used != s.size {
		t.Errorf("the arena holds %d of %d bytes with %d outside it: the plan's walk and the upload disagree", s.used, s.size, s.missed)
	}
	if slackMax := int64(weightAlign) * 32 * int64(len(r.layers)+1); s.size < plan || s.size-plan > slackMax {
		t.Errorf("arena %d bytes against the plan's %d: more than the alignment of every buffer (%d) apart", s.size, plan, slackMax)
	}
	if batched, why := r.PrefillPath(); !batched || !strings.Contains(why, "bf16") {
		t.Errorf("PrefillPath = %v %q, want the batched path naming its bf16 weight term", batched, why)
	}

	mCPU, err := decoder.Load(path, decoder.Options{Backend: "cpu", Quant: "bf16"})
	if err != nil {
		t.Fatalf("load cpu bf16: %v", err)
	}
	defer mCPU.Close()
	c := compareResidentToCPU(t, mRes, mCPU, qwen35BF16Tokens, 7)
	t.Logf("bf16 W16A32 vs CPU bf16 over %d greedy tokens: worst cosine %.9f, worst max|diff|/max|logit| %.3g, argmax agree %d/%d",
		c.n, c.worstCos, c.worstRel, c.agree, c.n)
	if c.agree != c.n || c.worstCos < qwen35BF16MinCos || c.worstRel > qwen35BF16MaxRel {
		t.Errorf("W16A32 misses the CPU: argmax %d/%d, worst cosine %.9f (bar %g), worst relative %.3g (bar %g)",
			c.agree, c.n, c.worstCos, qwen35BF16MinCos, c.worstRel, qwen35BF16MaxRel)
	}

	// Greedy generation through the load's own decode path (the sequential prefill, then decode) is the CPU's, token for token.
	prompt := []int{3, 141, 59, 26, 5, 35, 89, 79, 32, 38}
	gen := func(m *decoder.Model) []int {
		ch, g := m.Generate(context.Background(), prompt, 48, decoder.SamplingParams{})
		var out []int
		for id := range ch {
			out = append(out, id)
		}
		if err := g.Err(); err != nil {
			t.Fatalf("generate: %v", err)
		}
		return out
	}
	gotRes, gotCPU := gen(mRes), gen(mCPU)
	t.Logf("greedy generation: cuda %d tokens, cpu %d tokens; decode path %q", len(gotRes), len(gotCPU), mRes.DecodePath())
	if len(gotCPU) == 0 || !slices.Equal(gotRes, gotCPU) {
		t.Errorf("greedy generation differs:\n cuda %v\n cpu  %v", gotRes, gotCPU)
	}

	// The contrast: the same file int8int8 on CUDA (int8 weights and activations) is far from the CPU's bf16 logits.
	mI8, err := decoder.Load(path, decoder.Options{Backend: "cuda", Quant: "int8int8"})
	if err != nil {
		t.Fatalf("load cuda int8int8: %v", err)
	}
	defer mI8.Close()
	if mI8.ResidentForwardForTest() == nil {
		t.Fatalf("the int8int8 contrast did not go resident: %s", mI8.ResidentDecline())
	}
	ci8 := compareResidentToCPU(t, mI8, mCPU, qwen35BF16Tokens, 7)
	t.Logf("contrast int8int8 vs CPU bf16: worst cosine %.6f, worst relative %.3g, argmax agree %d/%d", ci8.worstCos, ci8.worstRel, ci8.agree, ci8.n)
	if ci8.worstRel < 10*c.worstRel {
		t.Errorf("the int8int8 contrast (%.3g) is within 10x of the bf16 path (%.3g): the comparison cannot tell them apart", ci8.worstRel, c.worstRel)
	}
}

// TestQwen35BF16Resident_declinesElsewhere: a bf16 load of a family W16A32 does not cover declines its CUDA resident by name and
// runs on the CPU, and the speculative arena and the MTP head decline on a bf16 resident.
func TestQwen35BF16Resident_declinesElsewhere(t *testing.T) {
	requireCUDADevice(t)
	m, err := decoder.Load(filepath.Join("../../testdata", "llama-tiny"), decoder.Options{Backend: "cuda", Quant: "bf16"})
	if err != nil {
		t.Fatalf("load llama-tiny cuda bf16: %v", err)
	}
	defer m.Close()
	if m.ResidentForwardForTest() != nil {
		t.Fatal("a llama bf16 load went resident on CUDA; W16A32 covers the Qwen3.5 family only")
	}
	if why := m.ResidentDecline(); !strings.Contains(why, "bf16") {
		t.Errorf("the decline does not name bf16: %q", why)
	}
	ch, g := m.Generate(context.Background(), []int{1, 2, 3}, 4, decoder.SamplingParams{})
	n := 0
	for range ch {
		n++
	}
	if err := g.Err(); err != nil || n == 0 {
		t.Errorf("the CPU fallback generated %d tokens, err %v", n, err)
	}

	mq, err := decoder.Load(qwen35BF16Fixture(t), decoder.Options{Backend: "cuda", Quant: "bf16"})
	if err != nil {
		t.Fatal(err)
	}
	defer mq.Close()
	r, ok := mq.ResidentForwardForTest().(*cudaResident)
	if !ok {
		t.Fatalf("not resident: %s", mq.ResidentDecline())
	}
	if err := r.PrepareRecurrentSpec(4); err == nil || !strings.Contains(err.Error(), "bf16") || r.dnSpec != nil {
		t.Errorf("the speculative arena on a bf16 resident: err %v (arena kept %v), want a decline naming bf16 and no arena", err, r.dnSpec != nil)
	}
	if _, err := newCUDAMTP(mq.Weights(), r); err == nil || !strings.Contains(err.Error(), "bf16") {
		t.Errorf("the MTP head on a bf16 resident: err %v, want a decline naming bf16", err)
	}
}

// W16A32's batched prefill against the per-token path on the same resident (the synthetic Qwen3.5 BF16 GGUF): the logits after a
// 200-token prompt and the next 32 greedy tokens with their logits. The exact class (the fast levers off) runs the rows kernels,
// each row bit-identical to decode, and must reproduce the per-token path bit for bit. The fast class (the floor lowered to 0 so
// the tiny prompt takes it) runs gemm_bf16f32_tc80, which rounds the activations to bf16: the bars are worst cosine >=
// qwen35BF16TCMinCos, worst max|diff|/max|logit| <= qwen35BF16TCMaxRel, every greedy token equal, and it must differ from the
// per-token bits somewhere, or the arm did not run the tensor cores.

const (
	qwen35BF16TCMinCos = 0.9999
	qwen35BF16TCMaxRel = 1e-2
)

func TestQwen35BF16Prefill_matchesPerToken(t *testing.T) {
	requireCUDADevice(t)
	path := qwen35BF16Fixture(t)
	const promptLen, decode = 200, 32
	for _, arm := range []struct {
		name  string
		knobs decoder.Knobs
		exact bool
	}{
		{"exact", decoder.Knobs{"GOINFER_CUDA_FAST_PREFILL": "0"}, true},
		{"tc80", decoder.Knobs{"GOINFER_CUDA_FAST_PREFILL_FLOOR": "0"}, false},
	} {
		t.Run(arm.name, func(t *testing.T) {
			m, err := decoder.Load(path, decoder.Options{Backend: "cuda", Quant: "bf16", Knobs: &arm.knobs})
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			r, ok := m.ResidentForwardForTest().(*cudaResident)
			if !ok {
				t.Fatalf("not resident: %s", m.ResidentDecline())
			}
			if batched, why := r.PrefillPath(); !batched || !strings.Contains(why, "bf16") {
				t.Fatalf("PrefillPath = %v %q, want the batched path naming its bf16 weight term", batched, why)
			}
			if !arm.exact && r.fBF16TC == (Pipeline{}) {
				t.Skip("gemm_bf16f32_tc80 did not load here (a device below sm_80)")
			}
			_, _, _, _, _, _, vocab := m.Dims()
			embs := make([][]float32, promptLen)
			for i := range embs {
				embs[i] = m.EmbedResidentForTest((i*131 + 7) % vocab)
			}
			// run is one prompt and greedy continuation: the prompt by prefill (batched) or by Forward per token.
			run := func(batched bool) (last []float32, ids []int, logits [][]float32) {
				r.Reset()
				if batched {
					l, err := r.PrefillLast(context.Background(), embs, 0)
					if err != nil {
						t.Fatalf("prefill: %v", err)
					}
					last = slices.Clone(l)
				} else {
					for i, e := range embs {
						l, err := r.Forward(e, i)
						if err != nil {
							t.Fatalf("forward[%d]: %v", i, err)
						}
						last = slices.Clone(l)
					}
				}
				cur := last
				for j := range decode {
					id := argmaxF32(cur)
					ids = append(ids, id)
					l, err := r.Forward(m.EmbedResidentForTest(id), promptLen+j)
					if err != nil {
						t.Fatalf("decode[%d]: %v", j, err)
					}
					cur = slices.Clone(l)
					logits = append(logits, cur)
				}
				return last, ids, logits
			}
			refLast, refIDs, refLogits := run(false)
			gotLast, gotIDs, gotLogits := run(true)
			worstCos, worstRel, bitDiff := 1.0, 0.0, 0
			for i, pair := range append([][2][]float32{{refLast, gotLast}}, func() (ps [][2][]float32) {
				for j := range refLogits {
					ps = append(ps, [2][]float32{refLogits[j], gotLogits[j]})
				}
				return ps
			}()...) {
				cos, maxAbs := cosF32(pair[0], pair[1])
				var maxRef float64
				for k, v := range pair[0] {
					maxRef = max(maxRef, math.Abs(float64(v)))
					if math.Float32bits(v) != math.Float32bits(pair[1][k]) {
						bitDiff++
					}
				}
				worstCos, worstRel = min(worstCos, cos), max(worstRel, maxAbs/maxRef)
				if i == 0 {
					t.Logf("%s: logits after the %d-token prompt, batched vs per-token: cosine %.9f, max|diff|/max|logit| %.3g", arm.name, promptLen, cos, maxAbs/maxRef)
				}
			}
			t.Logf("%s: over the prompt's last logits and %d greedy steps: worst cosine %.9f, worst relative %.3g, %d logits not bit-equal; greedy tokens equal %v",
				arm.name, decode, worstCos, worstRel, bitDiff, slices.Equal(refIDs, gotIDs))
			if !slices.Equal(refIDs, gotIDs) {
				t.Errorf("%s: greedy tokens after the batched prefill differ from the per-token path:\n batched   %v\n per-token %v", arm.name, gotIDs, refIDs)
			}
			if arm.exact {
				if bitDiff != 0 {
					t.Errorf("exact: %d logits differ from the per-token path's bits; the exact class must reproduce it", bitDiff)
				}
				return
			}
			if worstCos < qwen35BF16TCMinCos || worstRel > qwen35BF16TCMaxRel {
				t.Errorf("tc80: worst cosine %.9f (bar %g), worst relative %.3g (bar %g)", worstCos, qwen35BF16TCMinCos, worstRel, qwen35BF16TCMaxRel)
			}
			if bitDiff == 0 {
				t.Error("tc80: every logit equals the per-token path's bits, so the pass did not run the tensor-core GEMM")
			}
		})
	}
}

// TestLayerSplit_headOnLastRangeOnly: a layer split plans the LM head on its last range only (layerPart.holdsHead), which runs it;
// an earlier range plans none, so its device holds no copy, and the split's fit check (walkWeightBuffers over the plan) prices
// none. A whole-model build plans it. Planning only: no device is opened.
func TestLayerSplit_headOnLastRangeOnly(t *testing.T) {
	m, err := decoder.Load(qwen35BF16Fixture(t), decoder.Options{Backend: "cpu", Quant: "bf16"})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	_, _, _, _, _, _, vocab := m.Dims()
	for _, c := range []struct {
		part layerPart
		head bool
	}{{layerPart{}, true}, {layerPart{lo: 0, hi: 2, dev: 0}, false}, {layerPart{lo: 2, hi: 4, dev: 1}, true}} {
		s := &buildState{m: m, part: c.part, plans: true}
		if e := s.admit(); e != nil {
			t.Fatalf("range %+v: admit: %v", c.part, e)
		}
		if e := s.planLayers(); e != nil {
			t.Fatalf("range %+v: plan: %v", c.part, e)
		}
		var headBytes int64
		walkWeightBuffers(s.hlm, func(n int64, _ bool) { headBytes += n })
		t.Logf("range %+v: head planned %v, %d bytes", c.part, s.hlm.N > 0, headBytes)
		if got := s.hlm.N > 0; got != c.head || (c.head && (s.hlm.N != vocab || headBytes == 0)) || (!c.head && headBytes != 0) {
			t.Errorf("range %+v: head planned %v (%d rows, %d bytes), want %v", c.part, got, s.hlm.N, headBytes, c.head)
		}
	}
}
