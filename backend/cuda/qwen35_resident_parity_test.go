//go:build cuda && goinfer_testhooks

package cuda

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"maps"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	gc "github.com/eitamring/gocudrv/cuda"
	"github.com/townsendmerino/aikit/v2/linalg"
	"github.com/townsendmerino/aikit/v2/mmap"
	"github.com/townsendmerino/aikit/v2/safetensors"
	gpu "github.com/townsendmerino/goinfer/backend/cuda/internal/gpudev"
	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/decoder/mtp"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
	"github.com/townsendmerino/goinfer/internal/runtime/cpuengine"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
	"github.com/townsendmerino/goinfer/internal/testassets"
	"github.com/townsendmerino/goinfer/internal/testgate"
	"github.com/townsendmerino/goinfer/tokenizer"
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
		{"olmicro-tiny", "int4"},
		{"lfm3-tiny", "int4"},
		{"spark2-5-tiny", "int4"},
		{"glm4-tiny", "int4"},
		{"exaone4-tiny", "int4"},
		{"olmo2-tiny", "int4"},
		{"granitemoe-tiny", "int4"},
		{"starcoder2-tiny", "int4"},
		{"gpt-bigcode-tiny", "int4"},
		{"qwen1-tiny", "int4"},
		{"arcee-tiny", "int4"},
		{"seed-oss-tiny", "int4"},
		{"ernie4-5-tiny", "int4"},
		{"helium-tiny", "int4"},
		{"stablelm-tiny", "int4"},
		{"olmo-tiny", "int4"},
		{"hunyuan-dense-tiny", "int4"},
		{"olmoe-tiny", "int4"},
		{"dots1-tiny", "int4"},
		{"glm1-tiny", "int4"},
		{"hunyuan-moe-tiny", "int4"},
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

// qwen35BF16Fixture writes the synthetic bf16 GGUF with nextn NextN/MTP blocks (0 or 1).
func qwen35BF16Fixture(t *testing.T, nextn int) string {
	t.Helper()
	p := filepath.Join(t.TempDir(), "testdata/qwen35-bf16-tiny.gguf") // a written fixture, the heavy tier's small group
	if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := decoder.WriteQwen35BF16TinyGGUFForTest(p, nextn); err != nil {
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
	path := qwen35BF16Fixture(t, 0)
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
// runs on the CPU.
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
	path := qwen35BF16Fixture(t, 0)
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
	m, err := decoder.Load(qwen35BF16Fixture(t, 0), decoder.Options{Backend: "cpu", Quant: "bf16"})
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

// Speculative decoding on a W16A32 resident, on the synthetic Qwen3.5 BF16 GGUF: the batched verify (its head batched over f32
// rows, headGemv) holds G1a and G1b as the int8 loads do, and the MTP head's block runs W16A32 beside the target, drafting what the
// CPU's head drafts, and greedy output with the head drafting equals greedy output without it, token for token.

// loadW16 loads path bf16 on CUDA, with its MTP head kept when mtpHead is set, and checks the resident is W16A32.
func loadW16(t *testing.T, path string, mtpHead bool) (*decoder.Model, *cudaResident) {
	t.Helper()
	requireCUDADevice(t)
	opts := decoder.Options{Backend: "cuda", RequireBackend: true, Quant: "bf16", ResidentContext: 512}
	if mtpHead {
		opts.DirectLoad, opts.Knobs = true, &decoder.Knobs{"GOINFER_MTP": "1"}
	}
	mc, err := decoder.Load(path, opts)
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	t.Cleanup(func() { mc.Close() })
	r := mustResident(t, mc)
	if !r.w16 {
		t.Fatal("the resident of a bf16 load is not W16A32")
	}
	return mc, r
}

// TestQwen35BF16Spec_verifyFoldAndLoop is G1a and G1b on a W16A32 resident: each verified row's argmax equals a prefill's, the
// verify leaves the committed state and a fold leaves a prefill's, and the BlockSpec loop with a scripted drafter emits plain greedy
// decoding's tokens (decode's own head) and ends on its state. P1 and P2 must fail both.
func TestQwen35BF16Spec_verifyFoldAndLoop(t *testing.T) {
	mc, r := loadW16(t, qwen35BF16Fixture(t, 0), false)
	if err := r.PrepareRecurrentSpec(decoder.RecurrentSpecMaxRows); err != nil {
		t.Fatalf("PrepareRecurrentSpec on a W16A32 resident: %v", err)
	}
	gates := []struct {
		name string
		run  func() []string
	}{
		{"G1a", func() []string { return verifyFoldFailures(t, mc, r) }},
		{"G1b", func() []string { return scriptedLoopFailures(t, mc, r, 40) }},
	}
	for _, g := range gates {
		if fails := g.run(); len(fails) > 0 {
			t.Fatalf("%s: %d failures; first: %s", g.name, len(fails), fails[0])
		}
		for _, p := range []struct {
			name  string
			plant int
		}{{"P1-fold-skips-conv", dnSpecPlantFoldSkipsConv}, {"P2-verify-writes-state", dnSpecPlantVerifyWritesState}} {
			var fails []string
			withSpecPlant(r, p.plant, func() { fails = g.run() })
			if len(fails) == 0 {
				t.Errorf("%s: plant %s passed: the gate cannot see it", g.name, p.name)
			} else {
				t.Logf("%s: plant %s caught [expected]: %d failures; first: %s", g.name, p.name, len(fails), fails[0])
			}
		}
	}
}

// TestQwen35BF16MTP_matchesCPU holds the W16A32 head (cudaMTP beside a W16A32 target) to the CPU's (cpuengine.MTPHead). Both
// multiply the file's bf16 weights by f32 activations. eh_proj must agree to qwen35BF16MinCos, and so must every step of a sequence
// whose rows are all one row: its attention reads no score, so it covers the norms, the projection, the block, the head and the
// chaining. Over the target's own greedy sequence the bar is the int8 head's (TestMTPResident_matchesCPU): there the two sides'
// attention scores differ once two or more keys are attended, on every load. It also holds extendRows' batched fill to the steps it
// stands for, bit for bit.
func TestQwen35BF16MTP_matchesCPU(t *testing.T) {
	tgt, r := loadW16(t, qwen35BF16Fixture(t, 1), true)
	head, err := newCUDAMTP(tgt.Weights(), r)
	if err != nil {
		t.Fatalf("the MTP head beside a W16A32 target: %v", err)
	}
	defer head.Close()
	if !head.r.w16 || head.proj.kind != "bf16" || head.r.lmW.kind != "bf16" {
		t.Fatalf("the head's block w16 %v, eh_proj %q, LM head %q: want W16A32 with bf16 weights", head.r.w16, head.proj.kind, head.r.lmW.kind)
	}
	be, err := decoder.NewBackend("cpu")
	if err != nil {
		t.Fatal(err)
	}
	eng := cpuengine.Engine{W: tgt.Weights(), Be: be}
	emb := func(id int) []float32 { return eng.EmbedN([]int{id}) }
	_, _, _, _, _, _, vocab := tgt.Dims()

	prompt := idsFor(24, 3, vocab)
	var gen []int
	ch, g := tgt.Generate(t.Context(), prompt, 40, decoder.SamplingParams{})
	for id := range ch {
		gen = append(gen, id)
	}
	if err := g.Err(); err != nil {
		t.Fatal(err)
	}
	seq := slices.Concat(prompt, gen)
	hs, err := tgt.PromptHiddenAll(t.Context(), seq)
	if err != nil {
		t.Fatal(err)
	}
	n := len(hs[0])

	// eh_proj alone: the device's gemvF over the step's f32 row against the CPU's matvec.
	ref, err := cpuengine.NewMTPHead(&eng, len(seq))
	if err != nil {
		t.Fatal(err)
	}
	for _, id := range []int{seq[1], seq[7]} {
		want := ref.Project(id, hs[0])
		in := make([]float32, 2*n)
		rmsScaledOff(in[:n], emb(id), head.mtp.ENorm, 0, head.eps)
		rmsScaledOff(in[n:], hs[0], head.mtp.HNorm, 0, head.eps)
		got := make([]float32, n)
		hr := head.r
		if err := hr.do(func() error {
			if e := gpu.Upload(head.in, in); e != nil {
				return e
			}
			if e := hr.gemvF(head.proj, head.in, ArgNull(), hr.x, 0); e != nil {
				return e
			}
			if e := hr.stream.Sync(); e != nil {
				return e
			}
			return gpu.Download(hr.x, got)
		}); err != nil {
			t.Fatal(err)
		}
		if c := cosine64(got, want); c < qwen35BF16MinCos {
			t.Errorf("eh_proj of token %d: cosine %.9f to the CPU's (bar %g)", id, c, qwen35BF16MinCos)
		}
	}

	// score runs len(seq)-2 steps on both sides from position 0, the device's K/V where the CPU's cache puts it; same steps every
	// row from seq[1] and hs[0].
	score := func(same bool) (agree, total int, minCos float64) {
		ref, err := cpuengine.NewMTPHead(&eng, len(seq))
		if err != nil {
			t.Fatal(err)
		}
		next, minCos := make([]float32, n), 1.0
		for p := 0; p+2 < len(seq); p++ {
			tok, hid := seq[p+1], hs[p]
			if same {
				tok, hid = seq[1], hs[0]
			}
			cNext, cLogits, err := ref.Step(tok, hid)
			if err != nil {
				t.Fatal(err)
			}
			id, err := head.step(emb(tok), hid, p, next)
			if err != nil {
				t.Fatalf("step at %d: %v", p, err)
			}
			total++
			agree += boolInt(id == argmaxF32(cLogits))
			minCos = min(minCos, cosine64(next, cNext))
		}
		return agree, total, minCos
	}
	agree, total, minCos := score(true)
	t.Logf("one row at every position, %d steps: drafts agree on %d; worst cosine of the chained output %.9f", total, agree, minCos)
	if agree < total || minCos < qwen35BF16MinCos {
		t.Errorf("one row at every position: drafts agree %d/%d, worst cosine %.9f (bar %g)", agree, total, minCos, qwen35BF16MinCos)
	}
	agree, total, minCos = score(false)
	t.Logf("the target's greedy sequence, %d steps: drafts agree on %d; worst cosine of the chained output %.6f", total, agree, minCos)
	if float64(agree) < 0.9*float64(total) || minCos < 0.97 {
		t.Errorf("the target's greedy sequence: drafts agree %d/%d, worst cosine %.6f", agree, total, minCos)
	}

	// extendRows over rows [1, m] against stepKV at each, then the same draft step after: equal bits. m sits between mtpBatchRows
	// and mtpFastFillRows, the exact class a round's verified rows take.
	const m = 20
	embs, hids := make([][]float32, m), make([][]float32, m)
	for i := range m {
		embs[i], hids[i] = emb(seq[i+1]), hs[i]
	}
	draft := func(batched bool) (int, []float32) {
		if batched {
			if err := head.extendRows(embs, hids, 1); err != nil {
				t.Fatalf("extendRows: %v", err)
			}
		} else {
			for i := range m {
				if err := head.stepKV(embs[i], hids[i], 1+i); err != nil {
					t.Fatalf("stepKV at %d: %v", 1+i, err)
				}
			}
		}
		out := make([]float32, n)
		id, err := head.step(emb(seq[m+1]), hs[m], m+1, out)
		if err != nil {
			t.Fatal(err)
		}
		return id, out
	}
	sID, sOut := draft(false)
	bID, bOut := draft(true)
	diff := 0
	for i := range sOut {
		diff += boolInt(math.Float32bits(sOut[i]) != math.Float32bits(bOut[i]))
	}
	if sID != bID || diff != 0 {
		t.Errorf("after a batched fill the draft is %d with %d output floats differing; after steps %d", bID, diff, sID)
	}
}

// TestQwen35BF16MTP_matchesGreedy drafts with the MTP head through the block-drafting loop (decoder.BlockSpec over mtp.Drafter) on
// a W16A32 resident and holds every turn to plain greedy decoding, token for token: short prompts (the head's fill steps), prompts
// past mtpBatchRows (extendRows, the exact class) and one past mtpFastFillRows (the ordinary prompt class). The random head's drafts
// rarely land, so its acceptance guard ends drafting within a turn; the rounds before it are the head's, counted by OnRound.
func TestQwen35BF16MTP_matchesGreedy(t *testing.T) {
	mc, r := loadW16(t, qwen35BF16Fixture(t, 1), true)
	_, _, _, _, _, _, vocab := mc.Dims()
	const depth = 3
	d, err := mtp.NewDrafter(mc.Weights(), depth)
	if err != nil {
		t.Fatal(err)
	}
	bs, err := mc.NewBlockSpec(d, d.Taps())
	if err != nil {
		t.Fatalf("attach the MTP head to a W16A32 resident: %v", err)
	}
	const maxNew = 48
	var rounds, verified, committed int
	onRound := func(width, n int) { rounds, verified, committed = rounds+1, verified+width, committed+n }
	for i, plen := range []int{3, 7, 12, 33, 40, 100} {
		prompt := idsFor(plen, 11+i, vocab)
		want, _ := plainGreedy(t, mc, r, prompt, maxNew)
		got, _, err := bs.Generate(prompt, decoder.BlockSpecOptions{VerifyWidth: depth + 1, MaxTokens: maxNew, OnRound: onRound})
		if err != nil {
			t.Fatalf("prompt %d: speculative: %v", i, err)
		}
		if !slices.Equal(got, want) {
			t.Errorf("prompt %d (%d tokens): MTP output differs from greedy at token %d\n  greedy %v\n  mtp    %v", i, plen, firstDiff(want, got), want, got)
		}
	}
	t.Logf("%d speculative rounds verified %d rows and committed %d (%d drafts accepted)", rounds, verified, committed, committed-rounds)
	if rounds < 6 {
		t.Errorf("%d speculative rounds over 6 turns: the head did not draft", rounds)
	}
}

// TestMTPSplit_verifyMatchesWhole holds a layer split's speculative verify (splitResident.VerifyLastNArgmax: each earlier range's
// verifyResiduals, then the last range's verify and batched head) to the same rounds on the whole model: the prompt's and every
// verified row's argmax equal, each round folding a different count, and after FlushFold the next decode's logits equal bit for bit.
// Both ranges are built on one device, the whole model first and released, so it runs where a second card is not free. A synthetic
// fixture has too few softmax layers for each range to hold one, so it reads GOINFER_MTP_TEST_MODEL (with GOINFER_MTP_TEST_QUANT, e.g.
// bf16 for a W16A32 split).
func TestMTPSplit_verifyMatchesWhole(t *testing.T) {
	path := os.Getenv("GOINFER_MTP_TEST_MODEL")
	if path == "" {
		t.Skip("GOINFER_MTP_TEST_MODEL is not set")
	}
	requireCUDADevice(t)
	quant := os.Getenv("GOINFER_MTP_TEST_QUANT")
	host, err := decoder.Load(path, decoder.Options{Backend: "cpu", Quant: quant, DirectLoad: true})
	if err != nil {
		t.Fatal(err)
	}
	defer host.Close()
	_, _, _, _, _, _, vocab := host.Dims()
	nLayers := host.Config().NumLayers
	const rows = decoder.RecurrentSpecMaxRows
	widths := []int{4, 2, 8, 4, 16, 3}

	type spec interface {
		PrefillLastNArgmax([][]float32, int) ([]int, error)
		VerifyLastNArgmax([][]float32, int) ([]int, error)
		Forward([]float32, int) ([]float32, error)
	}
	type folds interface {
		PrepareRecurrentSpec(int) error
		FoldVerified(int) error
		FlushFold() error
	}
	// run is the prompt, the rounds and the decode after, on r; it returns every argmax in order and the last logits.
	run := func(r spec, f folds) ([]int, []float32) {
		if err := f.PrepareRecurrentSpec(rows); err != nil {
			t.Fatalf("PrepareRecurrentSpec: %v", err)
		}
		ids, err := r.PrefillLastNArgmax(embsOf(host, idsFor(30, 5, vocab)), 0)
		if err != nil {
			t.Fatal(err)
		}
		pos := 30
		for k, w := range widths {
			got, err := r.VerifyLastNArgmax(embsOf(host, idsFor(w, 40+k, vocab)), pos)
			if err != nil {
				t.Fatalf("round %d: verify: %v", k, err)
			}
			ids = append(ids, got...)
			n := 1 + k%w
			if err := f.FoldVerified(n); err != nil {
				t.Fatal(err)
			}
			pos += n
		}
		if err := f.FlushFold(); err != nil {
			t.Fatal(err)
		}
		l, err := r.Forward(host.EmbedResidentForTest(7), pos)
		if err != nil {
			t.Fatal(err)
		}
		return ids, slices.Clone(l)
	}

	var wantIDs []int
	var wantLogits []float32
	func() {
		mc, err := decoder.Load(path, decoder.Options{Backend: "cuda", RequireBackend: true, Quant: quant, DirectLoad: true, ResidentContext: 1024})
		if err != nil {
			t.Fatal(err)
		}
		defer mc.Close()
		whole := mustResident(t, mc)
		wantIDs, wantLogits = run(whole, whole)
	}()

	sr := &splitResident{}
	defer sr.Close()
	half := nLayers / 2
	for _, p := range []layerPart{{lo: 0, hi: half, dev: 0}, {lo: half, hi: nLayers, dev: 0, head: true}} {
		s := &buildState{m: host, part: p}
		r, err := s.build(false, nil)
		_ = s.kq.Close()
		if err != nil {
			t.Fatalf("range %d-%d: %v", p.lo, p.hi-1, err)
		}
		sr.parts = append(sr.parts, r)
	}
	t.Logf("split: layers 0-%d and %d-%d on one device, W16A32 %v", half-1, half, nLayers-1, sr.last().w16)
	gotIDs, gotLogits := run(sr, splitRuntimeSub{s: sr})
	if i := firstDiff(wantIDs, gotIDs); i >= 0 {
		t.Errorf("argmax %d of %d differs: split %v, whole %v", i, len(wantIDs), gotIDs, wantIDs)
	}
	diff := 0
	for i := range wantLogits {
		diff += boolInt(math.Float32bits(wantLogits[i]) != math.Float32bits(gotLogits[i]))
	}
	t.Logf("%d argmaxes compared; the decode after the folded rounds: %d of %d logits differ", len(wantIDs), diff, len(wantLogits))
	if diff != 0 {
		t.Errorf("the decode after the folded rounds: %d of %d logits differ between the split and the whole model", diff, len(wantLogits))
	}
}

// Qwen4-MoE on CUDA against the CPU forward (internal/runtime/qwen4), both tiny fixtures, at int4 (the resident MoE GEMVs take int4
// expert stacks). One token sequence, decoded token by token on both, logits compared at every position. The sequence is long
// enough for the indexer to choose among blocks (past budget/compress_ratio of them), and it carries the end-of-sequence id three
// times, so the n-gram block's history restarts mid-run.
//
// Each fixture runs twice. "dense" sets the indexer budget past the sequence and routes every token to every expert, on both
// sides, so nothing in the forward is a discrete choice: there the bar is the one the DeltaNet families hold
// (TestQwen35ResidentParityCUDA), worst cosine >= 0.95 and drift <= 0.02, and it is what holds the wiring. "as-is" runs the
// fixture's own top-k routing and block selection. The resident's int8 activations move the hidden state by the floor the dense
// run shows, and on these random-weight fixtures that is enough to flip a near-tied expert or indexer block now and then (the CPU's
// own golden test, decoder.TestQwen4MoeMicroGolden, meets indexer ties): a flip dips one or a few positions and the run recovers,
// where a wiring error compounds. So there the bar is the argmax on 85% of positions, cosine >= 0.99 on 85% of them, and the
// last 8 positions at cosine >= 0.99.
//
// Then, in both, the prefill: after Reset, a prompt runs through ForwardNoLogits (the head skipped, as the sequential prefill runs
// it) and decode continues from its end against the CPU's logits at the same positions. And a replay: the first run's opening
// tokens after Reset must reproduce its own logits, which nothing but state left over from the first sequence can break.
func TestQwen4ResidentParityCUDA(t *testing.T) {
	if err := gc.Init(); err != nil {
		t.Skipf("cuInit failed (no driver): %v", err)
	}
	if _, err := gc.GetDevice(0); err != nil {
		t.Skipf("no CUDA device: %v", err)
	}
	for _, fx := range []struct {
		name  string
		eos   int
		micro bool // the micro checkpoint, written in the loader's layout first (qwen4RelayoutMicroCUDA)
	}{{"qwen4-moe-tiny", 2, false}, {"qwen4_moe-tiny", 255, true}} {
		for _, dense := range []bool{true, false} {
			t.Run(fx.name+map[bool]string{true: "/dense", false: "/as-is"}[dense], func(t *testing.T) {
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
				if err == nil && dense {
					err = qwen4DenseConfig(dir, 4096)
				}
				if err != nil {
					t.Fatal(err)
				}
				qwen4ResidentParityCUDA(t, dir, fx.eos, dense)
			})
		}
	}
}

const qwen4ParityTokens = 128

// eos is the fixture's end-of-sequence id (its config's eos_token_id); dense selects the strict bars.
func qwen4ResidentParityCUDA(t *testing.T, ckpt string, eos int, dense bool) {
	mRes, err := decoder.Load(ckpt, decoder.Options{Backend: "cuda", Quant: "int4"})
	if err != nil {
		t.Fatalf("load cuda: %v", err)
	}
	defer mRes.Close()
	rf := mRes.ResidentForwardForTest()
	if rf == nil {
		t.Fatalf("qwen4_moe did not go resident: decode path %q; decline: %s", mRes.DecodePath(), mRes.ResidentDecline())
	}
	t.Logf("resident decode path: %s", mRes.DecodePath())
	mCPU, err := decoder.Load(ckpt, decoder.Options{Backend: "cpu", Quant: "int4"})
	if err != nil {
		t.Fatalf("load cpu: %v", err)
	}
	defer mCPU.Close()
	_, _, _, _, _, _, vocab := mCPU.Dims()
	tok := func(i int) int {
		if i == 40 || i == 77 || i == 78 {
			return eos
		}
		return (i*131 + 7) % vocab
	}

	cache := mCPU.NewCache(qwen4ParityTokens + 1)
	want, got := make([][]float32, qwen4ParityTokens), make([][]float32, qwen4ParityTokens)
	rf.Reset()
	worst, first, agree, close := 1.0, 1.0, 0, 0
	tail := 1.0 // the worst cosine over the last 8 positions
	var firstRun [][]float32
	for i := range qwen4ParityTokens {
		lc, err := mCPU.ForwardForTest(tok(i), cache)
		if err != nil {
			t.Fatalf("cpu forward[%d]: %v", i, err)
		}
		want[i] = slices.Clone(lc)
		lr, err := rf.Forward(mRes.EmbedResidentForTest(tok(i)), i)
		if err != nil {
			t.Fatalf("resident forward[%d]: %v", i, err)
		}
		got[i] = slices.Clone(lr)
		if len(firstRun) < 16 {
			firstRun = append(firstRun, got[i])
		}
		if argmaxF32(lc) == argmaxF32(lr) {
			agree++
		}
		cos, maxAbs := cosF32(lc, lr)
		if i == 0 {
			first = cos
		}
		worst = min(worst, cos)
		if cos >= 0.99 {
			close++
		}
		if i >= qwen4ParityTokens-8 {
			tail = min(tail, cos)
		}
		if i+1 == 1 || i+1 == 16 || i+1 == 64 || i+1 == qwen4ParityTokens || cos < 0.99 {
			t.Logf("  tok %4d: cosine=%.6f maxAbs=%.4g", i+1, cos, maxAbs)
		}
	}
	t.Logf("  decode: worst cosine over %d tokens %.6f (tok1 %.6f, drift %.4f, last 8 %.6f); cosine >= 0.99 on %d; argmax agree %d/%d",
		qwen4ParityTokens, worst, first, first-worst, tail, close, agree, qwen4ParityTokens)
	switch {
	case dense && first-worst > 0.02:
		t.Errorf("cosine drifts over the run: tok1 %.6f, worst %.6f", first, worst)
	case dense && worst < 0.95:
		t.Errorf("worst cosine %.6f < 0.95", worst)
	case !dense && (agree < qwen4ParityTokens*85/100 || close < qwen4ParityTokens*85/100 || tail < 0.99):
		t.Errorf("argmax agrees on %d and cosine >= 0.99 holds on %d of %d positions (want 85%% each), the last 8 at worst %.6f (want 0.99)",
			agree, close, qwen4ParityTokens, tail)
	}

	// Prefill: the prompt's rows through the head-less path, then decode from its end.
	noLogits, ok := rf.(interface {
		ForwardNoLogits(embedding []float32, pos int) error
	})
	if !ok {
		t.Fatalf("the resident has no ForwardNoLogits")
	}
	const prompt = 50
	rf.Reset()
	for i := range prompt {
		if err := noLogits.ForwardNoLogits(mRes.EmbedResidentForTest(tok(i)), i); err != nil {
			t.Fatalf("resident prefill[%d]: %v", i, err)
		}
	}
	worstPrefill, worstSelf := 1.0, 1.0
	for i := prompt; i < prompt+30; i++ {
		lr, err := rf.Forward(mRes.EmbedResidentForTest(tok(i)), i)
		if err != nil {
			t.Fatalf("resident decode after prefill[%d]: %v", i, err)
		}
		cos, _ := cosF32(want[i], lr)
		worstPrefill = min(worstPrefill, cos)
		self, _ := cosF32(got[i], lr)
		worstSelf = min(worstSelf, self)
	}
	t.Logf("  after a %d-token prefill: worst cosine over 30 decoded tokens %.6f against the CPU, %.9f against the decode run",
		prompt, worstPrefill, worstSelf)
	if dense && worstPrefill < 0.95 {
		t.Errorf("decode after the prefill: worst cosine %.6f < 0.95", worstPrefill)
	}
	if worstSelf < 0.9999999 {
		t.Errorf("decode after the prefill differs from decoding the same tokens (worst self-cosine %.9f): the head-less rows left "+
			"different state", worstSelf)
	}

	rf.Reset()
	worstReplay := 1.0
	for i := range len(firstRun) {
		lr, err := rf.Forward(mRes.EmbedResidentForTest(tok(i)), i)
		if err != nil {
			t.Fatalf("resident replay[%d]: %v", i, err)
		}
		cos, _ := cosF32(firstRun[i], lr)
		worstReplay = min(worstReplay, cos)
	}
	t.Logf("  replay after Reset: worst self-cosine %.9f", worstReplay)
	if worstReplay < 0.9999999 {
		t.Errorf("replaying the opening tokens after Reset gives different logits (worst self-cosine %.9f): state carried over", worstReplay)
	}
}

// qwen4DenseConfig rewrites dir's config so nothing in the forward is a discrete choice: the indexer budget past budget positions,
// and every expert routed.
func qwen4DenseConfig(dir string, budget int) error {
	path := filepath.Join(dir, "config.json")
	raw, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	var c map[string]any
	if err := json.Unmarshal(raw, &c); err != nil {
		return err
	}
	tc := c
	if x, ok := c["text_config"].(map[string]any); ok {
		tc = x
	}
	if tc["num_experts"] == nil || tc["indexer_budget"] == nil {
		return fmt.Errorf("%s has no num_experts or indexer_budget", path)
	}
	tc["indexer_budget"], tc["num_experts_per_tok"] = budget, tc["num_experts"]
	if raw, err = json.Marshal(c); err != nil {
		return err
	}
	return os.WriteFile(path, raw, 0o644)
}

// qwen4RelayoutMicroCUDA is testassets.RelayoutQwen4Micro: src's checkpoint written to dst in the layout the qwen4_moe loader reads.
func qwen4RelayoutMicroCUDA(src, dst string) error { return testassets.RelayoutQwen4Micro(src, dst) }

// TestQwen4Prefill_matchesSequential holds the Qwen4-MoE batched prefill (pstepQwen4) to the sequential one on the same resident:
// ForwardNoLogits row by row, then Forward for the prompt's last row. Both tiny fixtures at int4 as configured (indexer budgets of two
// and three blocks of four, so the sparse attention and the block selection run from the twelfth position on), prompts of 5, 40 and
// 150 tokens with the end-of-sequence id inside (the n-gram history restarts), passes of at most 64 rows (the 150-token prompt crosses
// three, so the indexer tail and keys, the n-gram ring, the DeltaNet state and the token history carry between passes), then 24
// greedy tokens decoded after it.
//
//   - exact (GOINFER_CUDA_FAST_PREFILL=0), and exact with passes of 12 rows (the routed experts on gemv_w4a8_moe_pairs, goinfer #156;
//     a pass under 16 rows runs the exact class in every arm, so the 5-row prompt takes them in the fast and mma arms too):
//     every row's block selection and routed experts in every layer equal the sequential path's,
//     and the prompt's last logits, the decoded tokens' logits and the state the prefill leaves (each DeltaNet window and state, KV
//     rows, indexer keys and tail, n-gram ring) are its bits.
//   - fast (GOINFER_CUDA_FAST_PREFILL_FLOOR=0: the tensor-core GEMMs, q4_sgemm_f32, the tensor-core experts and the f32 tiled
//     attention at every length): the selections, the greedy tokens and the argmax of the prompt's last logits equal the sequential
//     path's, and every logit row compared holds cosine >= qwen4FastMinCos.
//   - mma (fast with SetQwen4AttnMMAForTest, attn_qsa_rows_mma's f16 operands): the prompt's last argmax equal, its logits at
//     cosine >= qwen4MMAMinCos, and at least qwen4MMAMinSel of the selections equal; a flipped near-tie can move the greedy tokens
//     after it on a random-weight fixture, so they are reported, not held.
func TestQwen4Prefill_matchesSequential(t *testing.T) {
	requireCUDADevice(t)
	for _, fx := range []struct {
		name  string
		eos   int
		micro bool
	}{{"qwen4-moe-tiny", 2, false}, {"qwen4_moe-tiny", 255, true}} {
		for _, arm := range []struct {
			name  string
			knobs decoder.Knobs
		}{
			{"exact", decoder.Knobs{"GOINFER_CUDA_FAST_PREFILL": "0", "GOINFER_PREFILL_CHUNK": "64"}},
			// Passes of 12 rows: every pass is short (qwen4PairsFor), so the routed experts run on gemv_w4a8_moe_pairs with the routing
			// on the device, from position 0 and continuing from earlier passes (goinfer #156).
			{"exact short passes", decoder.Knobs{"GOINFER_CUDA_FAST_PREFILL": "0", "GOINFER_PREFILL_CHUNK": "12"}},
			{"fast", decoder.Knobs{"GOINFER_CUDA_FAST_PREFILL_FLOOR": "0", "GOINFER_PREFILL_CHUNK": "64"}},
			{"mma", decoder.Knobs{"GOINFER_CUDA_FAST_PREFILL_FLOOR": "0", "GOINFER_PREFILL_CHUNK": "64"}},
		} {
			t.Run(fx.name+"/"+arm.name, func(t *testing.T) {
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
				m, err := decoder.Load(dir, decoder.Options{Backend: "cuda", Quant: "int4", ResidentContext: 512, Knobs: &arm.knobs})
				if err != nil {
					t.Fatal(err)
				}
				defer m.Close()
				r := mustResident(t, m)
				r.SetQwen4AttnMMAForTest(arm.name == "mma")
				if batched, why := r.PrefillPath(); !batched {
					t.Fatalf("PrefillPath = sequential: %s", why)
				}
				name := arm.name
				if name == "exact short passes" {
					name = "exact" // held to the sequential path's bits
				}
				for _, n := range []int{5, 40, 150} {
					qwen4PrefillAgainstSequential(t, m, r, fx.eos, n, name)
				}
				// Every arm prefills a 5-row prompt: a pass under gemmMMAMinRows rows runs the exact class whatever the arm
				// (choosePassKernels), so its experts take gemv_w4a8_moe_pairs in the fast and mma arms too.
				pairLayers := r.q4.pairsLayers
				if pairLayers == 0 {
					t.Fatal("VOID: no pass ran its routed experts on gemv_w4a8_moe_pairs")
				}
				t.Logf("%d layers ran their routed experts on gemv_w4a8_moe_pairs", pairLayers)
			})
		}
	}
}

const (
	qwen4FastMinCos = 0.9999
	qwen4MMAMinCos  = 0.999
	qwen4MMAMinSel  = 0.99
)

// qwen4Run is one prompt's prefill and greedy continuation: the selections every row made, the prompt's last logits, the state the
// prefill left, and the decoded tokens with their logits.
type qwen4Run struct {
	sel    map[[3]int][]uint32 // (layer, position, 1 for blocks or 0 for experts) -> ids
	last   []float32
	state  [][]float32
	ids    []int
	logits [][]float32
}

func qwen4PrefillAgainstSequential(t *testing.T, m *decoder.Model, r *cudaResident, eos, n int, arm string) {
	t.Helper()
	_, _, _, _, _, _, vocab := m.Dims()
	embs := make([][]float32, n)
	for i := range embs {
		id := (i*131 + 7) % vocab
		if i%37 == 20 {
			id = eos
		}
		embs[i] = m.EmbedResidentForTest(id)
	}
	const decode = 24
	var passBytes, passMost int64 // the scratch the batched pass so far allocated, and the most one pass did
	testgate.SetForTest(t, &prefillScratchSeenForTest, func(b int64) { passBytes += b + allocRoundSlack(b) })
	testgate.SetForTest(t, &prefillPassDoneForTest, func() { passMost, passBytes = max(passMost, passBytes), 0 })
	run := func(batched bool) qwen4Run {
		out := qwen4Run{sel: map[[3]int][]uint32{}}
		r.q4.selTap = func(l, pos int, blocks bool, ids []uint32) {
			if pos < n {
				out.sel[[3]int{l, pos, boolInt(blocks)}] = slices.Clone(ids)
			}
		}
		defer func() { r.q4.selTap = nil }()
		r.Reset()
		if batched {
			// Every pass's scratch is within what PrefillScratchBytes prices a pass of its width at, which sets the pass width.
			passBytes, passMost = 0, 0
			defer func() {
				passMost = max(passMost, passBytes)
				w := min(n, r.prefillPassRows())
				if price := r.PrefillScratchBytes(w) + r.PrefillSpanScratchBytes(w, n); passMost > price {
					t.Errorf("n=%d: a pass allocated %d B of scratch, PrefillScratchBytes prices %d B", n, passMost, price)
				}
			}()
			l, err := r.PrefillLast(context.Background(), embs, 0)
			if err != nil {
				t.Fatalf("n=%d: batched prefill: %v", n, err)
			}
			out.last = slices.Clone(l)
		} else {
			for i := range n - 1 {
				if err := r.ForwardNoLogits(embs[i], i); err != nil {
					t.Fatalf("n=%d: sequential prefill[%d]: %v", n, i, err)
				}
			}
			l, err := r.Forward(embs[n-1], n-1)
			if err != nil {
				t.Fatalf("n=%d: sequential prefill[%d]: %v", n, n-1, err)
			}
			out.last = slices.Clone(l)
		}
		out.state = qwen4StateForTest(t, r, n)
		cur := out.last
		for j := range decode {
			id := argmaxF32(cur)
			out.ids = append(out.ids, id)
			l, err := r.Forward(m.EmbedResidentForTest(id), n+j)
			if err != nil {
				t.Fatalf("n=%d: decode[%d]: %v", n, j, err)
			}
			cur = slices.Clone(l)
			out.logits = append(out.logits, cur)
		}
		return out
	}
	ref, got := run(false), run(true)
	selDiff := 0
	for k, v := range ref.sel {
		if !slices.Equal(v, got.sel[k]) {
			if selDiff == 0 {
				t.Logf("n=%d: first selection that differs: layer %d position %d blocks %v: sequential %v, batched %v", n, k[0], k[1], k[2] == 1, v, got.sel[k])
			}
			selDiff++
		}
	}
	if len(got.sel) != len(ref.sel) {
		t.Errorf("n=%d: the batched prefill reported %d selections, the sequential one %d", n, len(got.sel), len(ref.sel))
	}
	worst, bits := 1.0, 0
	for i, pair := range append([][2][]float32{{ref.last, got.last}}, func() (ps [][2][]float32) {
		for j := range ref.logits {
			ps = append(ps, [2][]float32{ref.logits[j], got.logits[j]})
		}
		return ps
	}()...) {
		cos, _ := cosF32(pair[0], pair[1])
		worst = min(worst, cos)
		for k := range pair[0] {
			bits += boolInt(math.Float32bits(pair[0][k]) != math.Float32bits(pair[1][k]))
		}
		if i == 0 && argmaxF32(pair[0]) != argmaxF32(pair[1]) {
			t.Errorf("n=%d: the prompt's last argmax: sequential %d, batched %d", n, argmaxF32(pair[0]), argmaxF32(pair[1]))
		}
	}
	stateBits, stateCos := 0, 1.0
	for i := range ref.state {
		c, _ := cosF32(ref.state[i], got.state[i])
		if !math.IsNaN(c) {
			stateCos = min(stateCos, c)
		}
		for k := range ref.state[i] {
			stateBits += boolInt(math.Float32bits(ref.state[i][k]) != math.Float32bits(got.state[i][k]))
		}
	}
	lastCos, _ := cosF32(ref.last, got.last)
	t.Logf("n=%d: %d selections, %d differ; the prompt's last logits cosine %.9f; logits worst cosine %.9f, %d not bit-equal; state %d values not bit-equal (worst cosine %.9f); greedy equal %v (first differs at %d)",
		n, len(ref.sel), selDiff, lastCos, worst, bits, stateBits, stateCos, slices.Equal(ref.ids, got.ids), firstDiff(ref.ids, got.ids))
	if arm == "mma" {
		if agree := 1 - float64(selDiff)/float64(len(ref.sel)); agree < qwen4MMAMinSel {
			t.Errorf("n=%d: mma: %.4f of the selections agree, want >= %g", n, agree, qwen4MMAMinSel)
		}
		if lastCos < qwen4MMAMinCos {
			t.Errorf("n=%d: mma: the prompt's last logits at cosine %.9f < %g", n, lastCos, qwen4MMAMinCos)
		}
		return
	}
	if selDiff > 0 {
		t.Errorf("n=%d: %d block selections or routings differ from the sequential path's", n, selDiff)
	}
	if !slices.Equal(ref.ids, got.ids) {
		t.Errorf("n=%d: greedy tokens after the batched prefill %v, after the sequential one %v", n, got.ids, ref.ids)
	}
	if arm == "exact" && (bits > 0 || stateBits > 0) {
		t.Errorf("n=%d: exact: %d logits and %d state values differ from the sequential path's bits", n, bits, stateBits)
	}
	if arm == "fast" && worst < qwen4FastMinCos {
		t.Errorf("n=%d: fast: worst logit cosine %.9f < %g", n, worst, qwen4FastMinCos)
	}
}

// qwen4StateForTest reads what a prefill of n rows leaves for decode: each DeltaNet layer's window and state, each QSA layer's KV rows,
// complete indexer keys and tail, and each n-gram block's ring.
func qwen4StateForTest(t *testing.T, r *cudaResident, n int) [][]float32 {
	t.Helper()
	var out [][]float32
	err := r.do(func() error {
		if e := r.stream.Sync(); e != nil {
			return e
		}
		dl := func(b gpu.Buffer, words int) error {
			v := make([]float32, words)
			if e := gpu.Download(b.At(0), v); e != nil {
				return e
			}
			out = append(out, v)
			return nil
		}
		for l := range r.layers {
			Ly := &r.layers[l]
			ql := Ly.q4
			var e error
			switch {
			case ql.linear:
				if e = dl(Ly.dnWin, Ly.dnWin.Len()); e == nil {
					e = dl(Ly.dnState, Ly.dnState.Len())
				}
			default:
				// The tail's live slots only: a pass writes the unfinished block's positions, and a block it completes goes to keys.
				if e = dl(ql.keys, n/ql.cr*ql.idxHD); e == nil {
					if e = dl(ql.tail, ql.tailFloats); e == nil {
						tail := out[len(out)-1]
						live := make([]float32, 0, ql.tailFloats)
						for pos := n / ql.cr * ql.cr; pos < n; pos++ {
							live = append(live, tail[pos%ql.cr*ql.idxHD:(pos%ql.cr+1)*ql.idxHD]...)
						}
						out[len(out)-1] = live
					}
				}
			}
			if e == nil && ql.ple != nil {
				e = dl(ql.ple.ring, ql.ple.ringFloats)
			}
			if e != nil {
				return e
			}
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	for l := range r.layers {
		if !r.layers[l].q4.linear {
			k, v := r.readKVForTest(l, n)
			out = append(out, k, v)
		}
	}
	return out
}

// TestQwen4Prefill_speed times the Qwen4-MoE prefill of GOINFER_QWEN4_SPEED_MODEL, a checkpoint at int4: for each prompt length
// in GOINFER_QWEN4_SPEED_LENS (default 2048,10240,40960), the sequential prefill (ForwardNoLogits row by row, up to
// GOINFER_QWEN4_SPEED_SEQ_MAX rows, default 2048, timed on that prefix) and the batched prefill in three arms: exact (decode's
// kernels), the fast GEMMs with the exact attention, and fast (the GEMMs and the f32 tiled attention). It reports tokens per
// second; it asserts only that each arm ran batched. A fourth arm is fast with attn_qsa_rows_mma (SetQwen4AttnMMAForTest).
func TestQwen4Prefill_speed(t *testing.T) {
	path := os.Getenv("GOINFER_QWEN4_SPEED_MODEL")
	if path == "" {
		t.Skip("GOINFER_QWEN4_SPEED_MODEL is not set")
	}
	requireCUDADevice(t)
	lens := []int{2048, 10240, 40960}
	if s := os.Getenv("GOINFER_QWEN4_SPEED_LENS"); s != "" {
		lens = nil
		for _, f := range strings.Split(s, ",") {
			n, err := strconv.Atoi(f)
			if err != nil {
				t.Fatal(err)
			}
			lens = append(lens, n)
		}
	}
	seqMax := 2048
	if s := os.Getenv("GOINFER_QWEN4_SPEED_SEQ_MAX"); s != "" {
		seqMax, _ = strconv.Atoi(s)
	}
	m, err := decoder.Load(path, decoder.Options{Backend: "cuda", Quant: "int4", ResidentContext: slices.Max(lens) + 64})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	r := mustResident(t, m)
	if batched, why := r.PrefillPath(); !batched {
		t.Fatalf("PrefillPath = sequential: %s", why)
	}
	_, _, _, _, _, _, vocab := m.Dims()
	embs := make([][]float32, slices.Max(lens))
	for i := range embs {
		embs[i] = m.EmbedResidentForTest((i*7919 + 13) % vocab)
	}
	ctx := context.Background()
	for _, n := range lens {
		r.Reset()
		ns := min(n, seqMax)
		t0 := time.Now()
		for i := range ns {
			if err := r.ForwardNoLogits(embs[i], i); err != nil {
				t.Fatalf("sequential row %d: %v", i, err)
			}
		}
		if _, err := r.Forward(embs[ns-1], ns-1); err != nil {
			t.Fatal(err)
		}
		seq := float64(ns) / time.Since(t0).Seconds()
		line := fmt.Sprintf("n=%d: sequential %.0f tok/s (first %d rows)", n, seq, ns)
		for _, arm := range []struct {
			name       string
			attn, gemm bool
			mma        bool
		}{{"exact", false, false, false}, {"gemm", false, true, false}, {"fast", true, true, false}, {"fast+mma", true, true, true}} {
			if err := r.SetFastPrefillForTest(arm.attn, arm.gemm); err != nil {
				t.Fatal(err)
			}
			r.SetQwen4AttnMMAForTest(arm.mma)
			r.Reset()
			t0 := time.Now()
			if _, err := r.PrefillLast(ctx, embs[:n], 0); err != nil {
				t.Fatalf("n=%d %s: batched prefill: %v", n, arm.name, err)
			}
			line += fmt.Sprintf("; %s %.0f tok/s", arm.name, float64(n)/time.Since(t0).Seconds())
			if os.Getenv("GOINFER_QWEN4_SPEED_PROF") != "" {
				r.Reset()
				r.prof = &prefillProf{}
				t0 := time.Now()
				_, err := r.PrefillLast(ctx, embs[:n], 0)
				pf := r.prof
				r.prof = nil
				if err != nil {
					t.Fatal(err)
				}
				t.Logf("n=%d %s profiled (stream syncs between parts): %v in all; projections %v, recurrence %v, indexer and attention %v, mixers, injects and n-gram %v, experts %v",
					n, arm.name, time.Since(t0).Round(time.Millisecond), pf.gemv.Round(time.Millisecond), pf.rec.Round(time.Millisecond),
					pf.attn.Round(time.Millisecond), pf.glue.Round(time.Millisecond), pf.moe.Round(time.Millisecond))
			}
		}
		t.Log(line)
	}
}

// qwen4MappedTable writes an n-gram table of rows x cols BF16 values (row r holds r/16 and r%16 in its first two columns, then c/64
// in column c) as shards row blocks to a safetensors file and returns it mapped from the file, as the load holds a released
// checkpoint's table.
func qwen4MappedTable(t *testing.T, shards []int, cols int) *archparts.Qwen4PLEWeights {
	t.Helper()
	hdr := map[string]any{}
	var payload []byte
	row := 0
	for k, n := range shards {
		lo := len(payload)
		for r := row; r < row+n; r++ {
			for c := range cols {
				v := float32(c) / 64
				switch c {
				case 0:
					v = float32(r / 16)
				case 1:
					v = float32(r % 16)
				}
				b := math.Float32bits(v)
				payload = binary.LittleEndian.AppendUint16(payload, uint16(b>>16))
			}
		}
		hdr[qwen4ShardName(k)] = map[string]any{"dtype": "BF16", "shape": []int{n, cols}, "data_offsets": []int{lo, len(payload)}}
		row += n
	}
	hb, err := json.Marshal(hdr)
	if err != nil {
		t.Fatal(err)
	}
	for len(hb)%8 != 0 {
		hb = append(hb, ' ')
	}
	path := filepath.Join(t.TempDir(), "model.safetensors")
	out := binary.LittleEndian.AppendUint64(nil, uint64(len(hb)))
	if err := os.WriteFile(path, slices.Concat(out, hb, payload), 0o644); err != nil {
		t.Fatal(err)
	}
	st, err := safetensors.OpenSafetensorsMmap(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = st.Close() })
	w := &archparts.Qwen4PLEWeights{HeadDim: cols, LayerMultipliers: []int64{1000003, 999983, 998027},
		HeadVocabSizes: []int64{97, 89, 83, 79}, HeadOffsets: []int64{0, 97, 186, 269}}
	var start int64
	for k, n := range shards {
		tn, err := st.Tensor(qwen4ShardName(k))
		if err != nil {
			t.Fatal(err)
		}
		w.DiskShards = append(w.DiskShards, archparts.Qwen4NgramShard{Tensor: tn, RowStart: start, Rows: int64(n), Cols: cols})
		start += int64(n)
	}
	return w
}

func qwen4ShardName(k int) string {
	return "ple_embedding.ngram_embedding.shard_" + string(rune('0'+k)) + ".weight"
}

// TestQwen4GatherRows_parallelIsSerial holds the pass's gather of mapped n-gram rows on its workers to the serial gather, value for
// value, over a prompt with end-of-sequence cuts that continues a history, and holds the read-ahead to the rows the gather reads: every
// one of them lies in a shard view qwen4WillNeed can advise.
func TestQwen4GatherRows_parallelIsSerial(t *testing.T) {
	const cols, eos = 64, 2
	w := qwen4MappedTable(t, []int{120, 120, 112}, cols)
	p := &qwen4Params{ngram: 3, perNgram: 2, pleEmbed: 4 * cols, eos: eos}
	ids := make([]int, 300)
	for i := range ids {
		ids[i] = (i*131 + 7) % 50
		if i%37 == 5 {
			ids[i] = eos
		}
	}
	const start, M = 40, 260
	serial := make([]float32, M*p.pleEmbed)
	par := make([]float32, M*p.pleEmbed)
	if err := qwen4GatherRows(serial, ids, start, M, p, w, true); err != nil {
		t.Fatal(err)
	}
	if err := qwen4GatherRows(par, ids, start, M, p, w, false); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(serial, par) {
		t.Fatal("the parallel gather's rows differ from the serial gather's")
	}
	spans := qwen4ShardBytes(w)
	if len(spans) != len(w.DiskShards) {
		t.Fatalf("%d shard views for %d shards", len(spans), len(w.DiskShards))
	}
	for i, sh := range w.DiskShards {
		if len(spans[i]) != int(sh.Rows)*cols*2 {
			t.Errorf("shard %d's view is %d bytes, want %d", i, len(spans[i]), int(sh.Rows)*cols*2)
		}
	}
	var buf [64]int64
	one := make([]float32, p.pleEmbed)
	for pos := start; pos < start+M; pos++ {
		if err := qwen4NgramRows(one, ids, pos, p, w, spans); err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(one, serial[(pos-start)*p.pleEmbed:(pos-start+1)*p.pleEmbed]) {
			t.Fatalf("position %d: a decode step's rows, asked for ahead, differ from the serial gather's", pos)
		}
		rows, err := qwen4NgramRowIDs(buf[:0], ids, pos, p, w)
		if err != nil {
			t.Fatal(err)
		}
		for hi, row := range rows {
			got := serial[(pos-start)*p.pleEmbed+hi*cols:]
			if int64(got[0])*16+int64(got[1]) != row {
				t.Fatalf("position %d head %d: the gather read row %v, the read-ahead's row is %d", pos, hi, int64(got[0])*16+int64(got[1]), row)
			}
			qwen4WillNeed(spans, w, row, os.Getpagesize())
		}
	}
}

// TestQwen4PrefillProfile times a Qwen4-MoE model's batched prefill the way serve runs it: the whole model on one device, or the
// layer split GOINFER_CUDA_SPLIT asks for, its ranges pipelined. Each length runs in each arm three times: cold (the n-gram table's
// pages dropped from the page cache first), warm (the same prompt again) and profiled (each range's parts, with a stream sync
// between parts). It prints one line a cell and, with GOINFER_QWEN4_PROFILE_OUT, writes them as JSON lines.
//
//   - GOINFER_QWEN4_PROFILE_MODEL: the checkpoint (required; the test skips without it).
//   - GOINFER_QWEN4_PROFILE_LENS: prompt lengths, default 2048,10240,30720.
//   - GOINFER_QWEN4_PROFILE_ARMS: arms, default "before,after": before gathers the n-gram rows serially with no read-ahead and
//     pipelines a split at the per-pass cost a dense model has; after is the build's own. A suffix @W runs the arm's passes at W
//     rows (the pass-cost fit on one device).
//   - GOINFER_QWEN4_PROFILE_TEXT: a text file whose tokens (the checkpoint's tokenizer) make the prompt, repeated as needed;
//     without it the ids are a fixed pseudo-random walk over the vocabulary.
//   - GOINFER_QWEN4_PROFILE_CTX: the resident context, default the longest length plus 64.
//   - GOINFER_QWEN4_PROFILE_DEADLINE: a Unix time after which no further cell starts.
func TestQwen4PrefillProfile(t *testing.T) {
	path := os.Getenv("GOINFER_QWEN4_PROFILE_MODEL")
	if path == "" {
		t.Skip("GOINFER_QWEN4_PROFILE_MODEL is not set")
	}
	requireCUDADevice(t)
	lens := q4ProfileInts(t, "GOINFER_QWEN4_PROFILE_LENS", []int{2048, 10240, 30720})
	arms := strings.Split(cmpOr(os.Getenv("GOINFER_QWEN4_PROFILE_ARMS"), "before,after"), ",")
	deadline := time.Time{}
	if s := os.Getenv("GOINFER_QWEN4_PROFILE_DEADLINE"); s != "" {
		u, err := strconv.ParseInt(s, 10, 64)
		if err != nil {
			t.Fatal(err)
		}
		deadline = time.Unix(u, 0)
	}
	var out *os.File
	if p := os.Getenv("GOINFER_QWEN4_PROFILE_OUT"); p != "" {
		f, err := os.Create(p)
		if err != nil {
			t.Fatal(err)
		}
		defer f.Close()
		out = f
	}

	t0 := time.Now()
	ctxN := q4ProfileInts(t, "GOINFER_QWEN4_PROFILE_CTX", []int{slices.Max(lens) + 64})[0]
	m, err := decoder.Load(path, decoder.Options{Backend: "cuda", Quant: "int4", ResidentContext: ctxN})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	t.Logf("loaded in %v", time.Since(t0).Round(time.Second))
	var parts []*cudaResident
	var split *splitResident
	switch r := m.ResidentForwardForTest().(type) {
	case *cudaResident:
		parts = []*cudaResident{r}
	case *splitResident:
		split, parts = r, r.parts
	default:
		t.Fatalf("the model did not build a CUDA resident (got %T)", r)
	}
	for i, p := range parts {
		if p.q4 == nil {
			t.Fatalf("range %d is not a Qwen4-MoE resident", i)
		}
		t.Logf("range %d: layers %d-%d, pass width %d rows", i, p.part.lo, max(p.part.hi, len(p.layers))-1, p.prefillPassRows())
	}
	prefill := func(embs [][]float32) error {
		var err error
		if split != nil {
			_, err = split.PrefillLast(context.Background(), embs, 0)
		} else {
			_, err = parts[0].PrefillLast(context.Background(), embs, 0)
		}
		return err
	}
	reset := func() {
		if split != nil {
			split.Reset()
		} else {
			parts[0].Reset()
		}
	}

	_, _, _, _, _, _, vocab := m.Dims()
	ids := q4ProfileIDs(t, path, vocab, slices.Max(lens))
	t1 := time.Now()
	embs := make([][]float32, len(ids))
	for i, id := range ids {
		embs[i] = m.EmbedResidentForTest(id)
	}
	t.Logf("%d prompt rows embedded on the host in %v", len(ids), time.Since(t1).Round(time.Millisecond))

	widths := make([]int, len(parts))
	for i, p := range parts {
		widths[i] = p.prefillWidth
	}
	for _, n := range lens {
		for _, arm := range arms {
			name, w, _ := strings.Cut(arm, "@")
			for i, p := range parts {
				p.q4.ngram.serial = name == "before"
				p.prefillWidth = widths[i]
				if w != "" {
					if p.prefillWidth, err = strconv.Atoi(w); err != nil {
						t.Fatal(err)
					}
				}
			}
			if split != nil {
				split.passRowsDense = name == "before"
			}
			for _, phase := range []string{"cold", "warm", "profiled"} {
				if !deadline.IsZero() && time.Now().After(deadline) {
					t.Logf("n=%d %s %s: skipped, past the deadline", n, arm, phase)
					continue
				}
				if phase == "cold" {
					q4ProfileEvict(t, path, parts)
				}
				reset()
				fast0 := make([]int, len(parts))
				for i, p := range parts {
					fast0[i] = p.fastGemmLaunches
					if phase == "profiled" {
						p.prof = &prefillProf{}
					}
				}
				var piped0 int64
				if split != nil {
					piped0 = split.pipelinedPrefills.Load()
				}
				ts := time.Now()
				err := prefill(embs[:n])
				d := time.Since(ts)
				if err != nil {
					t.Fatalf("n=%d %s %s: %v", n, arm, phase, err)
				}
				cell := q4ProfileCell{N: n, Arm: arm, Phase: phase, Seconds: d.Seconds(), TokS: float64(n) / d.Seconds()}
				if split != nil {
					cell.Pipelined = split.pipelinedPrefills.Load() > piped0
				}
				line := fmt.Sprintf("n=%d %-12s %-8s %8.0f tok/s (%.2f s)", n, arm, phase, cell.TokS, d.Seconds())
				for i, p := range parts {
					rp := q4ProfileRange{FastGemmLaunches: p.fastGemmLaunches - fast0[i]}
					if pf := p.prof; pf != nil {
						ms := func(d time.Duration) float64 { return float64(d.Microseconds()) / 1e3 }
						rp.ProjMS, rp.RecMS, rp.AttnMS, rp.GlueMS, rp.NgramMS, rp.ExpertsMS =
							ms(pf.gemv), ms(pf.rec), ms(pf.attn), ms(pf.glue), ms(pf.ngram), ms(pf.moe)
						line += fmt.Sprintf("\n    range %d: projections %.0f ms, recurrence %.0f, indexer+attention %.0f, glue %.0f (n-gram gather %.0f), experts %.0f",
							i, rp.ProjMS, rp.RecMS, rp.AttnMS, rp.GlueMS, rp.NgramMS, rp.ExpertsMS)
						p.prof = nil
					}
					cell.Ranges = append(cell.Ranges, rp)
				}
				t.Log(line)
				if out != nil {
					b, _ := json.Marshal(cell)
					fmt.Fprintf(out, "%s\n", b)
				}
			}
		}
	}
	for i, p := range parts {
		p.q4.ngram.serial, p.prefillWidth = false, widths[i]
	}
	if split != nil {
		split.passRowsDense = false
	}
}

// q4ProfileCell is one timed prefill of TestQwen4PrefillProfile.
type q4ProfileCell struct {
	N         int              `json:"n"`
	Arm       string           `json:"arm"`
	Phase     string           `json:"phase"`
	Seconds   float64          `json:"seconds"`
	TokS      float64          `json:"tok_s"`
	Pipelined bool             `json:"pipelined"`
	Ranges    []q4ProfileRange `json:"ranges"`
}

// q4ProfileRange is one range's share of a cell: the fast GEMM launches it made (0 on an exact-class prefill) and, profiled, its parts.
type q4ProfileRange struct {
	FastGemmLaunches int     `json:"fast_gemm_launches"`
	ProjMS           float64 `json:"proj_ms,omitempty"`
	RecMS            float64 `json:"rec_ms,omitempty"`
	AttnMS           float64 `json:"attn_ms,omitempty"`
	GlueMS           float64 `json:"glue_ms,omitempty"`
	NgramMS          float64 `json:"ngram_ms,omitempty"`
	ExpertsMS        float64 `json:"experts_ms,omitempty"`
}

func cmpOr(a, b string) string {
	if a != "" {
		return a
	}
	return b
}

func q4ProfileInts(t *testing.T, name string, def []int) []int {
	s := os.Getenv(name)
	if s == "" {
		return def
	}
	var out []int
	for f := range strings.SplitSeq(s, ",") {
		n, err := strconv.Atoi(strings.TrimSpace(f))
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		out = append(out, n)
	}
	return out
}

// q4ProfileIDs is the profile's prompt: n ids of GOINFER_QWEN4_PROFILE_TEXT tokenized (repeated to length, each id below vocab),
// or a pseudo-random walk over the vocabulary.
func q4ProfileIDs(t *testing.T, path string, vocab, n int) []int {
	ids := make([]int, 0, n)
	if f := os.Getenv("GOINFER_QWEN4_PROFILE_TEXT"); f != "" {
		text, err := os.ReadFile(f)
		if err != nil {
			t.Fatal(err)
		}
		tok, err := tokenizer.Load(path)
		if err != nil {
			t.Fatal(err)
		}
		enc, err := tok.Encode(string(text), false)
		if err != nil || len(enc) == 0 {
			t.Fatalf("tokenizing %s: %v (%d ids)", f, err, len(enc))
		}
		for len(ids) < n {
			for _, id := range enc[:min(len(enc), n-len(ids))] {
				ids = append(ids, id%vocab)
			}
		}
		return ids
	}
	for i := range n {
		ids = append(ids, (i*7919+13)%vocab)
	}
	return ids
}

// q4ProfileEvict drops the n-gram tables' pages from this process's mappings and from the page cache, so the next prefill reads its
// rows from the disk as a cold server does.
func q4ProfileEvict(t *testing.T, path string, parts []*cudaResident) {
	for _, p := range parts {
		for l := range p.layers {
			ql := p.layers[l].q4
			if ql == nil || ql.ple == nil {
				continue
			}
			for _, b := range qwen4ShardBytes(ql.ple.w) {
				if e := mmap.Advise(mmap.PageAlignedInterior(b), false); e != nil {
					t.Logf("evict: madvise: %v", e)
				}
			}
		}
	}
	files, _ := filepath.Glob(filepath.Join(path, "*.safetensors"))
	for _, name := range files {
		f, err := os.Open(name)
		if err != nil {
			t.Fatal(err)
		}
		var hl uint64
		if err := binary.Read(f, binary.LittleEndian, &hl); err != nil || hl > 1<<28 {
			f.Close()
			continue
		}
		hdr := make([]byte, hl)
		if _, err := f.ReadAt(hdr, 8); err != nil {
			f.Close()
			continue
		}
		var h map[string]json.RawMessage
		_ = json.Unmarshal(hdr, &h)
		for k, v := range h {
			if !strings.Contains(k, "ngram_embedding") {
				continue
			}
			var e struct {
				Offsets [2]int64 `json:"data_offsets"`
			}
			if json.Unmarshal(v, &e) == nil && e.Offsets[1] > e.Offsets[0] {
				_ = mmap.DropFileCache(f, 8+int64(hl)+e.Offsets[0], e.Offsets[1]-e.Offsets[0])
			}
		}
		f.Close()
	}
}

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

// TestQwen4ExpertSlots_matchLoop decodes one token sequence twice on each Qwen4-MoE fixture, the routed experts in one launch a stage
// (qwen4ExpertSlots) and then one slot at a time (qwen4ExpertLoop, the path before goinfer #136), and requires every logit of every
// position to be the same bits: the batched path is the loop's arithmetic in fewer launches.
func TestQwen4ExpertSlots_matchLoop(t *testing.T) {
	if err := gc.Init(); err != nil {
		t.Skipf("cuInit failed (no driver): %v", err)
	}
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
			m, err := decoder.Load(dir, decoder.Options{Backend: "cuda", Quant: "int4"})
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			r, ok := m.ResidentForwardForTest().(*cudaResident)
			if !ok || r.q4 == nil {
				t.Fatalf("the fixture did not go resident as Qwen4-MoE: %s", m.ResidentDecline())
			}
			if !r.qwen4ExpertsBatched() {
				t.Fatalf("the fixture's experts (top-%d, inter %d) do not take the batched path", r.topK, r.moeInter)
			}
			_, _, _, _, _, _, vocab := m.Dims()
			run := func() [][]float32 {
				r.Reset()
				var out [][]float32
				for i := range 64 {
					lg, err := r.Forward(m.EmbedResidentForTest((i*131+7)%vocab), i)
					if err != nil {
						t.Fatalf("forward[%d]: %v", i, err)
					}
					out = append(out, slices.Clone(lg))
				}
				return out
			}
			batched := run()
			r.q4.expertLoop = true
			loop := run()
			r.q4.expertLoop = false
			for i := range batched {
				for j := range batched[i] {
					if math.Float32bits(batched[i][j]) != math.Float32bits(loop[i][j]) {
						t.Fatalf("position %d logit %d: batched %v, loop %v", i, j, batched[i][j], loop[i][j])
					}
				}
			}
			t.Logf("top-%d, inter %d: %d positions, every logit bit-equal", r.topK, r.moeInter, len(batched))
		})
	}
}

// TestQwen4IdxScoresRow_matchesTiles scores one decoded row's blocks with qsa_idx_scores_row and with qsa_idx_scores' tiles, at block
// counts inside one CTA, at its edge and past it, and requires every score to be the same bits (goinfer #138).
func TestQwen4IdxScoresRow_matchesTiles(t *testing.T) {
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
	if r.q4.pIdxScoresRow == (Pipeline{}) {
		t.Fatal("qsa_idx_scores_row did not load")
	}
	rng := rand.New(rand.NewPCG(138, 1))
	// The fixture's indexer, and the 35B's (4 heads of 128).
	for _, g := range []struct{ heads, dim int }{{r.q4.p.idxNH, r.q4.p.idxHD}, {4, 128}} {
		for _, nBlk := range []int{1, 37, 255, 256, 257, 1000} {
			t.Run(fmt.Sprintf("%dx%d/%d", g.heads, g.dim, nBlk), func(t *testing.T) {
				saved := r.q4.p
				defer func() { r.q4.p = saved }()
				r.q4.p.idxNH, r.q4.p.idxHD = g.heads, g.dim
				cr := r.q4.p.cr
				pos := nBlk*cr + rng.IntN(cr) // a row whose complete blocks number nBlk
				if (pos+1)/cr != nBlk {
					pos = nBlk*cr - 1
				}
				if (pos+1)/cr != nBlk {
					t.Fatalf("position %d has %d complete blocks, not %d", pos, (pos+1)/cr, nBlk)
				}
				qv, kv := make([]float32, g.heads*g.dim), make([]float32, nBlk*g.dim)
				for i := range qv {
					qv[i] = float32(rng.NormFloat64())
				}
				for i := range kv {
					kv[i] = float32(rng.NormFloat64())
				}
				rowS, tileS := make([]float32, nBlk), make([]float32, nBlk)
				err := r.do(func() error {
					defer r.onLine(mem.LineTest)()
					qb, kb := r.up32(qv), r.up32(kv)
					dRow, dTile := wbuf[float32](r, nBlk), wbuf[float32](r, nBlk)
					if e := r.qwen4IdxScores(qb, kb, pos, 1, nBlk, nBlk, dRow); e != nil {
						return e
					}
					row := r.q4.pIdxScoresRow
					r.q4.pIdxScoresRow = Pipeline{} // the tiles
					e := r.qwen4IdxScores(qb, kb, pos, 1, nBlk, nBlk, dTile)
					r.q4.pIdxScoresRow = row
					if e != nil {
						return e
					}
					if e := r.stream.Sync(); e != nil {
						return e
					}
					if e := gpu.Download(dRow, rowS); e != nil {
						return e
					}
					return gpu.Download(dTile, tileS)
				})
				if err != nil {
					t.Fatal(err)
				}
				nonzero := 0
				for b := range nBlk {
					if math.Float32bits(rowS[b]) != math.Float32bits(tileS[b]) {
						t.Fatalf("block %d: qsa_idx_scores_row %v, qsa_idx_scores %v", b, rowS[b], tileS[b])
					}
					if tileS[b] != 0 {
						nonzero++
					}
				}
				if nonzero == 0 {
					t.Fatal("every score is zero: the comparison would pass on nothing")
				}
			})
		}
	}
}

// MiniCPM5-MoE on CUDA against the CPU. The committed fixture (minicpm5-moe-tiny: hidden 32, MoE intermediate 24) is under the
// CUDA MoE kernels' 32-element alignment and declines residency, so the test widens a copy in a temp dir
// (minicpm5WidenedFixture) and runs that. The bar is the family bar of TestQwen35ResidentParityCUDA (worst cosine >= 0.95,
// drift <= 0.02, the replay after Reset reproducing the first run), with one allowance: up to minicpm5TieMax positions may
// read under the floor when each is a near-tie. Both sides quantize activations at int4, each with its own rounding, and on
// random weights a router whose top experts nearly tie flips at one position. A near-tie here is a low position between two
// high ones (no decay) where the CPU's own logits also move when its int4 projections run on f32 activations
// (decoder.SetInt4FloatActForTest): the position is sensitive to activation rounding on the CPU itself, which a CUDA wiring
// error is not. The plant drops the shared expert from every layer of the built resident, and the same bar must go red on it.

const (
	minicpm5ParityTokens = 128
	minicpm5TieMax       = 2     // isolated near-tie positions allowed under the floor
	minicpm5TieNeighbour = 0.999 // a near-tie position's neighbours read at least this
)

type minicpm5Parity struct {
	cos    []float64
	agree  int
	replay float64
}

// grade returns the worst cosine and the drift (first minus worst) over every position but the near-ties, and the count of
// low positions that are not near-ties. sensitive marks the positions where the CPU's logits move with activation rounding.
func (p minicpm5Parity) grade(sensitive map[int]bool) (worst, drift float64, ties []int, bad int) {
	worst = 1
	for i, c := range p.cos {
		if c >= 0.95 {
			worst = min(worst, c)
			continue
		}
		isolated := i > 0 && i+1 < len(p.cos) && p.cos[i-1] >= minicpm5TieNeighbour && p.cos[i+1] >= minicpm5TieNeighbour
		if isolated && sensitive[i] && len(ties) < minicpm5TieMax {
			ties = append(ties, i)
			continue
		}
		bad++
		worst = min(worst, c)
	}
	return worst, p.cos[0] - worst, ties, bad
}

func (p minicpm5Parity) red(sensitive map[int]bool) bool {
	worst, drift, _, bad := p.grade(sensitive)
	return bad > 0 || worst < 0.95 || drift > 0.02 || p.agree < len(p.cos)-minicpm5TieMax || p.replay < 0.9999999
}

func (p minicpm5Parity) report(sensitive map[int]bool) string {
	worst, drift, ties, bad := p.grade(sensitive)
	return fmt.Sprintf("worst cosine %.6f outside near-ties (tok1 %.6f, drift %.4f), near-tie positions %v (cos %v), other low positions %d, argmax agree %d/%d, replay self-cosine %.9f",
		worst, p.cos[0], drift, ties, tieCos(p.cos, ties), bad, p.agree, len(p.cos), p.replay)
}

func tieCos(cos []float64, at []int) []string {
	var out []string
	for _, i := range at {
		out = append(out, fmt.Sprintf("%.3f", cos[i]))
	}
	return out
}

// minicpm5CUDARun decodes minicpm5ParityTokens positions resident on CUDA against the CPU logits cpu, then replays the first 16
// after Reset. plant, when non-nil, edits the built resident before the run.
func minicpm5CUDARun(t *testing.T, ckpt, quant string, cpu [][]float32, vocab int, plant func(*testing.T, *cudaResident)) minicpm5Parity {
	t.Helper()
	m, err := decoder.Load(ckpt, decoder.Options{Backend: "cuda", Quant: quant})
	if err != nil {
		t.Fatalf("load cuda: %v", err)
	}
	defer m.Close()
	rf := m.ResidentForwardForTest()
	if rf == nil {
		t.Fatalf("minicpm5_moe did not go resident on CUDA (path %q): %s", m.DecodePath(), m.ResidentDecline())
	}
	r, ok := rf.(*cudaResident)
	if !ok {
		t.Fatalf("resident is %T, want *cudaResident", rf)
	}
	if !slices.ContainsFunc(r.layers, func(l cudaLayer) bool { return l.walk.FFN.FFN.MoE.SharedIntermediateDim > 0 }) {
		t.Fatal("no layer of the resident carries a shared expert")
	}
	if plant != nil {
		plant(t, r)
	}
	rf.Reset()
	p := minicpm5Parity{replay: 1}
	var opening [][]float32
	for i := range minicpm5ParityTokens {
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
		p.cos = append(p.cos, cos)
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

func TestMiniCPM5ResidentParityCUDA(t *testing.T) {
	const src, quant = "../../decoder/testdata/minicpm5-moe-tiny", "int4" // the CUDA stacked-expert GEMVs are int4 only
	requireDeviceAndFixture(t, src)
	ckpt := minicpm5WidenedFixture(t, src)

	cpuLogits := func(floatAct bool) ([][]float32, int) {
		mc, err := decoder.Load(ckpt, decoder.Options{Backend: "cpu", Quant: quant})
		if err != nil {
			t.Fatalf("load cpu: %v", err)
		}
		defer mc.Close()
		decoder.SetInt4FloatActForTest(mc, floatAct)
		defer decoder.SetInt4FloatActForTest(mc, false)
		_, _, _, _, _, _, vocab := mc.Dims()
		cache := mc.NewCache(minicpm5ParityTokens + 1)
		out := make([][]float32, minicpm5ParityTokens)
		for i := range minicpm5ParityTokens {
			l, err := mc.ForwardForTest((i*131+7)%vocab, cache)
			if err != nil {
				t.Fatalf("cpu forward[%d] (f32 activations %v): %v", i, floatAct, err)
			}
			out[i] = slices.Clone(l)
		}
		return out, vocab
	}
	cpu, vocab := cpuLogits(false)
	cpuF, _ := cpuLogits(true)
	if n := decoder.Int4FloatActMissedForTest(); n != 0 {
		t.Fatalf("%d int4 projections ran on int8 activations with f32 activations requested", n)
	}
	sensitive := map[int]bool{}
	for i := range cpu {
		if c, _ := cosF32(cpu[i], cpuF[i]); c < minicpm5TieNeighbour {
			sensitive[i] = true
		}
	}
	t.Logf("positions where the CPU's logits move with activation rounding (cosine under %g): %v", minicpm5TieNeighbour, slices.Sorted(maps.Keys(sensitive)))

	base := minicpm5CUDARun(t, ckpt, quant, cpu, vocab, nil)
	t.Logf("minicpm5_moe widened at %s, %d positions: %s", quant, minicpm5ParityTokens, base.report(sensitive))
	if base.red(sensitive) {
		t.Errorf("minicpm5_moe on CUDA fails the family bar against the CPU (worst >= 0.95 and drift <= 0.02 outside at most %d isolated near-ties, argmax agree >= %d/%d, replay >= 0.9999999)",
			minicpm5TieMax, minicpm5ParityTokens-minicpm5TieMax, minicpm5ParityTokens)
	}

	planted := minicpm5CUDARun(t, ckpt, quant, cpu, vocab, func(t *testing.T, r *cudaResident) {
		for i := range r.layers {
			r.layers[i].walk.FFN.FFN.MoE.SharedIntermediateDim = 0
		}
	})
	t.Logf("plant (shared expert dropped on every layer): %s, red=%v", planted.report(sensitive), planted.red(sensitive))
	if !planted.red(sensitive) {
		t.Error("with the shared expert dropped, the CUDA run still passes the bar: this test cannot see a broken MoE layer")
	}
}

// minicpm5WidenedFixture writes a random-weight copy of the MiniCPM5-MoE checkpoint at src into a test temp dir at widths the
// CUDA resident accepts (hidden 64, MoE and shared-expert intermediate 64, dense intermediate 128) and returns its path. Tensor
// names, attention head shapes and the rest of the config are the source's; each tensor is drawn from a normal at the source
// tensor's own mean and spread, from a fixed seed. It tests wiring, so the weights need no meaning.
func minicpm5WidenedFixture(t *testing.T, src string) string {
	t.Helper()
	const hidden, moeInter, denseInter = 64, 64, 128
	raw, err := os.ReadFile(filepath.Join(src, "model.safetensors"))
	if err != nil {
		t.Skipf("no fixture at %s: %v", src, err)
	}
	var cfg map[string]any
	cfgRaw, err := os.ReadFile(filepath.Join(src, "config.json"))
	if err != nil {
		t.Fatalf("read config: %v", err)
	}
	if err := json.Unmarshal(cfgRaw, &cfg); err != nil {
		t.Fatalf("parse config: %v", err)
	}
	cfg["hidden_size"], cfg["moe_intermediate_size"], cfg["intermediate_size"] = hidden, moeInter, denseInter

	if len(raw) < 8 {
		t.Fatalf("%s: truncated safetensors", src)
	}
	hlen := binary.LittleEndian.Uint64(raw[:8])
	var hdr map[string]json.RawMessage
	if err := json.Unmarshal(raw[8:8+hlen], &hdr); err != nil {
		t.Fatalf("parse safetensors header: %v", err)
	}
	data := raw[8+hlen:]
	type tinfo struct {
		Dtype   string `json:"dtype"`
		Shape   []int  `json:"shape"`
		Offsets [2]int `json:"data_offsets"`
	}
	// shape gives a tensor's widened [out, in]: only the hidden size and the FFN widths change.
	shape := func(name string, s []int) []int {
		inter := moeInter
		if strings.Contains(name, "layers.0.mlp.") { // the dense prefix layer (first_k_dense_replace 1)
			inter = denseInter
		}
		switch {
		case strings.HasSuffix(name, "norm.weight"):
			return []int{hidden}
		case strings.Contains(name, "e_score_correction_bias"):
			return s
		case strings.Contains(name, "down_proj"):
			return []int{hidden, inter}
		case strings.Contains(name, "gate_proj") || strings.Contains(name, "up_proj"):
			return []int{inter, hidden}
		case strings.Contains(name, "o_proj"):
			return []int{hidden, s[1]}
		default: // embed_tokens, lm_head, the router, q/k/v
			return []int{s[0], hidden}
		}
	}
	rng := rand.New(rand.NewPCG(20261217, 0))
	names := make([]string, 0, len(hdr))
	for name := range hdr {
		if name != "__metadata__" {
			names = append(names, name)
		}
	}
	slices.Sort(names)
	outHdr := map[string]tinfo{}
	var blob []byte
	for _, name := range names {
		var ti tinfo
		if err := json.Unmarshal(hdr[name], &ti); err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if ti.Dtype != "F32" {
			t.Fatalf("%s: dtype %s, want F32", name, ti.Dtype)
		}
		var mean, sq float64
		n := (ti.Offsets[1] - ti.Offsets[0]) / 4
		for off := ti.Offsets[0]; off < ti.Offsets[1]; off += 4 {
			v := float64(math.Float32frombits(binary.LittleEndian.Uint32(data[off:])))
			mean += v
			sq += v * v
		}
		mean /= float64(n)
		std := math.Sqrt(max(0, sq/float64(n)-mean*mean))
		if std == 0 {
			std = 0.02
		}
		s := shape(name, ti.Shape)
		cnt := 1
		for _, d := range s {
			cnt *= d
		}
		start := len(blob)
		for range cnt {
			blob = binary.LittleEndian.AppendUint32(blob, math.Float32bits(float32(mean+std*rng.NormFloat64())))
		}
		outHdr[name] = tinfo{Dtype: "F32", Shape: s, Offsets: [2]int{start, len(blob)}}
	}
	hb, err := json.Marshal(outHdr)
	if err != nil {
		t.Fatal(err)
	}
	for len(hb)%8 != 0 {
		hb = append(hb, ' ')
	}
	out := binary.LittleEndian.AppendUint64(nil, uint64(len(hb)))
	out = append(append(out, hb...), blob...)
	cb, err := json.Marshal(cfg)
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "config.json"), cb, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors"), out, 0o644); err != nil {
		t.Fatal(err)
	}
	return dir
}

// loadQwen4Cache loads one of the tiny Qwen4-MoE fixtures as a CUDA resident at int4, with the expert cache at slots slots (0 for
// the fully resident control arm) and, under it, the CPU computing the misses when cpuMisses is set.
func loadQwen4Cache(t *testing.T, fixture string, micro bool, slots int, cpuMisses bool, knobs ...decoder.Knobs) (*decoder.Model, *cudaResident) {
	t.Helper()
	src := "../../decoder/testdata/" + fixture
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
	o := decoder.Options{Backend: "cuda", Quant: "int4", ResidentContext: 512, MoECacheExperts: slots > 0, MoECacheSlots: slots, MoECPUMisses: cpuMisses}
	if len(knobs) > 0 {
		o.Knobs = &knobs[0]
	}
	m, err := decoder.Load(dir, o)
	if err != nil {
		t.Fatal(err)
	}
	r := mustResident(t, m)
	if slots > 0 {
		// Not engaging the cache would compare the resident path with itself (gemma4_moe_cache_test's tautology guard).
		if !r.cacheExperts || r.cacheSlots != slots {
			m.Close()
			t.Fatalf("asked for the expert cache at %d slots; the resident has cacheExperts=%v at %d slots", slots, r.cacheExperts, r.cacheSlots)
		}
		if cpuMisses && !r.cpu.on {
			m.Close()
			t.Fatal("asked for --moe-cpu-misses; the resident did not turn it on")
		}
	}
	return m, r
}

// qwen4CacheRun decodes n tokens one row at a time from position 0 and returns every row's logits.
func qwen4CacheRun(t *testing.T, m *decoder.Model, r *cudaResident, n int) [][]float32 {
	t.Helper()
	_, _, _, _, _, _, vocab := m.Dims()
	out := make([][]float32, n)
	for i := range n {
		l, err := r.Forward(m.EmbedResidentForTest((i*131+7)%vocab), i)
		if err != nil {
			t.Fatalf("forward pos %d: %v", i, err)
		}
		out[i] = slices.Clone(l)
	}
	return out
}

// TestQwen4_cacheExpertsBitExact holds Qwen4-MoE's routed experts read through the expert cache (qwen4ExpertsCached) to the fully
// resident path, bit for bit, on both tiny fixtures (4 experts, top 2): at 2 slots every routed expert is copied in on every token,
// at 3 the cache keeps one across tokens and evicts. The batched prefill stays on under the cache.
func TestQwen4_cacheExpertsBitExact(t *testing.T) {
	requireCUDADevice(t)
	const n = 40
	for _, fx := range []struct {
		name  string
		micro bool
	}{{"qwen4-moe-tiny", false}, {"qwen4_moe-tiny", true}} {
		t.Run(fx.name, func(t *testing.T) {
			m0, r0 := loadQwen4Cache(t, fx.name, fx.micro, 0, false)
			want := qwen4CacheRun(t, m0, r0, n)
			m0.Close()
			for _, slots := range []int{2, 3} {
				m, r := loadQwen4Cache(t, fx.name, fx.micro, slots, false)
				got := qwen4CacheRun(t, m, r, n)
				stats, _ := m.ExpertCacheStats()
				batched, why := r.PrefillPath()
				passes := r.q4.pairsLayers
				m.Close()
				if stats.Misses == 0 {
					t.Fatalf("%d slots: no expert was copied in: the cache did not run", slots)
				}
				if slots == 3 && stats.Hits == 0 {
					t.Fatalf("3 slots: no hit, so nothing was reused across tokens")
				}
				for i := range want {
					for j := range want[i] {
						if got[i][j] != want[i][j] {
							t.Fatalf("%d slots, pos %d logit %d: cached %.9g, resident %.9g", slots, i, j, got[i][j], want[i][j])
						}
					}
				}
				if !batched {
					t.Errorf("%d slots: PrefillPath = sequential: %s", slots, why)
				}
				if passes != 0 {
					t.Errorf("%d slots: %d layers ran gemv_w4a8_moe_pairs, which reads the whole expert stack", slots, passes)
				}
				t.Logf("%d slots: %d rows bit-identical to the resident path (%d hits, %d misses)", slots, n, stats.Hits, stats.Misses)
			}
		})
	}
}

// TestQwen4_cacheCPUMisses: with --moe-cpu-misses the CPU computes the misses, rounding its sums its own way, so the logits are held
// near the resident path's (cosine, and the argmax of each row), not to its bits; and the CPU must have computed some.
func TestQwen4_cacheCPUMisses(t *testing.T) {
	requireCUDADevice(t)
	const n = 40
	m0, r0 := loadQwen4Cache(t, "qwen4-moe-tiny", false, 0, false)
	want := qwen4CacheRun(t, m0, r0, n)
	m0.Close()
	m, r := loadQwen4Cache(t, "qwen4-moe-tiny", false, 2, true)
	got := qwen4CacheRun(t, m, r, n)
	cpuExperts := r.cpu.experts
	m.Close()
	if cpuExperts == 0 {
		t.Fatal("the CPU computed no expert")
	}
	same := 0
	for i := range want {
		var dot, a, b float64
		for j := range want[i] {
			dot += float64(want[i][j]) * float64(got[i][j])
			a += float64(want[i][j]) * float64(want[i][j])
			b += float64(got[i][j]) * float64(got[i][j])
		}
		if c := dot / math.Sqrt(a*b); c < 0.999 {
			t.Errorf("pos %d: cosine %.6f to the resident path", i, c)
		}
		if argmaxF32(got[i]) == argmaxF32(want[i]) {
			same++
		}
	}
	if same < n-2 {
		t.Errorf("argmax equal at %d of %d rows", same, n)
	}
	t.Logf("CPU computed %d experts; argmax equal at %d of %d rows", cpuExperts, same, n)
}

// TestQwen4_cachePrefillMatchesSequential holds the batched prefill under the expert cache (qwen4ExpertsRows admitting each expert
// to a slot before its launches) to the per-token path on the same resident, bit for bit: the prompt's last logits, the state it
// leaves and 24 decoded tokens (qwen4PrefillAgainstSequential's exact arm). Passes of 64 and 12 rows; at 2 slots of 4 every layer of
// a long pass evicts experts it ran earlier in the same pass, so a slot is copied over while launches that read it may be queued.
func TestQwen4_cachePrefillMatchesSequential(t *testing.T) {
	requireCUDADevice(t)
	for _, fx := range []struct {
		name  string
		eos   int
		micro bool
	}{{"qwen4-moe-tiny", 2, false}, {"qwen4_moe-tiny", 255, true}} {
		for _, slots := range []int{2, 3} {
			for _, chunk := range []string{"64", "12"} {
				t.Run(fmt.Sprintf("%s/%dslots/chunk%s", fx.name, slots, chunk), func(t *testing.T) {
					m, r := loadQwen4Cache(t, fx.name, fx.micro, slots, false,
						decoder.Knobs{"GOINFER_CUDA_FAST_PREFILL": "0", "GOINFER_PREFILL_CHUNK": chunk})
					defer m.Close()
					if batched, why := r.PrefillPath(); !batched {
						t.Fatalf("PrefillPath = sequential: %s", why)
					}
					before, _ := m.ExpertCacheStats()
					for _, n := range []int{5, 40, 150} {
						qwen4PrefillAgainstSequential(t, m, r, fx.eos, n, "exact")
					}
					after, _ := m.ExpertCacheStats()
					if after.Misses == before.Misses {
						t.Fatal("no expert was copied in: the cache did not run")
					}
					if r.q4.pairsLayers != 0 {
						t.Fatalf("%d layers ran gemv_w4a8_moe_pairs under the cache", r.q4.pairsLayers)
					}
				})
			}
		}
	}
}

// loadQwen4Slots loads one of the tiny Qwen4-MoE fixtures as a CUDA resident at int4 with slots KV slots, the batched prefill held
// to the per-token path's bits (GOINFER_CUDA_FAST_PREFILL=0).
func loadQwen4Slots(t *testing.T, fixture string, micro bool, slots int) (*decoder.Model, *cudaResident) {
	t.Helper()
	src := "../../decoder/testdata/" + fixture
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
	m, err := decoder.Load(dir, decoder.Options{Backend: "cuda", Quant: "int4", ResidentContext: 512, ResidentKVSlots: slots,
		Knobs: &decoder.Knobs{"GOINFER_CUDA_FAST_PREFILL": "0", "GOINFER_PREFILL_CHUNK": "16"}})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { m.Close() })
	return m, mustResident(t, m)
}

// qwen4SlotTurn is one conversation's turn on the bound slot: the prompt prefilled in batched passes (prompt rows from position 0),
// or one decoded token at position pos.
func qwen4SlotTurn(t *testing.T, r qwen4Turner, embs [][]float32, pos, prompt int) []float32 {
	t.Helper()
	l, err := qwen4SlotTurnErr(r, embs, pos, prompt)
	if err != nil {
		t.Fatal(err)
	}
	return l
}

// qwen4Turner is a resident a conversation's turns run on: a whole-model resident or a layer split.
type qwen4Turner interface {
	PrefillLast(ctx context.Context, embeddings [][]float32, startPos int) ([]float32, error)
	Forward(embedding []float32, pos int) ([]float32, error)
}

// qwen4SlotTurnErr is qwen4SlotTurn returning the turn's error.
func qwen4SlotTurnErr(r qwen4Turner, embs [][]float32, pos, prompt int) ([]float32, error) {
	var l []float32
	var err error
	if pos == 0 {
		l, err = r.PrefillLast(context.Background(), embs[:prompt], 0)
	} else {
		l, err = r.Forward(embs[pos], pos)
	}
	return slices.Clone(l), err
}

// qwen4SlotPlan is a conversation's turns: a prompt of prompt rows, then one token at a time to n.
func qwen4SlotPlan(prompt, n int) []int {
	turns := []int{0}
	for p := prompt; p < n; p++ {
		turns = append(turns, p)
	}
	return turns
}

// TestQwen4Slots_conversationsKeepTheirOwnState: a Qwen4-MoE resident that asked for two KV slots has two, and two conversations, each
// a batched prompt then decoded tokens, run one turn each in alternation on their own slots, each equal the same conversation run alone
// on a one-slot resident, every logit of every turn. The prompts are long enough (21 and 26 rows, 48 positions) that the indexer
// compresses blocks, selects among them and keeps an unfinished tail, and the n-gram rings and token histories differ between the two.
// With the Qwen4-MoE state left bound across the switch (the plant), the DeltaNet state still switches and the logits must differ.
func TestQwen4Slots_conversationsKeepTheirOwnState(t *testing.T) {
	requireCUDADevice(t)
	const n = 48
	for _, fx := range []struct {
		name  string
		micro bool
	}{{"qwen4-moe-tiny", false}, {"qwen4_moe-tiny", true}} {
		t.Run(fx.name, func(t *testing.T) {
			mo, one := loadQwen4Slots(t, fx.name, fx.micro, 1)
			if k := one.KVSlots(); k != 1 {
				t.Fatalf("asked for one KV slot, have %d", k)
			}
			A, B := recurrentSlotSeqs(mo, n)
			pa, pb := 21, 26
			solo := func(embs [][]float32, prompt int) [][]float32 {
				one.Reset()
				var out [][]float32
				for _, pos := range qwen4SlotPlan(prompt, n) {
					out = append(out, qwen4SlotTurn(t, one, embs, pos, prompt))
				}
				return out
			}
			refA, refB := solo(A, pa), solo(B, pb)
			_, two := loadQwen4Slots(t, fx.name, fx.micro, 2)
			if k := two.KVSlots(); k != 2 {
				t.Fatalf("asked for two KV slots, have %d", k)
			}
			if len(two.q4.slots) != 2 {
				t.Fatalf("two KV slots, and %d Qwen4-MoE slot states", len(two.q4.slots))
			}
			// interleave counts the logits that differ from the solo runs. A turn the resident refuses ends the run: under the plant
			// a conversation finds the other's token history, which the resident refuses as a history it does not follow; that is
			// counted as a difference, and is a failure without the plant.
			interleave := func(planted bool) int {
				for s := range 2 {
					recurrentSlotBind(t, two, s)
					two.Reset()
				}
				plans := [][]int{qwen4SlotPlan(pa, n), qwen4SlotPlan(pb, n)}
				differ := 0
				for i := 0; i < max(len(plans[0]), len(plans[1])); i++ {
					for s, c := range []struct {
						embs   [][]float32
						prompt int
						want   [][]float32
					}{{A, pa, refA}, {B, pb, refB}} {
						if i >= len(plans[s]) {
							continue
						}
						recurrentSlotBind(t, two, s)
						l, err := qwen4SlotTurnErr(two, c.embs, plans[s][i], c.prompt)
						if err != nil {
							if !planted {
								t.Fatal(err)
							}
							t.Logf("planted: turn %d of conversation %d refused: %v", i, s, err)
							return differ + 1
						}
						differ += logitsDiffer(l, c.want[i])
					}
				}
				return differ
			}
			if d := interleave(false); d != 0 {
				t.Errorf("interleaved on two slots: %d logits differ from each conversation's solo run", d)
			}
			for _, plant := range []struct {
				name string
				on   qwen4SlotPlant
			}{{"no Qwen4-MoE state switched", qwen4SlotPlantNoSwitch}, {"the history switched, the keys, tails and rings shared", qwen4SlotPlantSharedBuffers}} {
				two.q4.slotPlant = plant.on
				d := interleave(true)
				two.q4.slotPlant = qwen4SlotPlantNone
				t.Logf("planted (%s): %d logits differ", plant.name, d)
				if d == 0 {
					t.Errorf("planted (%s): the conversations still equal their solo runs: the check does not see it", plant.name)
				}
			}
		})
	}
}

// TestQwen4Interleave_generationsMatchAlone: a Qwen4-MoE resident has no multi-sequence step, so with GOINFER_RESIDENT_INTERLEAVE=1
// and two KV slots EnableResidentConcurrency lets two generations run at once by turns (decoder.Model.interleaveResident), and each
// greedy reply equals the same prompt generated alone. Some run of the batcher must serve both generations' tokens, or they never
// overlapped and the comparison proves nothing. Without the knob the resident keeps one generation at a time. The cache arm runs
// it under the expert cache with host-computed misses, which keeps the two slots asked for (cudaKVSlotsRequest). A long prompt under
// the interleaver (Batcher.Share) prefills as one step alone, and beside a decoding generation gives the resident up between its
// passes (decoder.PrefillYielder, the passes narrowed to 32 rows); either way its reply equals the same prompt prefilled whole on the
// resident without the knob: Qwen4's prefill is the same bits whole or stopped and resumed at a pass.
func TestQwen4Interleave_generationsMatchAlone(t *testing.T) {
	requireCUDADevice(t)
	src := "../../decoder/testdata/qwen4-moe-tiny"
	if _, err := os.Stat(src + "/model.safetensors"); err != nil {
		t.Skipf("no qwen4_moe fixture at %s: %v", src, err)
	}
	dir := t.TempDir()
	if err := os.CopyFS(dir, os.DirFS(src)); err != nil {
		t.Fatal(err)
	}
	for _, cacheSlots := range []int{0, 2} {
		t.Run(map[bool]string{false: "resident", true: "cache"}[cacheSlots > 0], func(t *testing.T) {
			qwen4Interleave(t, dir, cacheSlots)
		})
	}
}

func qwen4Interleave(t *testing.T, dir string, cacheSlots int) {
	load := func(interleave string) *decoder.Model {
		m, err := decoder.Load(dir, decoder.Options{Backend: "cuda", Quant: "int4", ResidentContext: 512, ResidentKVSlots: 2, ResidentPrefillChunk: 32,
			MoECacheExperts: cacheSlots > 0, MoECacheSlots: cacheSlots, MoECPUMisses: cacheSlots > 0,
			Knobs: &decoder.Knobs{"GOINFER_CUDA_FAST_PREFILL": "0", "GOINFER_RESIDENT_INTERLEAVE": interleave}})
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { m.Close() })
		r := mustResident(t, m)
		if k := r.KVSlots(); k != 2 {
			t.Fatalf("asked for two KV slots, have %d", k)
		}
		if r.cacheExperts != (cacheSlots > 0) {
			t.Fatalf("asked for the expert cache at %d slots; the resident has cacheExperts=%v", cacheSlots, r.cacheExperts)
		}
		return m
	}
	whole := load("")
	if n := whole.EnableResidentConcurrency(2); n != 1 {
		t.Fatalf("without GOINFER_RESIDENT_INTERLEAVE, EnableResidentConcurrency(2) = %d, want 1", n)
	}
	m := load("1")
	if n := m.EnableResidentConcurrency(2); n != 2 {
		t.Fatalf("with GOINFER_RESIDENT_INTERLEAVE=1, EnableResidentConcurrency(2) = %d, want 2", n)
	}
	genOn := func(m *decoder.Model, prompt []int, n int) []int {
		ch, g := m.Generate(context.Background(), prompt, n, decoder.SamplingParams{})
		var ids []int
		for id := range ch {
			ids = append(ids, id)
		}
		if err := g.Err(); err != nil {
			t.Errorf("generate: %v", err)
		}
		if g.ResidentDeclined != "" {
			t.Errorf("a %d-token prompt left the resident: %s", len(prompt), g.ResidentDeclined)
		}
		return ids
	}
	gen := func(prompt []int, n int) []int { return genOn(m, prompt, n) }
	const n = 120
	p0 := []int{1, 7, 42, 100, 5, 200, 13, 88, 3, 71, 128, 9, 250, 17, 60, 200, 31, 4}
	p1 := []int{1, 9, 77, 140, 22, 6, 91, 230, 15, 50, 3, 199, 61, 8, 120, 44, 12, 170, 26, 90, 2}
	alone0, alone1 := gen(p0, n), gen(p1, n)
	m.ForgetResidentForTest()
	before := m.ResidentBatchStats()
	var got0, got1 []int
	var wg sync.WaitGroup
	wg.Add(2)
	go func() { defer wg.Done(); got0 = gen(p0, n) }()
	go func() { defer wg.Done(); got1 = gen(p1, n) }()
	wg.Wait()
	if !slices.Equal(got0, alone0) {
		t.Errorf("generation 0: concurrent %v, alone %v", got0, alone0)
	}
	if !slices.Equal(got1, alone1) {
		t.Errorf("generation 1: concurrent %v, alone %v", got1, alone1)
	}
	st := m.ResidentBatchStats()
	runs, solo := st.Runs-before.Runs, st.SoloTokens-before.SoloTokens
	t.Logf("%d runs served %d tokens, each through its own forward (%d steps)", runs, solo, st.Steps-before.Steps)
	if st.Steps != before.Steps {
		t.Errorf("%d batched steps on a resident without one", st.Steps-before.Steps)
	}
	if solo <= runs {
		t.Errorf("%d runs served %d tokens: no run held both generations' tokens, so they never took turns", runs, solo)
	}

	long := make([]int, 200) // six 32-row passes, inside a slot's 256 positions with its reply
	for i := range long {
		long[i] = (i*37+11)%240 + 2
	}
	want := genOn(whole, long, 24)
	m.ForgetResidentForTest()
	before = m.ResidentBatchStats()
	mustResident(t, m).prefillChunkCap.Store(32)
	if got := gen(long, 24); !slices.Equal(got, want) {
		t.Errorf("a long prompt prefilled alone under the interleaver: %v, prefilled whole %v", got, want)
	}
	// Alone nobody waits: one step to the prompt's tail, then the tail.
	if passes := m.ResidentBatchStats().PrefillPasses - before.PrefillPasses; passes > 2 {
		t.Errorf("a 200-token prompt alone took %d prefill steps: it stopped with nobody waiting", passes)
	}
	m.ForgetResidentForTest()
	before = m.ResidentBatchStats()
	var gotLong []int
	wg.Add(2)
	go func() { defer wg.Done(); got0 = gen(p0, n) }()
	go func() { defer wg.Done(); time.Sleep(20 * time.Millisecond); gotLong = gen(long, 24) }()
	wg.Wait()
	if !slices.Equal(got0, alone0) {
		t.Errorf("generation 0 beside a chunked prefill: %v, alone %v", got0, alone0)
	}
	if !slices.Equal(gotLong, want) {
		t.Errorf("a long prompt prefilled beside a decoding generation: %v, prefilled whole %v", gotLong, want)
	}
	if passes := m.ResidentBatchStats().PrefillPasses - before.PrefillPasses; passes <= 2 {
		t.Errorf("a 200-token prompt beside a decoding generation took %d prefill steps: it never gave the resident up", passes)
	}
}

// TestQwen4SplitSlots_conversationsKeepTheirOwnState is TestQwen4Slots_conversationsKeepTheirOwnState on a layer split, its ranges on one
// device: a split whose model asked for two KV slots has two on every range, and two conversations run one turn each in alternation on
// their own slots (splitKVSub.UseKVSlot binds the slot on every range) each equal the same conversation run alone on a one-slot split,
// every logit of every turn. The splits are qwen4GraphsFixtures' three-way cuts (the n-gram block's layer, a range of DeltaNet layers
// alone, the QSA layer's range). With only the first range bound (the plant), the later ranges share one slot and the logits must differ.
func TestQwen4SplitSlots_conversationsKeepTheirOwnState(t *testing.T) {
	requireCUDADevice(t)
	const n = 48
	for _, fx := range []struct {
		name   string
		micro  bool
		counts []int
	}{{"qwen4-moe-tiny", false, []int{1, 2, 1}}, {"qwen4_moe-tiny", true, []int{3, 3, 2}}} { // qwen4GraphsFixtures' three-way cuts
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
			split := func(slots int) (*decoder.Model, *splitResident) {
				host, err := decoder.Load(dir, decoder.Options{Backend: "cpu", Quant: "int4", ResidentContext: 512, ResidentKVSlots: slots,
					Knobs: &decoder.Knobs{"GOINFER_CUDA_FAST_PREFILL": "0", "GOINFER_PREFILL_CHUNK": "16"}})
				if err != nil {
					t.Fatal(err)
				}
				t.Cleanup(func() { host.Close() })
				sr, lo := &splitResident{}, 0
				t.Cleanup(func() { _ = sr.Close() })
				for i, c := range fx.counts {
					s := &buildState{m: host, part: layerPart{lo: lo, hi: lo + c, dev: 0, head: i == len(fx.counts)-1}}
					r, err := s.build(false, nil)
					_ = s.kq.Close()
					if err != nil {
						t.Fatalf("range %d-%d: %v", lo, lo+c-1, err)
					}
					if k := r.KVSlots(); k != slots || slots > 1 && len(r.q4.slots) != slots {
						t.Fatalf("range %d-%d: %d KV slots and %d Qwen4-MoE slot states, asked for %d", lo, lo+c-1, k, len(r.q4.slots), slots)
					}
					sr.parts, lo = append(sr.parts, r), lo+c
				}
				if k := (splitKVSub{s: sr}).KVSlots(); k != slots {
					t.Fatalf("a split asked for %d KV slots has %d", slots, k)
				}
				return host, sr
			}
			host, one := split(1)
			A, B := recurrentSlotSeqs(host, n)
			pa, pb := 21, 26
			solo := func(embs [][]float32, prompt int) [][]float32 {
				one.Reset()
				var out [][]float32
				for _, pos := range qwen4SlotPlan(prompt, n) {
					out = append(out, qwen4SlotTurn(t, one, embs, pos, prompt))
				}
				return out
			}
			refA, refB := solo(A, pa), solo(B, pb)
			_, two := split(2)
			kv := splitKVSub{s: two}
			bind := func(s int) {
				t.Helper()
				if err := kv.UseKVSlot(s); err != nil {
					t.Fatal(err)
				}
			}
			interleave := func(planted bool) int {
				for s := range 2 {
					bind(s)
					two.Reset()
				}
				plans := [][]int{qwen4SlotPlan(pa, n), qwen4SlotPlan(pb, n)}
				differ := 0
				for i := 0; i < max(len(plans[0]), len(plans[1])); i++ {
					for s, c := range []struct {
						embs   [][]float32
						prompt int
						want   [][]float32
					}{{A, pa, refA}, {B, pb, refB}} {
						if i >= len(plans[s]) {
							continue
						}
						bind(s)
						l, err := qwen4SlotTurnErr(two, c.embs, plans[s][i], c.prompt)
						if err != nil {
							if !planted {
								t.Fatal(err)
							}
							t.Logf("planted: turn %d of conversation %d refused: %v", i, s, err)
							return differ + 1
						}
						differ += logitsDiffer(l, c.want[i])
					}
				}
				return differ
			}
			if d := interleave(false); d != 0 {
				t.Errorf("interleaved on two slots of a split: %d logits differ from each conversation's solo run", d)
			}
			two.slotPlant = splitSlotPlantFirstOnly
			d := interleave(true)
			two.slotPlant = splitSlotPlantNone
			t.Logf("planted (only the first range bound): %d logits differ", d)
			if d == 0 {
				t.Error("planted (only the first range bound): the conversations still equal their solo runs: the check does not see it")
			}
		})
	}
}
