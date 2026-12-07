//go:build cuda && goinfer_testhooks

package cuda

import (
	"context"
	"math"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/internal/runtime/adapter"
)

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
	p := filepath.Join(t.TempDir(), "qwen35-bf16-tiny.gguf")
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
	if batched, why := r.PrefillPath(); batched || !strings.Contains(why, "bf16") {
		t.Errorf("PrefillPath = %v %q, want the sequential path naming bf16", batched, why)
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
// runs on the CPU, and the speculative arena, the MTP head and LoRA decline on a bf16 resident.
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
	if err := r.SetAdapter([]adapter.ResidentAdapterLayer{}); err == nil || !strings.Contains(err.Error(), "W16A32") {
		t.Errorf("an adapter on a bf16 resident: err %v, want a decline naming W16A32", err)
	}
}
