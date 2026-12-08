package hostrelease_test

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/townsendmerino/aikit/v2/linalg"

	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/internal/runtime/hostrelease"
	"github.com/townsendmerino/goinfer/internal/runtime/memprice"
)

func load(t *testing.T, dir string) *decoder.Model {
	t.Helper()
	m, err := decoder.Load(dir, decoder.Options{Backend: "cpu"})
	if err != nil {
		t.Fatalf("load %s: %v", dir, err)
	}
	t.Cleanup(func() { m.Close() })
	return m
}

// TestRelease_dropsLayersAndRefusesTheCPUForward releases a Qwen3.5 hybrid (Gated DeltaNet and gated attention layers) by
// hand on the CPU, where nothing holds a device copy: every per-layer matrix is gone, the embedding and head stay, the
// footprint reads the same, and a generation, which can only run on the CPU here, ends in ErrReleased instead of a panic.
func TestRelease_dropsLayersAndRefusesTheCPUForward(t *testing.T) {
	m := load(t, "../../../decoder/testdata/qwen3_5-tiny")
	w := m.Weights()
	embed, head := w.Embed.Rows(), w.LMHead.Rows()
	before, _, _, _ := memprice.WeightBytesSplit(w, nil)
	var deltas, qattns int
	for i := range w.Layers {
		if w.Layers[i].Delta != nil {
			deltas++
		}
		if w.Layers[i].QAttn != nil {
			qattns++
		}
	}
	if deltas == 0 || qattns == 0 {
		t.Fatalf("the fixture has %d DeltaNet and %d gated attention layers; the test wants both", deltas, qattns)
	}

	dropped, refusal := hostrelease.Release(w, "test")
	if refusal != "" {
		t.Fatalf("refused: %s", refusal)
	}
	if dropped <= 0 {
		t.Fatalf("dropped %d bytes", dropped)
	}
	t.Logf("%d layers (%d DeltaNet, %d gated attention): %d bytes dropped of %d dense", len(w.Layers), deltas, qattns, dropped, before)
	for i := range w.Layers {
		l := &w.Layers[i]
		mats := []*linalg.WeightMat{&l.QProj, &l.KProj, &l.VProj, &l.OProj, &l.GProj, &l.GateProj, &l.UpProj, &l.DownProj}
		if d := l.Delta; d != nil {
			mats = append(mats, &d.InProjQKV, &d.InProjZ, &d.OutProj)
			if d.InProjA != nil || d.InProjB != nil {
				t.Errorf("layer %d: the DeltaNet gate inputs are still held", i)
			}
			if d.NormW == nil {
				t.Errorf("layer %d: the DeltaNet norm went with the matrices", i)
			}
		}
		if q := l.QAttn; q != nil {
			mats = append(mats, &q.QProj, &q.KProj, &q.VProj, &q.OProj)
		}
		for j, mat := range mats {
			if mat.Rows() != 0 || mat.Kind() != linalg.KindNone {
				t.Errorf("layer %d: matrix %d is still held (%d rows, %q)", i, j, mat.Rows(), mat.Kind())
			}
		}
		if l.PreAttnNorm == nil {
			t.Errorf("layer %d: the norms went with the matrices", i)
		}
	}
	if w.Embed.Rows() != embed || w.LMHead.Rows() != head {
		t.Errorf("embedding %d -> %d rows, head %d -> %d: both should stay", embed, w.Embed.Rows(), head, w.LMHead.Rows())
	}
	if after, _, _, _ := memprice.WeightBytesSplit(w, nil); after != before {
		t.Errorf("the dense footprint reads %d after the release, %d before", after, before)
	}
	if w.KQuant != nil {
		t.Error("the K-quant map, which pins the int8 copies, is still held")
	}

	ch, g := m.Generate(context.Background(), []int{1, 2, 3}, 4, decoder.SamplingParams{})
	for range ch {
		t.Error("a token came out of a released model's CPU forward")
	}
	if err := g.Err(); !errors.Is(err, hostrelease.ErrReleased) || !strings.Contains(err.Error(), "test") {
		t.Fatalf("generation error %v, want ErrReleased naming the release", err)
	}

	if _, r := hostrelease.Release(w, "again"); r != "already released" {
		t.Errorf("a second release: refusal %q, want \"already released\"", r)
	}
}

// TestRefusal_keepsExperts: a model with routed experts keeps its host copy (paged or host-read experts are not covered).
func TestRefusal_keepsExperts(t *testing.T) {
	m := load(t, "../../../decoder/testdata/qwen3_5_moe-tiny")
	r := hostrelease.Refusal(m.Weights())
	if !strings.Contains(r, "experts") {
		t.Fatalf("refusal %q, want one naming the experts", r)
	}
	if n, why := hostrelease.Release(m.Weights(), "test"); n != 0 || why != r {
		t.Fatalf("Release dropped %d bytes (refusal %q), want 0 and %q", n, why, r)
	}
}

// TestRelease_qwen4 releases a Qwen4-MoE model by hand on the CPU: the routed and shared experts, the router, every
// hyper-connection, indexer and n-gram projection go; each layer keeps its expert count, the PLE layer keeps its norms and
// n-gram table, the embedding and head stay, and a generation ends in ErrReleased.
func TestRelease_qwen4(t *testing.T) {
	m := load(t, "../../../decoder/testdata/qwen4-moe-tiny")
	w := m.Weights()
	head := w.Arch.Qwen4Head
	if head == nil {
		t.Fatal("the fixture loaded without its Qwen4 weights")
	}
	nExperts, pleLayers, indexers := make([]int, len(w.Layers)), 0, 0
	for i := range w.Layers {
		nExperts[i] = len(w.Layers[i].Experts)
		if nExperts[i] == 0 || w.Layers[i].SharedExpert.Gate.Rows() == 0 {
			t.Fatalf("layer %d has %d experts and a %d-row shared expert; the test wants both", i, nExperts[i], w.Layers[i].SharedExpert.Gate.Rows())
		}
		if ql := head.Layers[i]; ql.PLE != nil {
			pleLayers++
		}
		if head.Layers[i].Indexer != nil {
			indexers++
		}
	}
	if pleLayers == 0 || indexers == 0 {
		t.Fatalf("the fixture has %d PLE and %d indexed layers; the test wants both", pleLayers, indexers)
	}
	embed, lm := w.Embed.Rows(), w.LMHead.Rows()

	if r := hostrelease.Refusal(w); r != "" {
		t.Fatalf("refused: %s", r)
	}
	dropped, refusal := hostrelease.Release(w, "test")
	if refusal != "" || dropped <= 0 {
		t.Fatalf("Release dropped %d bytes, refusal %q", dropped, refusal)
	}
	held := func(what string, m *linalg.WeightMat) {
		t.Helper()
		if m.Rows() != 0 || m.Kind() != linalg.KindNone {
			t.Errorf("%s is still held (%d rows, %q)", what, m.Rows(), m.Kind())
		}
	}
	hc := func(what string, down, up, inject *linalg.WeightMat, norm []float32) {
		t.Helper()
		held(what+" mix down", down)
		held(what+" mix up", up)
		held(what+" inject", inject)
		if norm == nil {
			t.Errorf("%s: the norm went with the matrices", what)
		}
	}
	fm := &head.FinalMixer
	hc("final mixer", &fm.InputMixDown, &fm.InputMixUp, &fm.BlockInject, fm.HCNorm)
	for i := range w.Layers {
		l, ql := &w.Layers[i], head.Layers[i]
		if len(l.Experts) != nExperts[i] {
			t.Errorf("layer %d: %d experts after the release, %d before", i, len(l.Experts), nExperts[i])
		}
		for e := range l.Experts {
			held(fmt.Sprintf("layer %d expert %d gate", i, e), &l.Experts[e].Gate)
			held(fmt.Sprintf("layer %d expert %d up", i, e), &l.Experts[e].Up)
			held(fmt.Sprintf("layer %d expert %d down", i, e), &l.Experts[e].Down)
		}
		held(fmt.Sprintf("layer %d router", i), &l.Router)
		held(fmt.Sprintf("layer %d shared gate", i), &l.SharedExpert.Gate)
		held(fmt.Sprintf("layer %d shared up", i), &l.SharedExpert.Up)
		held(fmt.Sprintf("layer %d shared down", i), &l.SharedExpert.Down)
		held(fmt.Sprintf("layer %d shared expert gate", i), &l.SharedGate)
		hc(fmt.Sprintf("layer %d attention mixer", i), &ql.AttnHC.InputMixDown, &ql.AttnHC.InputMixUp, &ql.AttnHC.BlockInject, ql.AttnHC.HCNorm)
		hc(fmt.Sprintf("layer %d MLP mixer", i), &ql.MLPHC.InputMixDown, &ql.MLPHC.InputMixUp, &ql.MLPHC.BlockInject, ql.MLPHC.HCNorm)
		if ql.Indexer != nil {
			held(fmt.Sprintf("layer %d indexer", i), &ql.Indexer.IndexQKProj)
		}
		if p := ql.PLE; p != nil {
			held(fmt.Sprintf("layer %d PLE key", i), &p.KeyProj)
			held(fmt.Sprintf("layer %d PLE value", i), &p.ValueProj)
			if p.NormKey == nil || p.Conv1D == nil || len(p.NgramTable) == 0 && len(p.DiskShards) == 0 {
				t.Errorf("layer %d: the PLE norms, convolution or n-gram table went with the projections", i)
			}
		}
	}
	if w.Embed.Rows() != embed || w.LMHead.Rows() != lm {
		t.Errorf("embedding %d -> %d rows, head %d -> %d: both should stay", embed, w.Embed.Rows(), lm, w.LMHead.Rows())
	}

	ch, g := m.Generate(context.Background(), []int{1, 2, 3}, 4, decoder.SamplingParams{})
	for range ch {
		t.Error("a token came out of a released model's CPU forward")
	}
	if err := g.Err(); !errors.Is(err, hostrelease.ErrReleased) {
		t.Fatalf("generation error %v, want ErrReleased", err)
	}
}

// TestLine names what happened either way.
func TestLine(t *testing.T) {
	if l := hostrelease.Line(3<<30, ""); !strings.Contains(l, "3.0 GiB dropped") {
		t.Errorf("released: %q", l)
	}
	if l := hostrelease.Line(0, "layer 2 has experts"); l != "host layer weights kept: layer 2 has experts" {
		t.Errorf("kept: %q", l)
	}
}
