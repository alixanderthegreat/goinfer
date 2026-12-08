package hostrelease_test

import (
	"context"
	"errors"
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

// TestLine names what happened either way.
func TestLine(t *testing.T) {
	if l := hostrelease.Line(3<<30, ""); !strings.Contains(l, "3.0 GiB dropped") {
		t.Errorf("released: %q", l)
	}
	if l := hostrelease.Line(0, "layer 2 has experts"); l != "host layer weights kept: layer 2 has experts" {
		t.Errorf("kept: %q", l)
	}
}
