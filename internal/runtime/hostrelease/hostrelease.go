// Package hostrelease drops a GPU-resident model's host copy of its per-layer weight matrices once the device holds them.
// A direct load reads every tensor into the Go heap, and the resident build uploads its own device copy, so
// the host matrices are read afterwards only by the CPU forward: on a 27B q4k that is ~16 GB of heap kept for a fallback that
// would run at minutes per token. Released, a CPU forward is refused with ErrReleased instead of run.
//
// What stays: the token embedding (looked up on the host for every token), the LM head (the MTP head's attach and
// OutputEmbeddingRow read it), the MTP draft head, every norm and small vector, a Qwen4-MoE model's n-gram table (its rows are
// gathered on the host for every token), and the config. Opt-in per model (GOINFER_RESIDENT_RELEASE_HOST), since it trades the
// decoder's fallback for memory.
package hostrelease

import (
	"fmt"

	"github.com/townsendmerino/aikit/v2/linalg"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/memprice"
)

// ErrReleased is what a CPU forward over a released model returns (wrapped with the reason); it is darch.ErrHostReleased.
var ErrReleased = darch.ErrHostReleased

// Refusal is why Release declines w, or "" when it may drop: only dense and Qwen3.5/3.8-hybrid layers (gated MLP,
// attention, Gated DeltaNet, Qwen gated attention) and Qwen4-MoE, the shapes the resident build and its tests cover. Any other
// model's routed experts, and the other mixers, keep their host copy: their resident builds can page experts from the host. A
// compute-time adapter cannot be bound after a release: its shape check reads the projections.
func Refusal(w *darch.Weights) string {
	switch {
	case w == nil:
		return "no weights"
	case w.Released() != nil:
		return "already released"
	}
	q4 := w.Arch != nil && w.Arch.Qwen4Head != nil
	for i := range w.Layers {
		l := &w.Layers[i]
		switch {
		case !q4 && (len(l.Experts) > 0 || l.Router.Rows() > 0 || l.SharedExpert.Gate.Rows() > 0):
			return fmt.Sprintf("layer %d has experts", i)
		case l.ShortConv != nil || l.Mamba != nil || l.MLA != nil || l.KDA != nil || l.Gemma4MoE != nil || l.Inkling != nil:
			return fmt.Sprintf("layer %d's mixer is not covered", i)
		case l.PLEGate.Rows() > 0 || l.PLEProj.Rows() > 0:
			return fmt.Sprintf("layer %d has per-layer embeddings", i)
		}
	}
	return ""
}

// Release drops w's per-layer weight matrices (attention, MLP, Gated DeltaNet and Qwen attention projections, and the
// DeltaNet's dense gate inputs; on Qwen4-MoE also the experts, router and shared expert and the hyper-connection, indexer
// and n-gram projections, releaseQwen4) and the K-quant provenance map whose keys pin the int8 copies, records the dense
// footprint memprice reports from then on, and marks w released with why. It returns the bytes dropped, or 0 and the refusal when
// Refusal declines. The caller must hold the only CPU-forward route to w: the walkers refuse from here on.
func Release(w *darch.Weights, why string) (int64, string) {
	if r := Refusal(w); r != "" {
		return 0, r
	}
	before, _, _, _ := memprice.WeightBytesSplit(w, nil)
	var dropped int64
	drop := func(m *linalg.WeightMat) {
		dropped += memprice.WMBytes(m)
		*m = linalg.WeightMat{}
	}
	dropF := func(s *[]float32) {
		dropped += int64(len(*s)) * 4
		*s = nil
	}
	for i := range w.Layers {
		l := &w.Layers[i]
		for _, m := range []*linalg.WeightMat{&l.QProj, &l.KProj, &l.VProj, &l.OProj, &l.GProj, &l.GateProj, &l.UpProj, &l.DownProj} {
			drop(m)
		}
		if d := l.Delta; d != nil {
			drop(&d.InProjQKV)
			drop(&d.InProjZ)
			drop(&d.OutProj)
			dropF(&d.InProjB)
			dropF(&d.InProjA)
		}
		if q := l.QAttn; q != nil {
			drop(&q.QProj)
			drop(&q.KProj)
			drop(&q.VProj)
			drop(&q.OProj)
		}
	}
	if w.Arch != nil && w.Arch.Qwen4Head != nil {
		releaseQwen4(w, drop)
	}
	w.KQuant = nil
	w.MarkHostReleased(why, before)
	return dropped, ""
}

// releaseQwen4 drops a Qwen4-MoE model's matrices the generic walk does not reach. Each expert's matrices go but the expert
// slice keeps its length, which says the layer is a MoE layer. A PLE layer keeps its norms, convolution and n-gram table.
func releaseQwen4(w *darch.Weights, drop func(*linalg.WeightMat)) {
	head := w.Arch.Qwen4Head
	for _, m := range []*linalg.WeightMat{&head.FinalMixer.InputMixDown, &head.FinalMixer.InputMixUp, &head.FinalMixer.BlockInject} {
		drop(m)
	}
	for i := range w.Layers {
		l := &w.Layers[i]
		for e := range l.Experts {
			ex := &l.Experts[e]
			drop(&ex.Gate)
			drop(&ex.Up)
			drop(&ex.Down)
		}
		drop(&l.Router)
		drop(&l.SharedExpert.Gate)
		drop(&l.SharedExpert.Up)
		drop(&l.SharedExpert.Down)
		drop(&l.SharedGate)
		if i >= len(head.Layers) || head.Layers[i] == nil {
			continue
		}
		ql := head.Layers[i]
		for _, m := range []*linalg.WeightMat{&ql.AttnHC.InputMixDown, &ql.AttnHC.InputMixUp, &ql.AttnHC.BlockInject,
			&ql.MLPHC.InputMixDown, &ql.MLPHC.InputMixUp, &ql.MLPHC.BlockInject} {
			drop(m)
		}
		if ql.Indexer != nil {
			drop(&ql.Indexer.IndexQKProj)
		}
		if ql.PLE != nil {
			drop(&ql.PLE.KeyProj)
			drop(&ql.PLE.ValueProj)
		}
	}
}

// Line is the load's log line for Release's result.
func Line(dropped int64, refusal string) string {
	if refusal != "" {
		return "host layer weights kept: " + refusal
	}
	return fmt.Sprintf("host layer weights released: %.1f GiB dropped; a CPU forward is refused from here on", float64(dropped)/(1<<30))
}
