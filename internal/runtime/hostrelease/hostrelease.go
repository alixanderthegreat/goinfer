// Package hostrelease drops a GPU-resident model's host copy of its per-layer weight matrices once the device holds them
// (goinfer #48). A direct load reads every tensor into the Go heap, and the resident build uploads its own device copy, so
// the host matrices are read afterwards only by the CPU forward: on a 27B q4k that is ~16 GB of heap kept for a fallback that
// would run at minutes per token. Released, a CPU forward is refused with ErrReleased instead of run.
//
// What stays: the token embedding (looked up on the host for every token), the LM head (the MTP head's attach and
// OutputEmbeddingRow read it), the MTP draft head, every norm and small vector, and the config. Opt-in per model
// (GOINFER_RESIDENT_RELEASE_HOST), since it trades the decoder's fallback for memory.
package hostrelease

import (
	"errors"
	"fmt"

	"github.com/townsendmerino/aikit/linalg"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/memprice"
)

// ErrReleased is what a CPU forward over a released model returns (wrapped with the reason): the per-layer matrices it
// would read are gone.
var ErrReleased = errors.New("the host copy of the layer weights was released after the resident build (GOINFER_RESIDENT_RELEASE_HOST); " +
	"this call needs the CPU forward")

// Refused wraps ErrReleased with why the host copy went.
func Refused(why string) error { return fmt.Errorf("%w: %s", ErrReleased, why) }

// Refusal is why Release declines w, or "" when it may drop: only dense and Qwen3.5/3.8-hybrid layers (gated MLP,
// attention, Gated DeltaNet, Qwen gated attention), the shapes the resident build and its tests cover. Routed experts and
// the other mixers keep their host copy. A compute-time adapter cannot be bound after a release: its shape check reads the
// projections.
func Refusal(w *darch.Weights) string {
	switch {
	case w == nil:
		return "no weights"
	case w.HostReleased != "":
		return "already released"
	}
	for i := range w.Layers {
		l := &w.Layers[i]
		switch {
		case len(l.Experts) > 0 || l.Router.Rows() > 0 || l.SharedExpert.Gate.Rows() > 0:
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
// DeltaNet's dense gate inputs) and the K-quant provenance map whose keys pin the int8 copies, records the dense footprint
// memprice reports from then on, and marks w released with why. It returns the bytes dropped, or 0 and the refusal when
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
	w.KQuant = nil
	w.ReleasedDenseBytes = before
	w.HostReleased = why
	return dropped, ""
}

// Line is the load's log line for Release's result.
func Line(dropped int64, refusal string) string {
	if refusal != "" {
		return "host layer weights kept: " + refusal
	}
	return fmt.Sprintf("host layer weights released: %.1f GiB dropped; a CPU forward is refused from here on", float64(dropped)/(1<<30))
}
