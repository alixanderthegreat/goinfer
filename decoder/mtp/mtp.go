// Package mtp offers a checkpoint's own NextN/MTP draft head to the block-drafting loop (decoder.BlockSpec) as its drafter.
package mtp

import (
	"errors"
	"fmt"

	"github.com/townsendmerino/aikit/v2/linalg"
	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/decoder/resident"
)

// Drafter offers a checkpoint's own NextN/MTP draft head (darch.Weights.MTP, or a Qwen4-MoE's darch.Architecture.Qwen4MTP, loaded when
// the load asks for it) to the
// block-drafting loop as a block drafter. A backend that recognizes it attaches the head and drafts autoregressively: each round
// chains Depth steps from the round's first token, each step pairing the previous hidden state with the embedding of the token
// it follows (darch.MTPWeights), and the target verifies them in one batched pass of Depth+1 rows.
//
// The head reads the target's own final hidden state and, to build its K/V, the token at each position, so it takes the capture
// Taps names: the rows' input embeddings and the residual after the last layer. It has no fusion projection or trunk of its own
// to hand out (DrafterFC and DrafterLayer are empty), so a backend that does not recognize it refuses it at attach.
type Drafter struct {
	W     *darch.Weights
	Depth int // drafts per round
}

var _ resident.BlockDrafterWeights = (*Drafter)(nil)

// NewDrafter wraps w's MTP head for depth drafts per round. It refuses weights loaded without a head.
func NewDrafter(w *darch.Weights, depth int) (*Drafter, error) {
	if w == nil || w.MTP == nil && w.Arch.Qwen4MTP == nil {
		return nil, errors.New("mtp: the model was loaded without an MTP head (GOINFER_MTP)")
	}
	if depth < 1 {
		return nil, fmt.Errorf("mtp: an MTP depth of %d drafts nothing", depth)
	}
	return &Drafter{W: w, Depth: depth}, nil
}

// Taps is the capture the head reads: each row's input embedding, and the residual after the target's last layer.
func (d *Drafter) Taps() []int { return []int{resident.TapInput, d.W.Arch.NumLayers - 1} }

// Embed writes the target's embedding row for id to dst (the table row: the families with an MTP head scale no embedding).
func (d *Drafter) Embed(id int, dst []float32) { d.W.Embed.Row(id, dst) }

// DrafterGeometry is the head's block: one layer of the target's shape.
func (d *Drafter) DrafterGeometry() resident.DrafterGeometry {
	a := d.W.Arch
	return resident.DrafterGeometry{Layers: 1, Hidden: a.HiddenDim, NumHeads: a.NumHeads, NumKVHeads: a.NumKVHeads, HeadDim: a.HeadDim,
		Intermediate: a.IntermediateDim, NormEps: a.NormEps}
}

func (d *Drafter) DrafterFC() *linalg.WeightMat { return nil }
func (d *Drafter) DrafterHiddenNorm() []float32 { return nil }
func (d *Drafter) DrafterFinalNorm() []float32 {
	if d.W.MTP == nil {
		return nil // a Qwen4-MoE head ends in its mixer, with no norm
	}
	return d.W.MTP.HeadNorm
}
func (d *Drafter) DrafterLayer(int) resident.DrafterLayerWeights {
	return resident.DrafterLayerWeights{}
}
func (d *Drafter) MaskTokenID() int { return 0 } // read by the loop for the block's unfilled rows, which the head ignores
func (d *Drafter) BlockSize() int   { return d.Depth + 1 }
