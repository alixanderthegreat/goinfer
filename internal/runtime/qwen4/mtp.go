package qwen4

import (
	"errors"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
)

// NewMTPState allocates the state of a Qwen4-MoE MTP head (darch.Qwen4MTPWeights): the scratch a forward step uses and the
// K/V and indexer state of its one full-attention block.
func NewMTPState(a *darch.Architecture) *State {
	s := newScratch(a)
	s.Layers = []layerState{{idxTail: make([]float32, a.Qwen4.IndexerCompressRatio*a.Qwen4.IndexerHeadDim)}}
	return s
}

// RunMTP runs one step of the MTP head over s (from NewMTPState) at position pos: token id, which sits at pos, paired with the
// target's hc-wide residual hPrev ([HCCount*HiddenDim], after its last layer and before the final mixer) at pos-1. It writes the
// head's collapsed row ([HiddenDim], ready for the LM head with no further norm) to dst, which drafts the token at pos+1, and its
// hc-wide residual, the next chained step's hPrev, to hOut when hOut is not nil.
//
// This is llama.cpp's qwen4exp graph_mtp: the head's own K/V holds one entry per step, so a step at pos follows steps at every
// earlier position.
func RunMTP(dst, hOut []float32, id, pos int, hPrev []float32, w *darch.Weights, s *State) error {
	a := w.Arch
	m := a.Qwen4MTP
	if m == nil {
		return errors.New("qwen4: the model was loaded without its MTP head (GOINFER_MTP)")
	}
	hd, hcCount := a.HiddenDim, a.Qwen4.HCCount
	hcDim := hcCount * hd
	if len(hPrev) != hcDim || (hOut != nil && len(hOut) != hcDim) || len(dst) != hd {
		return errors.New("qwen4: MTP step buffers are not the model's widths")
	}

	// Every stream's input: FCEmbed·norm(e), the same for all, plus FCHidden·norm(h_s), the stream's own.
	w.Embed.Row(id, s.mixed)
	groupedRMSNormAddOne(s.subOut, s.mixed, m.ENorm, 1, hd, a.NormEps)
	m.FCEmbed.MatmulBTInto(&s.ws, s.subOut, s.pleVal, 1)
	groupedRMSNormAddOne(s.hcNorm, hPrev, m.HNorm, hcCount, hd, a.NormEps)
	m.FCHidden.MatmulBTInto(&s.ws, s.hcNorm, s.hyper, hcCount)
	for st := range hcCount {
		row := s.hyper[st*hd : (st+1)*hd]
		for j, v := range s.pleVal {
			row[j] += v
		}
	}

	runBlock(a.NumLayers, pos, TextRope(pos), a, &m.Block, &m.Layer, &s.Layers[0], s)
	if hOut != nil {
		copy(hOut, s.hyper)
	}
	applyGatedResidual(&s.ws, dst, nil, s.hyper, s.hcNorm, s.hcDown, s.hcUp, &m.HeadMixer, hcCount, hd, a.NormEps)
	s.Pos = pos + 1
	return nil
}

// FinalResidual is the hc-wide residual ([HCCount*HiddenDim]) the last RunLayer left in s: after the target's last layer and
// before its final mixer, the hPrev an MTP step takes for that position. The slice is s's own; copy it to keep it.
func (s *State) FinalResidual() []float32 { return s.hyper }
