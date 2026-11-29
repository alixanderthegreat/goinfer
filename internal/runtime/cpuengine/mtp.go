package cpuengine

import (
	"errors"
	"math"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
)

// MTPHead runs a checkpoint's NextN/MTP draft head (darch.Weights.MTP) on the CPU: the reference the GPU head is held to, and the
// offline measure of how often its drafts match the target.
//
// A step takes the token at position p+1 and the target's final-normed hidden state at position p, and predicts the token at p+2:
//
//	x = eh_proj(concat(ENorm·rms(embed(token)), HNorm·rms(h)))
//	x = block(x)                    // one full-attention decoder block of the target's shape, with its own K/V
//	h' = HeadNorm·rms(x)            // returned: the h a chained step takes
//	logits = lm_head(h')            // the target's own LM head
//
// The block runs as a one-layer model (darch.Weights.MTPModel): an Engine over weights that share the target's embedding and
// head, hold the MTP block as their only layer, forced to full attention, and take HeadNorm as their final norm, so it walks the
// target's own per-layer program for such a layer. The three norms multiply by their stored values (darch.MTPWeights).
type MTPHead struct {
	target *Engine
	head   Engine
	mtp    *darch.MTPWeights
	cache  *Cache
}

// NewMTPHead builds the draft head over target's loaded MTP block. capHint pre-sizes its K/V.
func NewMTPHead(target *Engine, capHint int) (*MTPHead, error) {
	one := target.W.MTPModel()
	if one == nil {
		return nil, errors.New("cpuengine: the model was loaded without an MTP head (GOINFER_MTP)")
	}
	h := MTPHead{target: target, head: *target, mtp: target.W.MTP}
	h.head.W, h.head.Prog, h.head.Pager, h.head.LayerPager = one, nil, nil, nil
	h.cache = NewCacheForArch(one.Arch, capHint, false, false, target.Knobs)
	h.cache.Knobs, h.cache.Scr = target.Knobs, NewDecodeScratch(one.Arch, target.Knobs)
	return &h, nil
}

// Pos is the number of steps the head's K/V holds.
func (h *MTPHead) Pos() int { return h.cache.Pos() }

// Project is a step's input row: eh_proj(concat(ENorm·rms(embed(token)), HNorm·rms(hidden))), what the block takes.
func (h *MTPHead) Project(token int, hidden []float32) []float32 {
	n := len(hidden)
	eps := h.head.Program().Head.Norm.Eps
	in := make([]float32, 2*n)
	rmsScaled(in[:n], h.target.EmbedN([]int{token}), h.mtp.ENorm, eps)
	rmsScaled(in[n:], hidden, h.mtp.HNorm, eps)
	return MatvecWM(h.target.Be, &h.mtp.EHProj, in)
}

// Step runs one draft step at the head's next position and returns its normed output (the next chained step's h) and logits.
// Both are fresh slices the caller keeps.
func (h *MTPHead) Step(token int, hidden []float32) (next, logits []float32, err error) {
	x, err := h.head.WalkToken(h.head.Program(), h.Project(token, hidden), -1, h.cache)
	if err != nil {
		return nil, nil, err
	}
	h.cache.Advance()

	next = make([]float32, len(hidden))
	ApplyNorm(h.head.Program().Head.Norm, next, x, h.head.W.FinalNorm, nil, len(hidden))
	logits = append([]float32(nil), h.head.LogitsFromNormed(next, h.cache)...)
	return next, logits, nil
}

// rmsScaled writes w·rms(x) to dst: x divided by its root mean square, times w elementwise, with no offset on w.
func rmsScaled(dst, x, w []float32, eps float64) {
	var ss float64
	for _, v := range x {
		ss += float64(v) * float64(v)
	}
	inv := float32(1 / math.Sqrt(ss/float64(len(x))+eps))
	for i, v := range x {
		dst[i] = v * inv * w[i]
	}
}
