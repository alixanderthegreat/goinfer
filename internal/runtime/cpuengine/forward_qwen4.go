package cpuengine

import (
	"fmt"
	"slices"

	"github.com/townsendmerino/aikit/linalg"
	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/hybridattn"
	"github.com/townsendmerino/goinfer/internal/runtime/program"
	"github.com/townsendmerino/goinfer/internal/runtime/qwen4"
)

// qwen4MatVec is the walker's matrix-vector product for the qwen4 kernels: the decode stream's Matmul.
func (m *Engine) qwen4MatVec(scr *DecodeScratch) qwen4.MatVec {
	return func(w *linalg.WeightMat, x, dst []float32) { MatmulInto(scr.WS, m.Be, w, x, dst, 1) }
}

// walkOther runs an operation the per-token walker's switch leaves to it: qwen4_moe's hyper-connection, n-gram and QSA
// steps; any other kind is not implemented on the CPU.
func (m *Engine) walkOther(o *op, h []float32, scr *DecodeScratch, cache *Cache, lw *darch.LayerWeights, l, pos, pleID int) error {
	switch o.Kind {
	case program.OpHyper:
		m.qwen4Hyper(o, h, scr, cache, lw, l)
	case program.OpNgram:
		return m.qwen4Ngram(o, scr, cache, lw, l, pleID)
	case program.OpQSA:
		copy(m.reg(o.Out, h, scr), m.qsaAttentionWith(o, m.reg(o.In, h, scr), lw, cache, l, pos))
	default:
		return fmt.Errorf("decoder: layer %d: operation %v is not implemented on the CPU's per-token walker", l, o.Kind)
	}
	return nil
}

// qwen4Hyper runs an opHyper on one position over the scratch's streams (scr.Q4): the first layer expands h into them, a
// sublayer's input is their mix (with its injection weights kept), its output is injected back, and the last layer mixes them
// into h for the head. The sublayer capture records each injected output as that sublayer's contribution.
func (m *Engine) qwen4Hyper(o *op, h []float32, scr *DecodeScratch, cache *Cache, lw *darch.LayerWeights, l int) {
	a, s := m.W.Arch, &scr.Q4
	mv := m.qwen4MatVec(scr)
	switch o.HC.Mode {
	case program.HyperExpand:
		s.Reset(a.Qwen4.HCCount, a.HiddenDim, a.Qwen4.HCLowrank)
		s.Expand(h)
	case program.HyperIn:
		hc := &lw.Qwen4.AttnHC
		if o.HC.Slot == program.HyperMLP {
			hc = &lw.Qwen4.MLPHC
		}
		s.In(mv, hc, m.reg(o.Out, h, scr), o.HC.Eps)
	case program.HyperOut:
		sub := m.reg(o.In, h, scr)
		if cache.SubCapture {
			if o.HC.Slot == program.HyperMLP {
				cache.SubMLP[l] = append(cache.SubMLP[l][:0], sub...)
			} else {
				cache.SubAttn[l] = append(cache.SubAttn[l][:0], sub...)
			}
		}
		s.Out(sub)
	case program.HyperFinal:
		out := m.reg(o.Out, h, scr)
		s.In(mv, &m.W.Qwen4.Final, out, o.HC.Eps)
		if cache.Q4Cap != nil {
			cache.Q4Cap.Final = slices.Clone(out)
		}
	}
}

// qwen4Ngram runs an opNgram on one position: the n-gram block of token id added into the streams, on layer l's n-gram state.
// The PLE capture records what it added.
func (m *Engine) qwen4Ngram(o *op, scr *DecodeScratch, cache *Cache, lw *darch.LayerWeights, l, id int) error {
	if id < 0 {
		return fmt.Errorf("decoder: layer %d: qwen4_moe's n-gram block needs the token id behind the row", l)
	}
	s := scr.Q4.S
	var before []float32
	if cache.SubPLE != nil {
		before = slices.Clone(s)
	}
	if err := qwen4.Ngram(m.qwen4MatVec(scr), &o.Ngram, lw.Qwen4.PLE, &cache.Q4[l].Ngram, id, s, m.W.Arch.HiddenDim); err != nil {
		return fmt.Errorf("decoder: layer %d: %w", l, err)
	}
	if before != nil {
		d := make([]float32, len(s))
		for i := range d {
			d[i] = s[i] - before[i]
		}
		cache.SubPLE[l] = d
	}
	return nil
}

// qsaAttentionWith is an opQSA on one position, x → [hidden]: qwen3.5's gated attention ([query ‖ gate] q_proj, QK-norm,
// rotation, the K/V appended to the cache) attending only the positions layer l's indexer selects, then × sigmoid(gate) and
// o_proj.
func (m *Engine) qsaAttentionWith(o *op, x []float32, lw *darch.LayerWeights, cache *Cache, l, pos int) []float32 {
	a := m.W.Arch
	p, qp := a.Qwen4, &o.QSA
	nH, nKV, hd := a.NumHeads, a.NumKVHeads, a.HeadDim
	w := lw.QAttn
	qg := MatvecWM(m.Be, &w.QProj, x)
	q, gate := make([]float32, nH*hd), make([]float32, nH*hd)
	hybridattn.SplitQGate(qg, q, gate, nH, hd)
	k := MatvecWM(m.Be, &w.KProj, x)
	v := MatvecWM(m.Be, &w.VProj, x)
	applyQKNorm(qp.QKNorm, q, k, w.QNorm, w.KNorm, nH, nKV, hd)
	applyRope(&qp.Rope, q, k, nH, nKV, hd, pos, cache.MRopePos, cache.MRopeDelta)
	cache.Append(l, k, v)

	sel := qwen4.Index(m.qwen4MatVec(cache.Scr), qp, lw.Qwen4, &cache.Q4[l].Idx, x, p.IndexerHeads, p.IndexerHeadDim, pos)
	if cache.Q4Cap != nil {
		if cache.Q4Cap.Sel == nil {
			cache.Q4Cap.Sel = map[int]qwen4.Selection{}
		}
		cache.Q4Cap.Sel[l] = sel
	}
	keys, vals, stride := cache.LayerRows(l, nKV*hd)
	ctx := make([]float32, nH*hd)
	qwen4.Attend(q, keys, vals, ctx, sel.Positions(qp.Block, pos), nH, nKV, hd, stride, qp.Attn.Scale)
	hybridattn.QGateContext(ctx, gate)
	return MatvecWM(m.Be, &w.OProj, ctx)
}
