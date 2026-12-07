// Package qwen4 holds the per-token numerics qwen4_moe adds to the Qwen3.5 MoE hybrid: the multi-stream hyper-connection
// residual, the hashed n-gram embedding block, and Qwen Sparse Attention's indexer and its attention over the chosen
// positions. Every function works on one position over plain slices; the caller owns the weights' matmuls (passed as a
// MatVec) and the per-layer state. The reference is transformers' modeling_qwen4_moe.py.
package qwen4

import (
	"math"

	"github.com/townsendmerino/aikit/linalg"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
	"github.com/townsendmerino/goinfer/internal/runtime/normact"
)

// MatVec writes w·x into dst ([w.Rows()]).
type MatVec func(w *linalg.WeightMat, x, dst []float32)

// Streams is one position's hyper-connection state: the residual streams and the scratch their mixers use. The zero value is
// ready; Reset sizes it.
type Streams struct {
	S      []float32 // [n*hidden] the residual streams, stream-major
	Inject []float32 // [n] the injection weights the last In computed, which Out applies

	normed, low, mix []float32
}

// Reset sizes s for n streams of hidden and rank lowrank.
func (s *Streams) Reset(n, hidden, lowrank int) {
	s.S = sized(s.S, n*hidden)
	s.Inject = sized(s.Inject, n)
	s.normed, s.mix = sized(s.normed, n*hidden), sized(s.mix, n*hidden)
	s.low = sized(s.low, lowrank)
}

func sized(b []float32, n int) []float32 {
	if cap(b) < n {
		return make([]float32, n)
	}
	return b[:n]
}

// GroupRMS writes x normalized per hidden-wide group into dst, each group scaled by its slice of (1+w): transformers'
// Qwen4MoeTextRMSNorm with group_size hidden. dst may be x.
func GroupRMS(dst, x, w []float32, hidden int, eps float64) {
	for g := 0; g+hidden <= len(x); g += hidden {
		normact.RMSInto(dst[g:g+hidden], x[g:g+hidden], w[g:g+hidden], 1, hidden, eps, true)
	}
}

// Expand sets every stream to the embedding h.
func (s *Streams) Expand(h []float32) {
	for o := 0; o < len(s.S); o += len(h) {
		copy(s.S[o:o+len(h)], h)
	}
}

// In is a hyper-connection's input side (Qwen4MoeTextGatedResidual): the streams normed per group, a low-rank mix
// sigmoid(Up·silu(Down·normed / n)) weighting each stream, and their mean written into out ([hidden]). With hc.Inject set it
// also keeps the injection weights 2·sigmoid(Inject·normed / n) for Out.
func (s *Streams) In(mv MatVec, hc *archparts.Qwen4HC, out []float32, eps float64) {
	hidden := len(out)
	n := len(s.S) / hidden
	GroupRMS(s.normed, s.S, hc.Norm, hidden, eps)
	mv(&hc.Down, s.normed, s.low)
	for i, v := range s.low {
		s.low[i] = normact.SiLU(v / float32(n))
	}
	mv(&hc.Up, s.low, s.mix)
	for j := range out {
		var acc float32
		for k := range n {
			acc += sigmoid(s.mix[k*hidden+j]) * s.normed[k*hidden+j]
		}
		out[j] = acc / float32(n)
	}
	if hc.Inject.Rows() > 0 {
		mv(&hc.Inject, s.normed, s.Inject)
		for k, v := range s.Inject {
			s.Inject[k] = 2 * sigmoid(v/float32(n))
		}
	}
}

// Out adds the sublayer output sub ([hidden]) into every stream, scaled by that stream's injection weight from In.
func (s *Streams) Out(sub []float32) {
	hidden := len(sub)
	for k, w := range s.Inject {
		row := s.S[k*hidden : (k+1)*hidden]
		for j, v := range sub {
			row[j] += v * w
		}
	}
}

func sigmoid(x float32) float32 { return float32(1 / (1 + math.Exp(-float64(x)))) }
