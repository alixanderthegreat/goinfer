package qwen4

import (
	"math"
	"slices"

	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
	"github.com/townsendmerino/goinfer/internal/runtime/normact"
	"github.com/townsendmerino/goinfer/internal/runtime/program"
	"github.com/townsendmerino/goinfer/internal/runtime/rope"
)

// IndexerState is one QSA layer's indexer state across positions: each complete block's compressed key (mean-pooled raw key
// rows, k-normed, rotated at the block's first position) and the raw key rows of the block still filling.
type IndexerState struct {
	Blocks []float32 // [complete blocks × head dim]
	Tail   []float32 // [rows of the unfinished block × head dim]
}

// Reset empties the state.
func (st *IndexerState) Reset() { st.Blocks, st.Tail = st.Blocks[:0], st.Tail[:0] }

// Selection is what the indexer chose for one query: the complete blocks (ascending) and, outside the budget, the query's own
// unfinished block, positions Tail..pos. Scores holds every complete block's score, in block order.
type Selection struct {
	Blocks []int
	Tail   int
	Scores []float32
}

// Index runs the QSA indexer (Qwen4MoeTextQSAIndexer, then select_compression_indices) for the query at pos from the
// attention input x ([hidden]), advancing st: the query heads q-normed and rotated at pos, this position's raw key appended
// to the unfinished block, a block that completes compressed and kept; then each complete block scored Σ relu(q·k)/√d over
// the heads and the top Budget/Block chosen. Only complete blocks are candidates, so a query that completes a block makes it
// an ordinary candidate (which can lose); the positions after the last complete block, the query included, are attended
// outside the budget. At or under the budget every complete block is chosen: dense causal attention.
func Index(mv MatVec, p *program.QSAParams, w *archparts.Qwen4LayerWeights, st *IndexerState, x []float32, heads, dim, pos int) Selection {
	qk := make([]float32, (heads+1)*dim)
	mv(&w.IndexQK, x, qk)
	q, k := qk[:heads*dim], qk[heads*dim:]
	normact.RMS(q, w.IndexQNorm, heads, dim, p.IdxNorm.Eps, p.IdxNorm.AddOne)
	rope.Apply(q, heads, dim, pos, p.Rope.InvFreq, p.Rope.Mscale)

	st.Tail = append(st.Tail, k...)
	if len(st.Tail) == p.Block*dim {
		key := make([]float32, dim)
		for r := range p.Block {
			for j := range dim {
				key[j] += st.Tail[r*dim+j]
			}
		}
		for j := range key {
			key[j] /= float32(p.Block)
		}
		normact.RMS(key, w.IndexKNorm, 1, dim, p.IdxNorm.Eps, p.IdxNorm.AddOne)
		rope.Apply(key, 1, dim, pos+1-p.Block, p.Rope.InvFreq, p.Rope.Mscale)
		st.Blocks = append(st.Blocks, key...)
		st.Tail = st.Tail[:0]
	}

	complete := len(st.Blocks) / dim
	sel := Selection{Tail: complete * p.Block, Scores: make([]float32, complete)}
	inv := float32(1 / math.Sqrt(float64(dim)))
	for b := range complete {
		kb := st.Blocks[b*dim : (b+1)*dim]
		var s float32
		for h := range heads {
			var dot float32
			for j, v := range q[h*dim : (h+1)*dim] {
				dot += v * kb[j]
			}
			s += max(dot, 0)
		}
		sel.Scores[b] = s * inv
	}
	sel.Blocks = TopBlocks(sel.Scores, p.Budget/p.Block)
	return sel
}

// TopBlocks is the indices of the k highest scores, ascending; every index when there are k or fewer. Equal scores keep the
// lower index first.
func TopBlocks(scores []float32, k int) []int {
	idx := make([]int, len(scores))
	for i := range idx {
		idx[i] = i
	}
	if len(idx) > k {
		slices.SortStableFunc(idx, func(a, b int) int {
			switch {
			case scores[a] > scores[b]:
				return -1
			case scores[a] < scores[b]:
				return 1
			}
			return 0
		})
		idx = idx[:k]
		slices.Sort(idx)
	}
	return idx
}

// Positions is the key positions a selection attends for the query at pos, ascending: each chosen block's Block positions,
// then the unfinished block's up to pos.
func (s *Selection) Positions(block, pos int) []int {
	out := make([]int, 0, len(s.Blocks)*block+pos+1-s.Tail)
	for _, b := range s.Blocks {
		for j := range block {
			out = append(out, b*block+j)
		}
	}
	for t := s.Tail; t <= pos; t++ {
		out = append(out, t)
	}
	return out
}

// Attend writes into ctx ([heads*hd]) the attention of q ([heads*hd]) over the stored keys and values at positions: keys
// and vals hold one row of stride floats per position, kvHeads heads of hd each, a query head reading KV head h/(heads/kvHeads).
// Dots and the softmax are float64, the value accumulation float32, as decoder's attendQuery computes them.
func Attend(q, keys, vals, ctx []float32, positions []int, heads, kvHeads, hd, stride int, scale float64) {
	group := heads / kvHeads
	scores := make([]float64, len(positions))
	clear(ctx)
	for h := range heads {
		kvh := h / group
		qh := q[h*hd : (h+1)*hd]
		mx := math.Inf(-1)
		for i, p := range positions {
			kr := keys[p*stride+kvh*hd : p*stride+kvh*hd+hd]
			var dot float64
			for d, v := range qh {
				dot += float64(v) * float64(kr[d])
			}
			scores[i] = dot * scale
			mx = max(mx, scores[i])
		}
		var sum float64
		for i := range scores {
			scores[i] = math.Exp(scores[i] - mx)
			sum += scores[i]
		}
		out := ctx[h*hd : (h+1)*hd]
		for i, p := range positions {
			wgt := float32(scores[i] / sum)
			vr := vals[p*stride+kvh*hd : p*stride+kvh*hd+hd]
			for d, v := range vr {
				out[d] += wgt * v
			}
		}
	}
}

// LayerState is a qwen4_moe layer's own state across positions beyond the Qwen3.5 hybrid's: a QSA layer's indexer and a PLE
// layer's n-gram context and window.
type LayerState struct {
	Idx   IndexerState
	Ngram NgramState
}

// Reset empties the state.
func (st *LayerState) Reset() {
	st.Idx.Reset()
	st.Ngram.Reset()
}

// Capture records what a parity test reads of one position beyond the generic captures: each QSA layer's selection and the
// final mixer's output, the LM head's input. A walker fills it only when the cache carries one.
type Capture struct {
	Sel   map[int]Selection
	Final []float32
}
