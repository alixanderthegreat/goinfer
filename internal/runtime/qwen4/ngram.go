package qwen4

import (
	"math"

	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
	"github.com/townsendmerino/goinfer/internal/runtime/normact"
	"github.com/townsendmerino/goinfer/internal/runtime/program"
)

// NgramState is one n-gram layer's state across positions: the previous Order-1 token ids (EOS before the first token), and
// the dilated conv's window of its last (ConvK-1)·Dil normed inputs (zeros before the first), as a ring.
type NgramState struct {
	ctx  []int
	win  []float32
	head int // the ring's oldest row
	rows int // the ring's row count, (ConvK-1)·Dil
}

// Reset empties the state: the context back to EOS and the window to zeros.
func (st *NgramState) Reset() {
	st.ctx = st.ctx[:0]
	clear(st.win)
	st.head = 0
}

// NgramIDs writes into ids ([Order-1 orders × PerOrder heads]) the table rows the token tok hashes to after the context ctx
// (the previous Order-1 tokens, oldest first): Qwen4MoeTextNGramEmbedding. The token k back counts as EOS when an EOS lies
// between it and tok (it or any later context token), which restarts the n-gram after an EOS; order n XORs the first n of
// tok, 1 back, 2 back, … each times its position's multiplier, and each head takes that modulo its prime plus its offset.
func NgramIDs(p *program.NgramParams, ctx []int, tok int, ids []int) {
	back := make([]int, p.Order) // back[k]: the token k positions back, after the EOS restart
	back[0] = tok
	eos := false
	for k := 1; k < p.Order; k++ {
		i := len(ctx) - k
		t := p.EOS
		if i >= 0 {
			t = ctx[i]
		}
		eos = eos || t == p.EOS
		if eos {
			t = p.EOS
		}
		back[k] = t
	}
	h := 0
	for n := 2; n <= p.Order; n++ {
		mixed := int64(back[0]) * p.Multipliers[0]
		for k := 1; k < n; k++ {
			mixed ^= int64(back[k]) * p.Multipliers[k]
		}
		for range p.PerOrder {
			ids[h] = int(mixed%int64(p.Sizes[h])) + p.Offsets[h]
			h++
		}
	}
}

// Ngram runs the n-gram block (Qwen4MoeTextPLELayer) for token tok on the streams s ([n*hidden]) and adds its output to them:
// the token's n-gram embedding from the table, a key per stream and one value projected from it, a signed-sqrt gate
// between each normed stream and its key, sigmoid-gated values, and a SiLU dilated depthwise conv over the normed gated
// values. st advances by one position.
func Ngram(mv MatVec, p *program.NgramParams, w *archparts.Qwen4PLEWeights, st *NgramState, tok int, s []float32, hidden int) error {
	wide := len(s)
	n := wide / hidden
	heads := (p.Order - 1) * p.PerOrder
	dim := w.Table.Dim()
	ids := make([]int, heads)
	NgramIDs(p, st.ctx, tok, ids)
	emb := make([]float32, heads*dim)
	for i, r := range ids {
		if err := w.Table.Row(r, emb[i*dim:(i+1)*dim]); err != nil {
			return err
		}
	}
	st.push(p, tok, wide)

	key, value, query := make([]float32, wide), make([]float32, hidden), make([]float32, wide)
	mv(&w.KeyProj, emb, key)
	mv(&w.ValueProj, emb, value)
	GroupRMS(key, key, w.NormKey, hidden, p.Eps)
	GroupRMS(query, s, w.NormQuery, hidden, p.Eps)
	gated := make([]float32, wide)
	scale := float32(math.Sqrt(float64(hidden)))
	for k := range n {
		var dot float32
		for j := range hidden {
			dot += key[k*hidden+j] * query[k*hidden+j]
		}
		g := dot / scale
		sg := float32(math.Sqrt(float64(max(abs(g), 1e-6))))
		switch {
		case g < 0:
			sg = -sg
		case g == 0:
			sg = 0
		}
		gate := sigmoid(sg)
		for j := range hidden {
			gated[k*hidden+j] = gate * value[j]
		}
	}
	normed := make([]float32, wide)
	GroupRMS(normed, gated, w.NormConv, hidden, p.Eps)
	// tap j reads the input (ConvK-1-j)·Dil positions back: the ring's row j·Dil, or this position for the last tap.
	for c := range wide {
		taps := w.Conv[c*p.ConvK : (c+1)*p.ConvK]
		acc := taps[p.ConvK-1] * normed[c]
		for j := range p.ConvK - 1 {
			acc += taps[j] * st.win[st.row(j*p.Dil)*wide+c]
		}
		s[c] += gated[c] + normact.SiLU(acc)
	}
	st.slide(normed)
	return nil
}

// push appends tok to the context, keeping the last Order-1, and sizes the window on first use.
func (st *NgramState) push(p *program.NgramParams, tok, wide int) {
	if keep := p.Order - 1; keep > 0 {
		if len(st.ctx) == keep {
			copy(st.ctx, st.ctx[1:])
			st.ctx = st.ctx[:keep-1]
		}
		st.ctx = append(st.ctx, tok)
	}
	if rows := (p.ConvK - 1) * p.Dil; st.rows != rows || len(st.win) != rows*wide {
		st.rows, st.win, st.head = rows, make([]float32, rows*wide), 0
	}
}

// row is the ring index of the window's i-th oldest row.
func (st *NgramState) row(i int) int { return (st.head + i) % st.rows }

// slide drops the window's oldest row for x.
func (st *NgramState) slide(x []float32) {
	if st.rows == 0 {
		return
	}
	copy(st.win[st.head*len(x):(st.head+1)*len(x)], x)
	st.head = (st.head + 1) % st.rows
}

func abs(x float32) float32 {
	if x < 0 {
		return -x
	}
	return x
}
