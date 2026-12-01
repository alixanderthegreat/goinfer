package decoder

import (
	"context"
	"fmt"

	"github.com/townsendmerino/aikit/linalg"

	"github.com/townsendmerino/goinfer/internal/runtime/cpuengine"
)

// Score runs prompt through the model once and calls fn with the next-token logits at every position from `from` to the
// end: position p's logits are the model's prediction of prompt[p+1] (the last position predicts the token after the
// prompt). It is what measuring a model against a reference needs (KL divergence, perplexity: cmd/kl, #31), where
// generation gives only the last position's logits.
//
// The prompt runs as PromptHiddenAll runs it: on the resident backend's whole-sequence path when it has one, else the
// CPU's batched forward. The LM head (with the family's softcap and logit scale) is then applied on the host to the
// scored rows in blocks, one pass over the head per block, with the weights as loaded, so a quantized load is scored
// with its quantized head. The rows are therefore the prefill path's numerics, not a token-by-token decode's.
//
// logits is valid only during the call to fn (the buffer is reused); fn returning an error stops the scoring and Score
// returns that error. A model whose host holds no LM head (or tied embedding) to apply returns an error before running.
func (m *Model) Score(ctx context.Context, prompt []int, from int, fn func(pos int, logits []float32) error) error {
	parent := ctx
	ctx, done, err := m.enterCall(ctx)
	if err != nil {
		return err
	}
	defer done()
	return m.closeErr(parent, m.score(ctx, prompt, from, fn))
}

// scoreHeadRows is how many rows Score sends through the LM head at once: the head is read once per block, not once per
// row (a 248k-row head is gigabytes; per row, a 255-position chunk spent over a minute reading it), and the block's
// logits (rows x vocabulary f32, ~32 MB at 32 x 248k) stay modest.
const scoreHeadRows = 32

// score is Score without the lifecycle guard (lifecycle.go).
func (m *Model) score(ctx context.Context, prompt []int, from int, fn func(pos int, logits []float32) error) error {
	if from < 0 || from >= len(prompt) {
		return fmt.Errorf("decoder.Score: from %d outside the prompt of %d tokens", from, len(prompt))
	}
	if fn == nil {
		return fmt.Errorf("decoder.Score: no callback")
	}
	head := &m.w.LMHead
	if m.w.Arch.TiedLMHead || head.Rows() == 0 {
		head = &m.w.Embed
	}
	if head.Rows() == 0 {
		return fmt.Errorf("decoder.Score: the host holds no LM head to apply")
	}
	rows, err := m.promptHiddenAll(ctx, prompt)
	if err != nil {
		return err
	}
	e := m.cpuEngine()
	cache := m.cpuCache(m.NewCache(1)) // the head's matmul workspace
	hidden, vocab := m.w.Arch.HiddenDim, head.Rows()
	block := min(scoreHeadRows, len(rows)-from)
	in := make([]float32, block*hidden)
	out := make([]float32, block*vocab)
	for lo := from; lo < len(rows); lo += block {
		if err := ctx.Err(); err != nil {
			return err
		}
		n := min(block, len(rows)-lo)
		for i := range n {
			copy(in[i*hidden:(i+1)*hidden], rows[lo+i])
		}
		headN(&e, head, in[:n*hidden], n, out[:n*vocab], cache)
		for i := range n {
			if err := fn(lo+i, out[i*vocab:(i+1)*vocab]); err != nil {
				return err
			}
		}
	}
	return nil
}

// headN is cpuengine's LogitsFromNormed for n rows at once: h holds n final-normed rows and out receives their logits.
// One matmul over the block reads the head once instead of once per row. The softcap and logit scale are applied as
// LogitsFromNormed applies them; the batched matmul may reduce in another order than the matvec, so the logits are not
// bit-identical to n LogitsFromNormed calls (TestScore_matchesTokenByToken bounds the difference).
func headN(e *cpuengine.Engine, head *linalg.WeightMat, h []float32, n int, out []float32, cache *cpuengine.Cache) {
	hp := &e.Program().Head
	cpuengine.MatmulInto(cache.Scr.WS, e.Be, head, h, out, n)
	if hp.Softcap > 0 {
		cpuengine.SoftcapParallel(out, float32(hp.Softcap))
	}
	if hp.LogitScale != 0 && hp.LogitScale != 1 {
		inv := float32(1 / hp.LogitScale)
		for i := range out {
			out[i] *= inv
		}
	}
}
