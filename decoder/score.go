package decoder

import (
	"context"
	"fmt"

	"github.com/townsendmerino/goinfer/internal/runtime/cpuengine"
)

// Score runs prompt through the model once and calls fn with the next-token logits at each position from `from` on:
// position p's logits predict prompt[p+1]. It is what measuring a model against a reference needs (cmd/kl, #31). The
// prompt runs as PromptHiddenAll runs it (the resident whole-sequence path, else the CPU's batched forward); the LM head
// is then applied on the host to blocks of rows, with the weights as loaded: prefill numerics, not a decode's. logits is
// valid only during fn; fn's error stops the scoring and is returned. A host with no LM head is an error before running.
func (m *Model) Score(ctx context.Context, prompt []int, from int, fn func(pos int, logits []float32) error) error {
	parent := ctx
	ctx, done, err := m.enterCall(ctx)
	if err != nil {
		return err
	}
	defer done()
	return m.closeErr(parent, score(ctx, m, prompt, from, fn))
}

// scoreHeadRows rows go through the head at once: it is read once per block (per row, a 248k-row head made a 255-position
// chunk take over a minute), and the block's logits stay ~32 MB.
const scoreHeadRows = 32

func score(ctx context.Context, m *Model, prompt []int, from int, fn func(pos int, logits []float32) error) error {
	head := &m.w.LMHead
	if m.w.Arch.TiedLMHead || head.Rows() == 0 {
		head = &m.w.Embed
	}
	switch {
	case from < 0 || from >= len(prompt):
		return fmt.Errorf("decoder.Score: from %d outside the prompt of %d tokens", from, len(prompt))
	case fn == nil:
		return fmt.Errorf("decoder.Score: no callback")
	case head.Rows() == 0:
		return fmt.Errorf("decoder.Score: the host holds no LM head to apply")
	}
	rows, err := m.promptHiddenAll(ctx, prompt)
	if err != nil {
		return err
	}
	e, cache := m.cpuEngine(), m.cpuCache(m.NewCache(1))
	hidden, vocab, block := m.w.Arch.HiddenDim, head.Rows(), min(scoreHeadRows, len(rows)-from)
	in, out := make([]float32, block*hidden), make([]float32, block*vocab)
	for lo := from; lo < len(rows); lo += block {
		if err := ctx.Err(); err != nil {
			return err
		}
		n := min(block, len(rows)-lo)
		for i := range n {
			copy(in[i*hidden:], rows[lo+i])
		}
		cpuengine.LogitsFromNormedN(&e, head, in[:n*hidden], n, out[:n*vocab], cache)
		for i := range n {
			if err := fn(lo+i, out[i*vocab:(i+1)*vocab]); err != nil {
				return err
			}
		}
	}
	return nil
}
