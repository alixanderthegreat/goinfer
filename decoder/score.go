package decoder

import (
	"context"
	"fmt"
)

// Score runs prompt through the model once and calls fn with the next-token logits at every position from `from` to the
// end: position p's logits are the model's prediction of prompt[p+1] (the last position predicts the token after the
// prompt). It is what measuring a model against a reference needs (KL divergence, perplexity: cmd/kl, #31), where
// generation gives only the last position's logits.
//
// The prompt runs as PromptHiddenAll runs it: on the resident backend's whole-sequence path when it has one, else the
// CPU's batched forward. The LM head (with the family's softcap and logit scale) is then applied on the host, to each
// scored row, with the weights as loaded, so a quantized load is scored with its quantized head. The rows are therefore
// the prefill path's numerics, not a token-by-token decode's.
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
	cache := m.cpuCache(m.NewCache(1)) // scratch for the head: its logits buffer is reused row to row
	for p := from; p < len(rows); p++ {
		if err := ctx.Err(); err != nil {
			return err
		}
		if err := fn(p, e.LogitsFromNormed(rows[p], cache)); err != nil {
			return err
		}
	}
	return nil
}
