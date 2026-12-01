package decoder

import (
	"context"

	"github.com/townsendmerino/goinfer/internal/runtime/specdecode"
)

type vlSpecKey struct{}

// GenerateQwenVLDeepstackSpans is Model.GenerateQwenVLDeepstackSpans drafting with s when the turn prefills on the resident and
// its backend shifts rope positions; otherwise (a logit processor, logprobs, no recurrent-safe verify, a CPU prefill) it is the Model's.
func (s *BlockSpec) GenerateQwenVLDeepstackSpans(ctx context.Context, ids []int, spans []ImageSpan, features func() ([]float32, [][]float32, error), gridTHW [][3]int, merge, imageToken, maxTokens int, sp SamplingParams) (<-chan int, *Generation) {
	return s.m.GenerateQwenVLDeepstackSpans(context.WithValue(ctx, vlSpecKey{}, s), ids, spans, features, gridTHW, merge, imageToken, maxTokens, sp)
}

type ropeShifter interface{ SetRopeShift(delta int) error }

// vlSpecOf is the drafting of an image turn on m by ctx's BlockSpec, nil when there is none or sp or the resident rule it out.
func vlSpecOf(m *Model, ctx context.Context, sp SamplingParams) *specdecode.PrefillDraft {
	s, _ := ctx.Value(vlSpecKey{}).(*BlockSpec)
	if s == nil || s.m != m || sp.LogitProcessor != nil || sp.Logprobs || sp.Temperature <= 0 && sp.HistoryDependent() {
		return nil
	}
	width := s.verifyWidth(BlockSpecOptions{})
	fold := s.recurrentFold(width)
	_, shifts := m.resRuntime().(ropeShifter)
	if _, logits := fold.(specdecode.LogitsVerifier); !shifts || !m.specRollbackSafeVia(fold, width) || sp.Temperature > 0 && !logits {
		return nil
	}
	opt := BlockSpecOptions{StopIDs: sp.StopIDs}
	if sp.Temperature > 0 {
		opt.sampler = ngramSamplerAdapter{NewSampler(sp)}
	}
	return &specdecode.PrefillDraft{Env: s.specEnv(ctx, width, fold, opt, nil), Taps: s.taps, Held: func() []int { return m.resHost().TakeDrafterHeld(s, s.held) }}
}

// vlSpecDecode is residentVLDecode's decode drafting with d, the rows past the prompt verified at their m-RoPE positions (shifted by
// delta). It reports whether it committed what the KV holds, as it does when the decode ends cleanly.
func vlSpecDecode(ctx context.Context, m *Model, d *specdecode.PrefillDraft, out chan<- int, g *Generation, ids []int, spans []ImageSpan, logits []float32, maxTokens, delta int) bool {
	s, shift := ctx.Value(vlSpecKey{}).(*BlockSpec), m.resRuntime().(ropeShifter)
	defer m.enterExactAttention()()
	defer func() { _ = shift.SetRopeShift(0) }()
	if g.err = shift.SetRopeShift(delta); g.err != nil {
		return false
	}
	g.Spec = &SpecStats{}
	env := d.Env
	env.MaxTokens, env.Emit, env.OnRound = maxTokens, specdecode.EmitOn(ctx, out), g.Spec.BlockRound
	gen, rounds, pos, completed, err := specdecode.RunBlockSpecFrom(env, ids, logits)
	g.Spec.BlockDone(rounds, len(gen))
	switch {
	case err != nil:
		g.err = err
	case !completed:
		g.err = ctx.Err()
	default:
		g.err = s.commitSpec(env, ids, gen, pos, false, residentImageBlocksOf(spans), d.Synced)
	}
	return completed && g.err == nil
}
