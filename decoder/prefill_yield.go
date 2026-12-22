package decoder

import (
	"context"
	"errors"
	"time"
)

// prefillYieldShare bounds the decode time a yielding prefill gives between its steps (mc3PrefillChunks): about a pipelined pass of a
// long prompt on a two-device split (1,024 rows of a Qwen4-35B, near half a second), so a prefill and a decode beside it share the
// resident about evenly.
const prefillYieldShare = 500 * time.Millisecond

// ErrPrefillYielded is a PrefillPartial's Err when a batched prefill stopped at a pass boundary because another generation wanted the
// resident (WithPrefillYield): the positions before Next are written, and the caller resumes there once the waiter has had its turn.
var ErrPrefillYielded = errors.New("decoder: the prefill gave the resident up at a pass boundary")

type prefillYieldKey struct{}

// WithPrefillYield returns ctx carrying yield. A resident whose batched prefill can stop between passes (PrefillYielder) asks it before
// each pass after its first, and stops with a PrefillPartial wrapping ErrPrefillYielded when it reports true. A nil yield removes one.
func WithPrefillYield(ctx context.Context, yield func() bool) context.Context {
	return context.WithValue(ctx, prefillYieldKey{}, yield)
}

// PrefillYieldOf is the yield ctx carries, nil for none.
func PrefillYieldOf(ctx context.Context) func() bool {
	y, _ := ctx.Value(prefillYieldKey{}).(func() bool)
	return y
}

// PrefillYielder is a resident whose batched prefill (a passRows step) honors WithPrefillYield.
type PrefillYielder interface {
	PrefillYields() bool
}

// prefillYields reports whether r's batched prefill stops between passes when its context's yield asks.
func prefillYields(r ResidentForward) bool {
	y, ok := r.(PrefillYielder)
	return ok && y.PrefillYields()
}

// prefillYielded is where a prefill from from resumes after err, and whether err is a yield (ErrPrefillYielded) that wrote past from.
func prefillYielded(from int, err error) (int, bool) {
	p, ok := errors.AsType[*PrefillPartial](err)
	if !ok || !errors.Is(p.Err, ErrPrefillYielded) || p.Next <= from {
		return from, false
	}
	return p.Next, true
}
