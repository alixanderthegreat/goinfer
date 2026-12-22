//go:build cuda

package cuda

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/decoder"
)

// TestSplitRangeErr: a range's failure reaches the decoder with the ends it acts on (the KV pool stopping a borrower, the context
// ending), so the turn ends instead of being retried on the per-token path, and never with the range's PrefillPartial, whose Next
// counts that range's rows alone. Before, the split wrapped with %v and the decoder saw none of them.
func TestSplitRangeErr(t *testing.T) {
	stopped := &decoder.PrefillPartial{Next: 9216, Err: fmt.Errorf("cuda: KV slot 0 was stopped: %w", decoder.ErrKVPoolFull)}
	for _, c := range []struct {
		name string
		err  error
		end  error
	}{
		{"pool stopped the slot", stopped, decoder.ErrKVPoolFull},
		{"context ended", fmt.Errorf("pass: %w", context.Canceled), context.Canceled},
		{"deadline", context.DeadlineExceeded, context.DeadlineExceeded},
		{"out of memory", &decoder.PrefillPartial{Next: 1024, Err: errors.New("cuda prefill: out of device memory")}, nil},
	} {
		t.Run(c.name, func(t *testing.T) {
			got := splitRangeErr(c.err, "layer split: range %d (layers %d-%d) prefill", 1, 19, 39)
			if want := "layer split: range 1 (layers 19-39) prefill: " + c.err.Error(); got.Error() != want {
				t.Errorf("text %q, want %q", got, want)
			}
			if c.end != nil && !errors.Is(got, c.end) {
				t.Errorf("%v does not unwrap to %v", got, c.end)
			}
			for _, end := range []error{decoder.ErrKVPoolFull, context.Canceled, context.DeadlineExceeded} {
				if end != c.end && errors.Is(got, end) {
					t.Errorf("%v unwraps to %v", got, end)
				}
			}
			if _, ok := errors.AsType[*decoder.PrefillPartial](got); ok {
				t.Errorf("%v passes the range's PrefillPartial on", got)
			}
			if !strings.HasPrefix(got.Error(), "layer split: ") {
				t.Errorf("text %q", got)
			}
		})
	}
}
