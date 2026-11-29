//go:build cuda

package cuda

import (
	"context"
	"errors"
	"fmt"

	"github.com/townsendmerino/goinfer/decoder"
)

// A split's prefix snapshots, recurrent checkpoint and marked prefill: each range holds its own layers' K/V and recurrent state, so
// each is the same operation on every range, and a snapshot is one per range taken together. A recurrent model needs all three to
// reuse a conversation at all: its state serves a restore only at the position it was saved at, so a next turn that does not repeat
// the reply this turn generated (a thinking template's, whose reasoning the client does not send back) continues only from a
// snapshot or checkpoint taken inside the prompt.

// splitKVSub is the split's decoder.ResidentKVSubsystem: one slot, as before, with snapshots and the recurrent checkpoint fanned out to
// every range.
type splitKVSub struct {
	decoder.NoopResidentKV
	s *splitResident
}

// splitKVSnapshot is one prefix's snapshot from every range, in range order.
type splitKVSnapshot struct {
	s     *splitResident
	parts []decoder.ResidentKVSnapshot
}

func (x *splitKVSnapshot) Rows() int { return x.parts[0].Rows() }

func (x *splitKVSnapshot) Bytes() int64 {
	var n int64
	for _, p := range x.parts {
		n += p.Bytes()
	}
	return n
}

// Serves reports whether every range's snapshot serves a restore to end.
func (x *splitKVSnapshot) Serves(end int) bool {
	for _, p := range x.parts {
		if !p.Serves(end) {
			return false
		}
	}
	return true
}

func (x *splitKVSnapshot) Release() {
	for _, p := range x.parts {
		p.Release()
	}
}

func (k splitKVSub) KVSnapshotterAvailable() bool { return true }

// SnapshotKV takes every range's snapshot to end; a range that refuses releases the others' and returns its refusal.
func (k splitKVSub) SnapshotKV(slot, end int) (decoder.ResidentKVSnapshot, error) {
	x := &splitKVSnapshot{s: k.s}
	for i, p := range k.s.parts {
		snap, err := p.SnapshotKV(slot, end)
		if err != nil {
			x.Release()
			if d, ok := errors.AsType[*decoder.KVCopyDecline](err); ok {
				return nil, &decoder.KVCopyDecline{Reason: fmt.Sprintf("layer split: range %d: %s", i, d.Reason)}
			}
			return nil, fmt.Errorf("layer split: range %d: %w", i, err)
		}
		x.parts = append(x.parts, snap)
	}
	return x, nil
}

// RestoreKV restores every range's rows. Every range's snapshot is checked first, so a refusal before the first write is a
// *KVCopyDecline that leaves the slot as it was. A range that fails after an earlier one has written leaves the ranges at different
// positions, which no decline may claim: its error is a plain one, and the decoder starts the prompt over.
func (k splitKVSub) RestoreKV(h decoder.ResidentKVSnapshot, slot, end int) error {
	return k.RestoreKVTail(h, slot, 0, end)
}

// RestoreKVTail is RestoreKV for a slot that holds the snapshot's rows [0, start) already: each range keeps its own (cudaResident.RestoreKVTail).
func (k splitKVSub) RestoreKVTail(h decoder.ResidentKVSnapshot, slot, start, end int) error {
	x, ok := h.(*splitKVSnapshot)
	switch {
	case !ok || x == nil || x.s != k.s || len(x.parts) != len(k.s.parts):
		return errors.New("layer split: RestoreKV of a snapshot another resident took")
	case !x.Serves(end):
		return &decoder.KVCopyDecline{Reason: fmt.Sprintf("layer split: the snapshot's %d rows cannot serve a restore to %d", x.Rows(), end)}
	}
	for i, p := range k.s.parts {
		if err := p.RestoreKVTail(x.parts[i], slot, start, end); err != nil {
			if _, decline := errors.AsType[*decoder.KVCopyDecline](err); decline && i == 0 {
				return &decoder.KVCopyDecline{Reason: "layer split: range 0: " + err.Error()}
			}
			return fmt.Errorf("layer split: range %d restore: %v", i, err)
		}
	}
	return nil
}

// KVSnapshotBytes is every range's bytes, 0 when any range would decline.
func (k splitKVSub) KVSnapshotBytes(end int) int64 {
	var n int64
	for _, p := range k.s.parts {
		b := p.KVSnapshotBytes(end)
		if b <= 0 {
			return 0
		}
		n += b
	}
	return n
}

// KVSnapshotRollback is the most any range needs.
func (k splitKVSub) KVSnapshotRollback() int {
	r := 0
	for _, p := range k.s.parts {
		r = max(r, p.KVSnapshotRollback())
	}
	return r
}

func (k splitKVSub) KVSnapshotRecurrent() bool { return k.s.recurrent() }

// RecurrentCheckpointBytes is every recurrent range's checkpoint bytes, 0 when any of them kept none.
func (k splitKVSub) RecurrentCheckpointBytes() int64 {
	var n int64
	err := k.s.eachRecurrent(func(p *cudaResident) error {
		b := p.RecurrentCheckpointBytes()
		if b <= 0 {
			return errNoCheckpoint
		}
		n += b
		return nil
	})
	if err != nil {
		return 0
	}
	return n
}

func (k splitKVSub) SaveRecurrentCheckpoint() error {
	return k.s.eachRecurrent(func(p *cudaResident) error { return p.SaveRecurrentCheckpoint() })
}

func (k splitKVSub) RestoreRecurrentCheckpoint() error {
	return k.s.eachRecurrent(func(p *cudaResident) error { return p.RestoreRecurrentCheckpoint() })
}

// RecurrentCheckpointHeld reports whether every recurrent range holds slot's checkpoint.
func (k splitKVSub) RecurrentCheckpointHeld(slot int) bool {
	held := false
	_ = k.s.eachRecurrent(func(p *cudaResident) error {
		held = p.RecurrentCheckpointHeld(slot)
		if !held {
			return errNoCheckpoint
		}
		return nil
	})
	return held
}

// prefillMarkAlign is the split's mark alignment: the widest range's pass, so a mark at startPos plus a multiple of it is at a pass
// boundary of every range whose pass divides it.
func (s *splitResident) prefillMarkAlign() int {
	a := 0
	for _, p := range s.parts {
		a = max(a, p.PrefillMarkAlign())
	}
	return a
}

// PrefillLastMarked is PrefillLast that calls at(mark) once every range has written rows [startPos, mark) and none has gone past:
// the prompt runs through the split in two prefills, [startPos, mark) and [mark, end). A mark not inside the prompt, or not at a pass
// boundary of every range, calls nothing.
//
// Two prefills leave what one leaves only where a row's result does not depend on where its pass starts, which holds for the exact
// kernels a recurrent model always takes (TestB35SplitPrefill). A model on the fast kernels has no marks here: its snapshots are taken at
// the end of the prompt, as before.
func (s *splitResident) PrefillLastMarked(ctx context.Context, embeddings [][]float32, startPos, mark int, at func(pos int)) ([]float32, error) {
	cut := mark - startPos
	if cut <= 0 || cut >= len(embeddings) || at == nil || !s.recurrent() {
		return s.PrefillLast(ctx, embeddings, startPos)
	}
	for _, p := range s.parts {
		if a := p.PrefillMarkAlign(); a <= 0 || cut%a != 0 {
			return s.PrefillLast(ctx, embeddings, startPos)
		}
	}
	if _, err := s.PrefillLast(ctx, embeddings[:cut], startPos); err != nil {
		return nil, err
	}
	at(mark)
	logits, err := s.PrefillLast(ctx, embeddings[cut:], mark)
	if err != nil && errors.Is(err, errPrefillDeclined) {
		// the first prefill committed rows: a sequential redo of the whole prompt would advance the recurrence twice
		return nil, fmt.Errorf("layer split: prefill after the mark at %d: %v", mark, err)
	}
	return logits, err
}
