package decoder

import (
	"context"
	"fmt"
	"io"
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/program"
	"github.com/townsendmerino/goinfer/internal/testgate"
)

// recurrentSnapSlotsBackend is recurrentSnapBackend with slots KV slots and a batched step of up to hi sequences (none below 2).
type recurrentSnapSlotsBackend struct {
	Backend
	rf        *recurrentSnapFake
	yf        *yieldingSnapFake
	slots, hi int
	name      string
	yieldAt   int // > 0: the resident's prefill gives the resident up once at this position (yieldingSnapFake)
}

// yieldingSnapFake is a recurrentSnapFake whose prefill can stop between passes (PrefillYielder): it gives the resident up once, at
// yieldAt, as a real one does when its context's yield reports a waiter, and records whether its context carried a yield at all.
type yieldingSnapFake struct {
	*recurrentSnapFake
	yieldAt        int
	yielded, asked int
}

func (f *yieldingSnapFake) PrefillYields() bool { return true }

// ResidentSubsystems is the wrapper's own, so its PrefillLast is the one a prefill reaches (the embedded fake's would offer the fake's).
func (f *yieldingSnapFake) ResidentSubsystems() ResidentSubsystems { return selfSubsystems(f) }

func (f *yieldingSnapFake) PrefillLast(ctx context.Context, embs [][]float32, startPos int) ([]float32, error) {
	if PrefillYieldOf(ctx) != nil {
		f.asked++
	}
	if f.yielded == 0 && startPos < f.yieldAt && f.yieldAt < startPos+len(embs) {
		f.yielded++
		if _, err := f.recurrentSnapFake.PrefillLast(ctx, embs[:f.yieldAt-startPos], startPos); err != nil {
			return nil, err
		}
		return nil, &PrefillPartial{Next: f.yieldAt, Err: ErrPrefillYielded}
	}
	return f.recurrentSnapFake.PrefillLast(ctx, embs, startPos)
}

// Name is the fake's own, under which the test registers the table that says it keeps a recurrent state a slot.
func (b *recurrentSnapSlotsBackend) Name() string { return b.name }

func (b *recurrentSnapSlotsBackend) BuildResident(m *Model) (ResidentForward, bool, error) {
	_, _, _, _, _, _, vocab := m.Dims()
	f := newMC3Fake(vocab, b.slots)
	f.hi = b.hi
	b.rf = &recurrentSnapFake{snapFake: &snapFake{mc3Fake: f, markAlign: b35Align}, carries: true}
	if b.yieldAt > 0 {
		b.yf = &yieldingSnapFake{recurrentSnapFake: b.rf, yieldAt: b.yieldAt}
		return b.yf, true, nil
	}
	return b.rf, true, nil
}
func (b *recurrentSnapSlotsBackend) Close() error { return nil }

// A prefix snapshot under the concurrent resident (mc3Prefill) is taken where prefillResident takes it: at KVScope.Keep rounded down to a
// pass, during the prefill, so the next turn, which parts from this prompt there, restores it and its reply equals a cold run's. Before,
// the concurrent path planned no mark and a recurrent model took no snapshot at all, so every next turn prefilled its whole history.
// Two arms: a resident that batches decode (the prompt prefills whole, the mark splits it), and one taken by turns under
// GOINFER_RESIDENT_INTERLEAVE (the prompt prefills in 256-row chunks, and the chunk that reaches the mark ends there). A third takes
// turns on a resident whose prefill gives the resident up between passes (PrefillYielder): a chunk runs to the mark, and when it
// yields part way (as at a waiter) the prefill resumes where it stopped.
func TestB35_concurrentResidentSnapshotsAtTheMark(t *testing.T) {
	for _, arm := range []struct {
		name       string
		hi         int    // the fake's widest batched step: 1 is none, so the resident takes turns
		interleave string // GOINFER_RESIDENT_INTERLEAVE
		yieldAt    int
	}{{"batched", 8, "", 0}, {"interleaved", 1, "1", 0}, {"interleaved, yielding", 1, "1", 512}} {
		t.Run(arm.name, func(t *testing.T) {
			name := fmt.Sprintf("fake-b35-mc3-%d", mc3FakeBackends.Add(1))
			be := &recurrentSnapSlotsBackend{slots: 2, hi: arm.hi, name: name, yieldAt: arm.yieldAt}
			knobs := Knobs{"GOINFER_RESIDENT_INTERLEAVE": arm.interleave}
			RegisterBackend(name, func() (Backend, error) {
				cpu, err := NewBackend("cpu")
				if err != nil {
					return nil, err
				}
				be.Backend = cpu
				return be, nil
			})
			// The fake keeps a recurrent state a slot, as CUDA does: the CUDA table under the fake's name says so (Host.RecurrentSlotsOK).
			residentBackendTables[name] = program.CUDA
			t.Cleanup(func() { delete(residentBackendTables, name) })
			m, err := Load("../testdata/qwen35-tiny", Options{Backend: name, KVHostBytes: 1 << 40, ResidentPrefillChunk: 256, Knobs: &knobs})
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { _ = m.Close() })
			testgate.SetForTest(t, &kvSnapMinPrompt, 256)
			testgate.SetForTest(t, &stderrKV, io.Discard)
			if n := m.EnableResidentConcurrency(2); n != 2 || m.batcher.Share != (arm.interleave == "1") {
				t.Fatalf("EnableResidentConcurrency(2) = %d, interleaved %v; want 2 generations, interleaved %v", n, n == 2 && m.batcher.Share, arm.interleave == "1")
			}
			rf := be.rf
			_, _, _, _, _, _, vocab := m.Dims()
			a, keep := b35Turn1(vocab)
			if _, reused := b35Run(t, m, a, keep); reused != 0 || rf.taken != 1 {
				t.Fatalf("turn 1: reused %d, %d snapshots taken; want a cold prefill and one snapshot at the mark", reused, rf.taken)
			}
			switch passes := m.ResidentBatchStats().PrefillPasses; {
			case arm.yieldAt > 0:
				// After the yield the chunks go on, each still able to yield: the rest is not one section a newcomer waits out.
				if be.yf.yielded != 1 || be.yf.asked < 2 {
					t.Errorf("turn 1: the prefill yielded %d times, %d calls carried a yield; want one yield, and the chunk after it carrying one too", be.yf.yielded, be.yf.asked)
				}
			case arm.interleave == "1" && passes < 4:
				t.Errorf("turn 1 took %d prefill passes under the interleaver: it was not chunked", passes)
			}
			b := append(slices.Clone(a[:keep]), snapToks(80, 12, vocab)...)
			got, reused := b35Run(t, m, b, len(b)-4)
			if reused != 1152 || rf.restored != 1 {
				t.Fatalf("turn 2: reused %d with %d restores, want the snapshot's 1152 rows restored", reused, rf.restored)
			}
			if want := b35Cold(t, b); !slices.Equal(got, want) {
				t.Fatalf("turn 2 after the restore %v, a cold run %v", got, want)
			}
		})
	}
}
