package decoder

import (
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
	slots, hi int
	name      string
}

// Name is the fake's own, under which the test registers the table that says it keeps a recurrent state a slot.
func (b *recurrentSnapSlotsBackend) Name() string { return b.name }

func (b *recurrentSnapSlotsBackend) BuildResident(m *Model) (ResidentForward, bool, error) {
	_, _, _, _, _, _, vocab := m.Dims()
	f := newMC3Fake(vocab, b.slots)
	f.hi = b.hi
	b.rf = &recurrentSnapFake{snapFake: &snapFake{mc3Fake: f, markAlign: b35Align}, carries: true}
	return b.rf, true, nil
}
func (b *recurrentSnapSlotsBackend) Close() error { return nil }

// A prefix snapshot under the concurrent resident (mc3Prefill) is taken where prefillResident takes it: at KVScope.Keep rounded down to a
// pass, during the prefill, so the next turn, which parts from this prompt there, restores it and its reply equals a cold run's. Before,
// the concurrent path planned no mark and a recurrent model took no snapshot at all, so every next turn prefilled its whole history.
// Two arms: a resident that batches decode (the prompt prefills whole, the mark splits it), and one taken by turns under
// GOINFER_RESIDENT_INTERLEAVE (the prompt prefills in 256-row chunks, and the chunk that reaches the mark ends there).
func TestB35_concurrentResidentSnapshotsAtTheMark(t *testing.T) {
	for _, arm := range []struct {
		name       string
		hi         int    // the fake's widest batched step: 1 is none, so the resident takes turns
		interleave string // GOINFER_RESIDENT_INTERLEAVE
	}{{"batched", 8, ""}, {"interleaved", 1, "1"}} {
		t.Run(arm.name, func(t *testing.T) {
			name := fmt.Sprintf("fake-b35-mc3-%d", mc3FakeBackends.Add(1))
			be := &recurrentSnapSlotsBackend{slots: 2, hi: arm.hi, name: name}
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
			if passes := m.ResidentBatchStats().PrefillPasses; arm.interleave == "1" && passes < 4 {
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
