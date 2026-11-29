package decoder

import (
	"fmt"
	"io"
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/decoder/resident"
	"github.com/townsendmerino/goinfer/internal/testgate"
)

// A recurrent turn that goes on from its own conversation's snapshot finds the snapshot's rows still in its slot: the restore writes only
// the state and the rows past what the slot holds (ResidentKVTailRestorer), not the whole prefix back. A slot that another conversation
// took over in between gets the whole restore.

// tailSnapFake is recurrentSnapFake with RestoreKVTail. A tail restore keeps the slot's rows below start and writes the snapshot's from
// there; one asked for rows the slot does not hold as the snapshot's is recorded as wrong, and its reply goes wrong with it, since the
// fake keeps whatever the slot had.
type tailSnapFake struct {
	*recurrentSnapFake
	tails []int // each RestoreKVTail's start
	wrong int   // tail restores whose kept rows were not the snapshot's
}

func (f *tailSnapFake) ResidentSubsystems() ResidentSubsystems { return selfSubsystems(f) }

var _ resident.KVTailRestorer = (*tailSnapFake)(nil)

func (f *tailSnapFake) RestoreKVTail(h ResidentKVSnapshot, slot, start, end int) error {
	s := h.(*snapFakeSnap)
	f.enter()
	held := f.hist[slot]
	if len(held) < start || !slices.Equal(held[:start], s.hist[:start]) {
		f.wrong++
	}
	kept := slices.Clone(held[:min(start, len(held))])
	f.leave()
	if err := f.recurrentSnapFake.RestoreKV(h, slot, end); err != nil {
		return err
	}
	f.enter()
	f.hist[slot] = append(kept, f.hist[slot][len(kept):]...)
	f.leave()
	f.tails = append(f.tails, start)
	return nil
}

type tailSnapBackend struct {
	Backend
	rf *tailSnapFake
}

func (b *tailSnapBackend) BuildResident(m *Model) (ResidentForward, bool, error) {
	_, _, _, _, _, _, vocab := m.Dims()
	b.rf = &tailSnapFake{recurrentSnapFake: &recurrentSnapFake{snapFake: &snapFake{mc3Fake: newMC3Fake(vocab, 1), markAlign: b35Align}, carries: true}}
	return b.rf, true, nil
}
func (b *tailSnapBackend) Close() error { return nil }

func loadTailSnapFake(t *testing.T) (*Model, *tailSnapFake) {
	t.Helper()
	be := &tailSnapBackend{}
	name := fmt.Sprintf("fake-tail-%d", mc3FakeBackends.Add(1))
	RegisterBackend(name, func() (Backend, error) {
		cpu, err := NewBackend("cpu")
		if err != nil {
			return nil, err
		}
		be.Backend = cpu
		return be, nil
	})
	m, err := Load("../testdata/qwen35-tiny", Options{Backend: name, KVHostBytes: 1 << 40})
	if err != nil {
		t.Fatalf("load ../testdata/qwen35-tiny: %v", err)
	}
	t.Cleanup(func() { _ = m.Close() })
	testgate.SetForTest(t, &kvSnapMinPrompt, 256)
	testgate.SetForTest[io.Writer](t, &stderrKV, io.Discard)
	return m, be.rf
}

func TestKVSnapTail_ownConversationKeepsItsRows(t *testing.T) {
	m, rf := loadTailSnapFake(t)
	_, _, _, _, _, _, vocab := m.Dims()
	a, keep := b35Turn1(vocab)
	b35Run(t, m, a, keep) // its snapshot at 1,152
	b := append(slices.Clone(a[:keep]), snapToks(80, 12, vocab)...)
	got, reused := b35Run(t, m, b, len(b)-4)
	if reused != 1152 || !slices.Equal(rf.tails, []int{1152}) || rf.restored != 1 {
		t.Fatalf("turn 2: reused %d, tail restores from %v (%d restores); want the 1152-row snapshot restored with all its rows kept", reused, rf.tails, rf.restored)
	}
	if rf.wrong != 0 {
		t.Fatalf("%d tail restores kept rows that were not the snapshot's", rf.wrong)
	}
	if want := b35Cold(t, b); !slices.Equal(got, want) {
		t.Fatalf("turn 2 after the tail restore %v, a cold run %v", got, want)
	}
}

func TestKVSnapTail_aSlotTakenOverRestoresWhole(t *testing.T) {
	m, rf := loadTailSnapFake(t)
	_, _, _, _, _, _, vocab := m.Dims()
	a, keep := b35Turn1(vocab)
	b35Run(t, m, a, keep)
	b35Run(t, m, snapToks(700, 19, vocab), 0) // another conversation overwrites the one slot
	b := append(slices.Clone(a[:keep]), snapToks(80, 12, vocab)...)
	got, reused := b35Run(t, m, b, len(b)-4)
	if reused != 1152 || len(rf.tails) != 0 || rf.restored != 1 {
		t.Fatalf("turn 2 after another conversation: reused %d, tail restores from %v (%d restores); want the whole snapshot restored", reused, rf.tails, rf.restored)
	}
	if want := b35Cold(t, b); !slices.Equal(got, want) {
		t.Fatalf("turn 2 after the whole restore %v, a cold run %v", got, want)
	}
}
