package decoder

import (
	"context"
	"fmt"
	"slices"
	"testing"
)

// The "lose" plant's slot refuses a pass that starts past the rows it holds, as a resident whose own per-sequence state a restore did not
// put back refuses one: the restore reported success, and the prefill that continues from it fails.

func (f *snapFake) refusesAt(pos int) error {
	if f.plant == "lose" && pos > len(f.hist[f.bound]) {
		return fmt.Errorf("snapFake: a pass at position %d after a history of %d", pos, len(f.hist[f.bound]))
	}
	return nil
}

func (f *snapFake) PrefillLast(ctx context.Context, embs [][]float32, startPos int) ([]float32, error) {
	if err := f.refusesAt(startPos); err != nil {
		return nil, err
	}
	return f.mc3Fake.PrefillLast(ctx, embs, startPos)
}

func (f *snapFake) Forward(emb []float32, pos int) ([]float32, error) {
	if err := f.refusesAt(pos); err != nil {
		return nil, err
	}
	return f.mc3Fake.Forward(emb, pos)
}

func (f *snapFake) ForwardN(embs [][]float32, startPos int) ([][]float32, error) {
	if err := f.refusesAt(startPos); err != nil {
		return nil, err
	}
	return f.mc3Fake.ForwardN(embs, startPos)
}

func (f *snapFake) ForwardSample(emb []float32, pos int, temperature float64, seed, draw uint64) (int, error) {
	if err := f.refusesAt(pos); err != nil {
		return 0, err
	}
	return f.mc3Fake.ForwardSample(emb, pos, temperature, seed, draw)
}

// TestKVSnapshot_failedContinuationPrefillsCold: a restore the resident cannot continue from (the "lose" plant) must not end the turn
// with an error and no tokens. The prefill runs again from position 0, B's reply is the one computed with no snapshot at all, the
// generation reports no reuse, and the snapshot is dropped, so the turn after it does not restore it again.
func TestKVSnapshot_failedContinuationPrefillsCold(t *testing.T) {
	run := func(budget int64, plant string) ([]int, *Generation, *Model, *snapFake) {
		m, f := loadWithSnapFake(t, budget, plant, 0)
		_, _, _, _, _, _, vocab := m.Dims()
		s := newSnapSession(vocab)
		snapRun(t, m, "", s.a)
		snapRun(t, m, "", s.j)
		reply, gen := snapRun(t, m, "", s.b)
		return reply, gen, m, f
	}
	want, _, _, _ := run(0, "")
	got, g, m, f := run(1<<30, "lose")
	if f.restored != 1 {
		t.Fatalf("%d restores (taken %d); VOID: the failing restore is not set up", f.restored, f.taken)
	}
	if !slices.Equal(got, want) {
		t.Errorf("B's reply after a restore it could not continue from %v, computed with no snapshot %v", got, want)
	}
	if g.PrefillReused != 0 || g.KVSnapRestored != 0 {
		t.Errorf("the cold prefill reports %d rows reused, %d restored; want 0 and 0", g.PrefillReused, g.KVSnapRestored)
	}
	st, _ := m.KVSnapshotStats()
	for _, x := range st.Snapshots {
		if x.Restores > 0 {
			t.Errorf("the snapshot the turn could not continue from is still held: %+v", x)
		}
	}
}
