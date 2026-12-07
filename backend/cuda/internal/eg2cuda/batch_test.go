//go:build cuda

package eg2cuda

import (
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/embeddinggemma2"
)

var _ embeddinggemma2.BatchAccelerator = (*Accel)(nil)

// TestTiny_batchMatchesSingle: one ForwardBatch over inputs of mixed lengths gives each input, in order, the last
// hidden state Forward gives it alone: those the window covers within the device's float tolerance, the one past the
// window (run on the CPU, as Forward runs it) exactly. The same input twice in a batch gives the same rows twice.
func TestTiny_batchMatchesSingle(t *testing.T) {
	m, err := embeddinggemma2.Load("../../../../testdata/embeddinggemma2-tiny")
	if err != nil {
		t.Skipf("no tiny fixture: %v", err)
	}
	requireDevice(t)
	acc, err := New(m, testPTX(t))
	if err != nil {
		t.Fatalf("the cuda accelerator: %v", err)
	}
	defer acc.Close()
	vocab := m.Config().VocabSize
	var batch [][]int
	for k, T := range []int{3, 1, 4, 9, 2, 4, 1, 3} {
		ids := make([]int, T)
		for i := range ids {
			ids[i] = (i*37 + k*11 + 5) % vocab
		}
		batch = append(batch, ids)
	}
	batch = append(batch, batch[2]) // a repeat of the 4-row input
	got, err := acc.ForwardBatch(batch)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != len(batch) {
		t.Fatalf("%d outputs for %d inputs", len(got), len(batch))
	}
	E := m.Config().EmbeddingDim
	for i, ids := range batch {
		want, _, err := acc.Forward(ids, false)
		if err != nil {
			t.Fatal(err)
		}
		if len(got[i]) != len(ids)*E {
			t.Errorf("input %d: %d values, want %d rows of %d", i, len(got[i]), len(ids), E)
			continue
		}
		if !acc.OnDevice(len(ids)) {
			if !slices.Equal(got[i], want) {
				t.Errorf("input %d (%d rows, past the window): not the CPU forward's rows", i, len(ids))
			}
			continue
		}
		for r := range ids {
			if c := eg2Cos(got[i][r*E:(r+1)*E], want[r*E:(r+1)*E]); c < 0.99999 {
				t.Errorf("input %d (%d rows), row %d: cosine %.7f with the input alone", i, len(ids), r, c)
			}
		}
	}
	if c := eg2Cos(got[2], got[len(got)-1]); c < 0.999999 {
		t.Errorf("the same input twice in one batch: cosine %.7f", c)
	}
	// A batch of one is Forward.
	one, err := acc.ForwardBatch(batch[:1])
	if err != nil || len(one) != 1 {
		t.Fatalf("a batch of one: %d outputs, %v", len(one), err)
	}
	want, _, _ := acc.Forward(batch[0], false)
	if c := eg2Cos(one[0], want); c < 0.99999 {
		t.Errorf("a batch of one: cosine %.7f with Forward", c)
	}
	// Bad input is an error, not a panic: no inputs, an empty input, an id outside the vocabulary.
	for name, b := range map[string][][]int{"no inputs": nil, "an empty input": {{1, 2}, {}}, "an id past the vocabulary": {{1, vocab}}} {
		if _, err := acc.ForwardBatch(b); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
}
