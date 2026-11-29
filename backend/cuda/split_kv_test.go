//go:build cuda && goinfer_testhooks

package cuda

import (
	"context"
	"os"
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/decoder"
)

// TestSplitResident_snapshotsAndMarks checks what lets a recurrent model split over devices reuse a conversation: a prompt prefilled
// with a mark leaves the logits an unmarked prefill leaves, and the rest of the prompt continued from the snapshot taken at the mark,
// or from the recurrent checkpoint saved there, leaves them too, bit for bit. Needs a recurrent (Gated DeltaNet) model and two devices:
//
//	GOINFER_SPLIT_TEST_MODEL=qwen35.gguf [GOINFER_SPLIT_TEST_QUANT=int4] go test -tags 'cuda goinfer_testhooks' -run SplitResident_snap .
func TestSplitResident_snapshotsAndMarks(t *testing.T) {
	path := os.Getenv("GOINFER_SPLIT_TEST_MODEL")
	if path == "" {
		t.Skip("GOINFER_SPLIT_TEST_MODEL is not set")
	}
	if n, err := DeviceCount(); err != nil || n < 2 {
		t.Skipf("a split needs two CUDA devices: %d visible (%v)", n, err)
	}
	const chunk, n = 128, 600
	m, err := decoder.Load(path, decoder.Options{Backend: "cuda", Quant: os.Getenv("GOINFER_SPLIT_TEST_QUANT"), RequireBackend: true, DirectLoad: true,
		Knobs: &decoder.Knobs{"GOINFER_CUDA_SPLIT": "even", "GOINFER_PREFILL_CHUNK": "128"}})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	defer m.Close()
	s, ok := m.ResidentForwardForTest().(*splitResident)
	if !ok {
		t.Fatalf("GOINFER_CUDA_SPLIT=even didn't build a split resident (%T): %s", m.ResidentForwardForTest(), m.ResidentDecline())
	}
	if !s.recurrent() {
		t.Skip("the model has no recurrent layer: its split takes no marks")
	}
	sub := s.ResidentSubsystems()
	kv, pf := sub.KV, sub.Prefill
	if !kv.KVSnapshotterAvailable() || !kv.KVSnapshotRecurrent() || !pf.PrefillMarkedAvailable() {
		t.Fatal("the split offers no recurrent snapshots or marks")
	}
	if a := pf.PrefillMarkAlign(); a != chunk {
		t.Fatalf("mark alignment %d, want the %d-row pass", a, chunk)
	}

	_, _, _, _, _, _, vocab := m.Dims()
	emb := make([][]float32, n)
	for i := range emb {
		emb[i] = slices.Clone(m.EmbedResidentForTest((i*37 + 5) % vocab))
	}
	ctx := context.Background()
	prefill := func(rows [][]float32, start int) []float32 {
		t.Helper()
		lg, err := s.PrefillLast(ctx, rows, start)
		if err != nil {
			t.Fatalf("prefill at %d: %v", start, err)
		}
		return lg
	}

	s.Reset()
	want := prefill(emb, 0)

	const mark = 2 * chunk
	s.Reset()
	var snap decoder.ResidentKVSnapshot
	fired := 0
	got, err := s.PrefillLastMarked(ctx, emb, 0, mark, func(pos int) {
		fired++
		if pos != mark {
			t.Errorf("mark fired at %d, want %d", pos, mark)
		}
		var e error
		if snap, e = kv.SnapshotKV(0, pos); e != nil {
			t.Fatalf("snapshot at the mark: %v", e)
		}
		if e := kv.SaveRecurrentCheckpoint(); e != nil && kv.RecurrentCheckpointBytes() > 0 {
			t.Fatalf("checkpoint at the mark: %v", e)
		}
	})
	if err != nil {
		t.Fatalf("marked prefill: %v", err)
	}
	if fired != 1 {
		t.Fatalf("mark fired %d times", fired)
	}
	defer snap.Release()
	if !slices.Equal(got, want) {
		t.Error("the marked prefill's logits differ from an unmarked one's")
	}
	if !snap.Serves(mark) || snap.Serves(mark-chunk) {
		t.Errorf("a recurrent snapshot to %d serves exactly %d: Serves(%d)=%v Serves(%d)=%v", mark, mark, mark, snap.Serves(mark), mark-chunk, snap.Serves(mark-chunk))
	}
	t.Logf("snapshot of %d rows: %.1f MiB host", snap.Rows(), float64(snap.Bytes())/(1<<20))

	// The checkpoint saved at the mark, restored on the same slot: its attention rows below the mark are the prompt's, and those past it
	// are overwritten by the next prefill, as the decoder's checkpoint reuse relies on. A reset gives the checkpoint up, so this comes
	// before the next conversation.
	if kv.RecurrentCheckpointBytes() <= 0 {
		t.Error("the split kept no recurrent checkpoint")
	} else {
		if !kv.RecurrentCheckpointHeld(0) {
			t.Fatal("slot 0 holds no checkpoint after a save")
		}
		if err := kv.RestoreRecurrentCheckpoint(); err != nil {
			t.Fatalf("checkpoint restore: %v", err)
		}
		s.TruncateTo(mark)
		if !slices.Equal(prefill(emb[mark:], mark), want) {
			t.Error("the prompt continued from the recurrent checkpoint differs from a cold prefill")
		}
	}

	// A different conversation runs in between, then the snapshot is restored and the prompt continues from the mark.
	s.Reset()
	prefill(emb[300:], 0)
	if err := kv.RestoreKV(snap, 0, mark); err != nil {
		t.Fatalf("restore: %v", err)
	}
	if !slices.Equal(prefill(emb[mark:], mark), want) {
		t.Error("the prompt continued from the restored snapshot differs from a cold prefill")
	}
}
