//go:build cuda && goinfer_testhooks

package cuda

import (
	"context"
	"math"
	"os"
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/decoder"
)

// qwen4SnapRunner is what TestQwen4Snapshot_restoreContinuesAsCold drives: the whole model on one device or a layer split, through the
// same prefill, decode and snapshot calls the decoder makes.
type qwen4SnapRunner struct {
	prefill  func(context.Context, [][]float32, int) ([]float32, error)
	forward  func([]float32, int) ([]float32, error)
	snapshot func(slot, end int) (decoder.ResidentKVSnapshot, error)
	restore  func(snap decoder.ResidentKVSnapshot, slot, start, end int) error
}

// TestQwen4Snapshot_restoreContinuesAsCold holds a Qwen4-MoE prefix snapshot to what a cold prefill gives, on one device and on a layer
// split built on one device. Conversation A is prefilled to q (a whole number of blocks past the indexer budget), snapshotted there and
// continued; a restore of the snapshot then continues with A's next turn, whose suffix differs. Two restores:
//   - into the slot A still holds, after A decoded past q (the slot's rows below q are A's own, so only the state is written): the n-gram
//     conv rings, the indexer's tails and the DeltaNet state have moved on and must be put back;
//   - after two other conversations prefilled and decoded in the one slot: the token history, the compressed indexer keys and all of the
//     above belong to the last of them.
//
// Each must give the prompt's last logits and 12 greedy decode rows bit for bit as a cold prefill of A's next turn cut at q, which takes
// the same passes. A restore whose rings and tails are zeros (the plant) must not.
func TestQwen4Snapshot_restoreContinuesAsCold(t *testing.T) {
	requireCUDADevice(t)
	const src = "../../decoder/testdata/qwen4_moe-tiny"
	if _, err := os.Stat(src + "/model.safetensors"); err != nil {
		t.Skipf("no qwen4_moe fixture at %s: %v", src, err)
	}
	dir := t.TempDir()
	if err := qwen4RelayoutMicroCUDA(src, dir); err != nil {
		t.Fatal(err)
	}
	host, err := decoder.Load(dir, decoder.Options{Backend: "cpu", Quant: "int4"})
	if err != nil {
		t.Fatal(err)
	}
	defer host.Close()
	vocab := host.Config().VocabSize
	toks := func(n, seed int) []int {
		out := make([]int, n)
		for i := range out {
			out[i] = (i*131 + seed*977 + (i/7)*13 + 5) % (vocab - 1)
		}
		return out
	}
	const q = 192
	a := toks(q, 1)
	a1 := append(slices.Clone(a), toks(40, 2)...)
	a2 := append(slices.Clone(a), toks(48, 3)...)
	others := [][]int{toks(130, 4), toks(24, 5)}

	run := func(t *testing.T, x qwen4SnapRunner, plant bool) {
		ctx := context.Background()
		emb := func(ids []int) [][]float32 {
			out := make([][]float32, len(ids))
			for i, id := range ids {
				out[i] = host.EmbedResidentForTest(id)
			}
			return out
		}
		// generate prefills ids[from:] at from and decodes n greedy tokens, returning the prompt's last logits and every decoded row.
		generate := func(ids []int, from, n int) [][]float32 {
			l, err := x.prefill(ctx, emb(ids[from:]), from)
			if err != nil {
				t.Fatalf("prefill of %d tokens at %d: %v", len(ids)-from, from, err)
			}
			rows := [][]float32{slices.Clone(l)}
			for j := range n {
				if l, err = x.forward(host.EmbedResidentForTest(argmaxF32(rows[len(rows)-1])), len(ids)+j); err != nil {
					t.Fatalf("decode %d: %v", j, err)
				}
				rows = append(rows, slices.Clone(l))
			}
			return rows
		}
		const steps = 12
		generate(a2[:q], 0, 0)
		want := generate(a2, q, steps)

		takeA := func() decoder.ResidentKVSnapshot {
			generate(a, 0, 0)
			snap, err := x.snapshot(0, q)
			if err != nil {
				t.Fatalf("SnapshotKV(0, %d): %v", q, err)
			}
			if plant {
				parts := []decoder.ResidentKVSnapshot{snap}
				if sp, ok := snap.(*splitKVSnapshot); ok {
					parts = sp.parts
				}
				for _, p := range parts {
					for _, d := range p.(*cudaKVSnapshot).q4.layers {
						clear(d.ring) // PLANT: the n-gram rings and indexer tails not put back
						clear(d.tail)
					}
				}
			}
			generate(a1, q, 8)
			return snap
		}
		same := func(name string, got [][]float32) bool {
			for i := range want {
				if !slices.EqualFunc(want[i], got[i], func(a, b float32) bool { return math.Float32bits(a) == math.Float32bits(b) }) {
					t.Logf("%s: row %d (0 is the prompt's last) differs from the cold prefill's", name, i)
					return false
				}
			}
			return true
		}
		for _, c := range []struct {
			name   string
			others bool
		}{{"into A's own slot", false}, {"after two other conversations", true}} {
			snap := takeA()
			start := q
			if c.others {
				for _, o := range others {
					generate(o, 0, 6)
				}
				start = 0
			}
			err := x.restore(snap, 0, start, q)
			var got [][]float32
			if err == nil {
				got = generate(a2, q, steps)
			}
			snap.Release()
			switch {
			case plant && err == nil && same(c.name, got):
				t.Errorf("PLANT %s: a restore without the n-gram rings and indexer tails continued as the cold prefill does, so the comparison cannot see them", c.name)
			case !plant && err != nil:
				t.Errorf("%s: restore: %v", c.name, err)
			case !plant && !same(c.name, got):
				t.Errorf("%s: the continuation after a restore differs from a cold prefill of the same prompt", c.name)
			}
		}
	}

	runners := func(t *testing.T, each func(t *testing.T, x qwen4SnapRunner)) {
		t.Run("one device", func(t *testing.T) {
			s := &buildState{m: host}
			r, err := s.build(false, nil)
			_ = s.kq.Close()
			if err != nil {
				t.Fatal(err)
			}
			defer r.Close()
			each(t, qwen4SnapRunner{r.PrefillLast, r.Forward, r.SnapshotKV, r.RestoreKVTail})
		})
		t.Run("split 4,4", func(t *testing.T) {
			sr := &splitResident{}
			defer sr.Close()
			for i, p := range []layerPart{{lo: 0, hi: 4}, {lo: 4, hi: 8, head: true}} {
				s := &buildState{m: host, part: p}
				r, err := s.build(false, nil)
				_ = s.kq.Close()
				if err != nil {
					t.Fatalf("range %d: %v", i, err)
				}
				sr.parts = append(sr.parts, r)
			}
			kv := splitKVSub{s: sr}
			each(t, qwen4SnapRunner{sr.PrefillLast, sr.Forward, kv.SnapshotKV, kv.RestoreKVTail})
		})
	}
	runners(t, func(t *testing.T, x qwen4SnapRunner) { run(t, x, false) })
	t.Run("plant", func(t *testing.T) {
		runners(t, func(t *testing.T, x qwen4SnapRunner) { run(t, x, true) })
	})
}
