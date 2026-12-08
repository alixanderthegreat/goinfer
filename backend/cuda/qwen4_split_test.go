//go:build cuda && goinfer_testhooks

package cuda

import (
	"context"
	"errors"
	"fmt"
	"math"
	"os"
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/mem"
)

// TestQwen4Split_matchesWhole holds a Qwen4-MoE layer split to the whole model bit for bit. Each range is the single-device
// resident restricted to its layers, and the state that crosses a boundary is the four hyper-connection streams and the token id
// (downloadHandoff, uploadStreams), copied through host memory as f32, so nothing may differ. Both tiny fixtures run at int4 with
// their own routing and block selection, every split built on one device beside the whole model, from the same host load.
//
// The splits move the n-gram block's layer (the model's layer 1) from the first range to a later one, put a range with no QSA layer
// before one with all of them, and cut three ways. On each: 128 decoded tokens carrying the end-of-sequence id three times (the
// n-gram history restarts on every range alike), then after Reset a 50-token prefill through ForwardNoLogits and 30 decoded tokens,
// then after Reset a replay of the opening 16 tokens and 8 greedy steps through ForwardArgmax. Every logit row is compared by its
// bits. The batched prefill must decline before any range writes, so the decoder's sequential fallback starts clean.
//
// The ranges' prices are checked too: each range leases no more weights than its fit check priced (layerPart.priced), and the
// ranges' weights add up to the whole model's (no layer, mixer or head counted twice or lost).
func TestQwen4Split_matchesWhole(t *testing.T) {
	requireCUDADevice(t)
	for _, fx := range []struct {
		name   string
		eos    int
		micro  bool
		splits [][]int
	}{
		{"qwen4-moe-tiny", 2, false, [][]int{{1, 3}, {2, 2}, {3, 1}, {1, 2, 1}}},
		{"qwen4_moe-tiny", 255, true, [][]int{{1, 7}, {2, 6}, {4, 4}, {6, 2}, {3, 3, 2}}},
	} {
		t.Run(fx.name, func(t *testing.T) {
			src := "../../decoder/testdata/" + fx.name
			if _, err := os.Stat(src + "/model.safetensors"); err != nil {
				t.Skipf("no qwen4_moe fixture at %s: %v", src, err)
			}
			dir := t.TempDir()
			var err error
			if fx.micro {
				err = qwen4RelayoutMicroCUDA(src, dir)
			} else {
				err = os.CopyFS(dir, os.DirFS(src))
			}
			if err != nil {
				t.Fatal(err)
			}
			host, err := qwen4LoadHost(dir)
			if err != nil {
				t.Fatal(err)
			}
			defer host.Close()
			qwen4SplitMatchesWhole(t, host, fx.eos, fx.splits)
		})
	}
}

// qwen4SplitHost is the CPU load (qwen4LoadHost) the whole model and every split are built from.
type qwen4SplitHost interface {
	residentModel
	EmbedResidentForTest(id int) []float32
	Close() error
}

// qwen4SplitTrace is one run's every logit row and greedy id, in order.
type qwen4SplitTrace struct {
	rows [][]float32
	ids  []int
}

// qwen4SplitRunner is what the trace drives: the base contract and the two decode paths the decoder takes besides Forward.
type qwen4SplitRunner struct {
	fwd      func([]float32, int) ([]float32, error)
	noLogits func([]float32, int) error
	argmax   func([]float32, int) (int, error)
	reset    func()
}

func qwen4SplitRun(t *testing.T, host qwen4SplitHost, eos int, r qwen4SplitRunner) qwen4SplitTrace {
	t.Helper()
	vocab := host.Config().VocabSize
	tok := func(i int) int {
		if i == 40 || i == 77 || i == 78 {
			return eos
		}
		return (i*131 + 7) % vocab
	}
	var tr qwen4SplitTrace
	fwd := func(id, pos int) {
		l, err := r.fwd(host.EmbedResidentForTest(id), pos)
		if err != nil {
			t.Fatalf("forward at %d: %v", pos, err)
		}
		tr.rows = append(tr.rows, slices.Clone(l))
	}
	r.reset()
	for i := range qwen4ParityTokens {
		fwd(tok(i), i)
	}
	const prompt = 50
	r.reset()
	for i := range prompt {
		if err := r.noLogits(host.EmbedResidentForTest(tok(i)), i); err != nil {
			t.Fatalf("prefill at %d: %v", i, err)
		}
	}
	for i := prompt; i < prompt+30; i++ {
		fwd(tok(i), i)
	}
	r.reset()
	for i := range 16 {
		fwd(tok(i), i)
	}
	next := argmaxF32(tr.rows[len(tr.rows)-1])
	for pos := 16; pos < 24; pos++ {
		id, err := r.argmax(host.EmbedResidentForTest(next), pos)
		if err != nil {
			t.Fatalf("greedy at %d: %v", pos, err)
		}
		tr.ids = append(tr.ids, id)
		next = id
	}
	return tr
}

// qwen4WeightsLeased is the dense and expert bytes r's device ledger holds.
func qwen4WeightsLeased(t *testing.T, r *cudaResident) int64 {
	t.Helper()
	l, ok := r.dev.Leaser().(*deviceLedger)
	if !ok {
		t.Fatalf("the device's leaser is %T, not the ledger", r.dev.Leaser())
	}
	u := l.Usage()
	return u.ByLine[mem.LineDense] + u.ByLine[mem.LineExperts]
}

func qwen4SplitMatchesWhole(t *testing.T, host qwen4SplitHost, eos int, splits [][]int) {
	nLayers := host.Config().NumLayers
	var want qwen4SplitTrace
	var wholeLeased int64
	func() {
		s := &buildState{m: host}
		whole, err := s.build(false, nil)
		_ = s.kq.Close()
		if err != nil {
			t.Fatalf("whole model: %v", err)
		}
		defer whole.Close()
		wholeLeased = qwen4WeightsLeased(t, whole)
		want = qwen4SplitRun(t, host, eos, qwen4SplitRunner{whole.Forward, whole.ForwardNoLogits, whole.ForwardArgmax, whole.Reset})
	}()

	for _, counts := range splits {
		t.Run(fmt.Sprint(counts), func(t *testing.T) {
			sr := &splitResident{}
			defer sr.Close()
			lo, leased := 0, int64(0)
			for i, c := range counts {
				p := layerPart{lo: lo, hi: lo + c, dev: 0, head: i == len(counts)-1}
				lo += c
				s := &buildState{m: host, part: p}
				r, err := s.build(false, nil)
				_ = s.kq.Close()
				if err != nil {
					t.Fatalf("range %d-%d: %v", p.lo, p.hi-1, err)
				}
				sr.parts = append(sr.parts, r)
				got := qwen4WeightsLeased(t, r)
				leased += got
				t.Logf("range %d-%d: weights leased %d B, priced %d B", p.lo, p.hi-1, got, r.part.priced)
				if got > r.part.priced {
					t.Errorf("range %d-%d leases %d B of weights, more than the %d B its fit check priced", p.lo, p.hi-1, got, r.part.priced)
				}
			}
			if lo != nLayers {
				t.Fatalf("the split covers %d of %d layers", lo, nLayers)
			}
			// Each range's weights sit in their own arena, rounded by the allocator (2 MiB) on its own; more is a layer counted twice or lost.
			if d := leased - wholeLeased; d < 0 || d > int64(len(counts))<<21 {
				t.Errorf("the ranges lease %d B of weights, the whole model %d B (difference %d B)", leased, wholeLeased, d)
			}

			_, err := sr.PrefillLast(context.Background(), [][]float32{host.EmbedResidentForTest(1), host.EmbedResidentForTest(2)}, 0)
			if !errors.Is(err, errPrefillDeclined) {
				t.Fatalf("batched prefill through the split: %v, want a decline before any range writes", err)
			}

			dec := splitDecodeSub{s: sr}
			got := qwen4SplitRun(t, host, eos, qwen4SplitRunner{sr.Forward, dec.ForwardNoLogits, dec.ForwardArgmax, sr.Reset})
			if len(got.rows) != len(want.rows) {
				t.Fatalf("%d logit rows, the whole model %d", len(got.rows), len(want.rows))
			}
			rowsDiff, firstRow := 0, -1
			for i := range want.rows {
				for j := range want.rows[i] {
					if math.Float32bits(want.rows[i][j]) != math.Float32bits(got.rows[i][j]) {
						rowsDiff++
						if firstRow < 0 {
							firstRow = i
						}
						break
					}
				}
			}
			t.Logf("%d logit rows and %d greedy ids compared: %d rows differ in some bit", len(want.rows), len(want.ids), rowsDiff)
			if rowsDiff > 0 {
				t.Errorf("%d of %d logit rows differ from the whole model's, the first at row %d", rowsDiff, len(want.rows), firstRow)
			}
			if i := firstDiff(want.ids, got.ids); i >= 0 {
				t.Errorf("greedy id %d differs: split %v, whole %v", i, got.ids, want.ids)
			}
		})
	}
}
