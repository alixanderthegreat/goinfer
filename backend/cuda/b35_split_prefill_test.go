//go:build cuda && goinfer_testhooks

package cuda

import (
	"context"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"
	"time"

	gpu "github.com/townsendmerino/goinfer/backend/cuda/internal/gpudev"
	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/decoder/resident"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
	"github.com/townsendmerino/goinfer/internal/runtime/modelload"

	"github.com/townsendmerino/goinfer/internal/testgate"
)

// TestB35SplitPrefill is B35's first question on CUDA: does a Gated-DeltaNet prompt
// prefilled in two PrefillLast calls, [0,b) then [b,n), leave what one call over [0,n) leaves? It compares the last row's logits,
// every DeltaNet layer's conv ring and recurrent state, and every full-attention layer's K/V rows, bit for bit.
//
// A pass under 16 rows runs decode's GEMV, a longer one the batched GEMM (TestCUDADeltaNetPrefill_matchesPerToken), so:
//   - gated: a split whose passes are all 16 rows or more must be bit-identical. A restore at b followed by the rest equals a cold
//     prefill only if a row's GEMM result does not depend on where its pass starts.
//   - reported, not gated: a split with a pass under 16 rows (a 2-row head, a 4-token tail, B35's empty think block). These are
//     expected to differ; B35 makes every cold prefill cut at the tail too, so the restore and the cold prompt take the same classes.
func TestB35SplitPrefill(t *testing.T) {
	requireCUDADevice(t)
	path := filepath.Join("../../testdata/qwen35-tiny")
	const n = 61
	type arm struct {
		logits      []float32
		win, state  [][]float32
		kRows, vRow [][]float32
	}
	run := func(zeroBetween bool, cuts ...int) arm {
		m, err := decoder.Load(path, decoder.Options{Backend: "cuda", Quant: "int4"})
		if err != nil {
			t.Fatalf("load: %v", err)
		}
		defer m.Close()
		r, ok := m.ResidentForwardForTest().(*cudaResident)
		if !ok {
			t.Fatalf("not CUDA-resident: %s", m.ResidentDecline())
		}
		_, _, _, _, _, _, vocab := m.Dims()
		emb := func(lo, hi int) [][]float32 {
			rows := make([][]float32, 0, hi-lo)
			for i := lo; i < hi; i++ {
				rows = append(rows, m.EmbedResidentForTest((i*37+5)%vocab))
			}
			return rows
		}
		var a arm
		from := 0
		for _, to := range append(cuts, n) {
			lg, err := r.PrefillLast(context.Background(), emb(from, to), from)
			if err != nil {
				t.Fatalf("PrefillLast [%d,%d): %v", from, to, err)
			}
			a.logits = slices.Clone(lg)
			from = to
			if zeroBetween && from < n {
				for l := range r.layers {
					if Ly := &r.layers[l]; Ly.isDeltaNet() {
						if err := gpu.Upload(Ly.dnState, make([]float32, Ly.dnState.Len())); err != nil {
							t.Fatal(err)
						}
					}
				}
			}
		}
		dl := func(b gpu.Buffer, n int) []float32 {
			out := make([]float32, n)
			if err := gpu.Download(b.At(0), out); err != nil {
				t.Fatalf("download: %v", err)
			}
			return out
		}
		for l := range r.layers {
			Ly := &r.layers[l]
			switch {
			case Ly.isDeltaNet():
				a.win = append(a.win, dl(Ly.dnWin, Ly.dnWin.Len()))
				a.state = append(a.state, dl(Ly.dnState, Ly.dnState.Len()))
			case Ly.kvHalf || Ly.kvShared || Ly.kvDim == 0:
				// f16 or aliased K/V: the logits and the later layers' state already depend on it.
			default:
				k, v := r.readKVForTest(l, n)
				a.kRows = append(a.kRows, k)
				a.vRow = append(a.vRow, v)
			}
		}
		return a
	}
	diff := func(a, b [][]float32) (int, float64) {
		first, worst := -1, 0.0
		for i := range a {
			for j := range a[i] {
				if math.Float32bits(a[i][j]) != math.Float32bits(b[i][j]) {
					if first < 0 {
						first = i
					}
					worst = max(worst, math.Abs(float64(a[i][j]-b[i][j])))
				}
			}
		}
		return first, worst
	}
	ref := run(false)
	if len(ref.state) == 0 || len(ref.kRows) == 0 {
		t.Fatalf("compared %d DeltaNet and %d f32 attention layers: the fixture must have both", len(ref.state), len(ref.kRows))
	}
	for _, c := range []struct {
		name  string
		cuts  []int
		gated bool
		plant bool // the recurrent state zeroed between the passes: must differ, or the comparison sees nothing
	}{
		{"passes of 30 and 31 rows", []int{30}, true, false},
		{"passes of 16, 16 and 29 rows", []int{16, 32}, true, false},
		{"a 2-row head pass", []int{2}, false, false},
		{"a 4-token tail (B35's shape)", []int{n - 4}, false, false},
		{"plant: passes of 30 and 31 rows, state zeroed between", []int{30}, false, true},
	} {
		got := run(c.plant, c.cuts...)
		parts := []struct {
			what string
			a, b [][]float32
		}{
			{"logits", [][]float32{ref.logits}, [][]float32{got.logits}},
			{"conv ring", ref.win, got.win},
			{"recurrent state", ref.state, got.state},
			{"K rows", ref.kRows, got.kRows},
			{"V rows", ref.vRow, got.vRow},
		}
		same := true
		for _, p := range parts {
			if first, worst := diff(p.a, p.b); first >= 0 {
				same = false
				t.Logf("%s: %s differs (first at layer index %d, max |diff| %.3g)", c.name, p.what, first, worst)
			}
		}
		t.Logf("%s: bit-identical to one pass: %v", c.name, same)
		if c.gated && !same {
			t.Errorf("%s: a split whose passes all take the batched GEMM must be bit-identical to one pass", c.name)
		}
		if c.plant && same {
			t.Errorf("%s: zeroing the state between the passes changed nothing, so the comparison cannot see a difference", c.name)
		}
	}
}

// G-R1 (docs/measurements/kv8-owed-2026-11/README.md): on a real checkpoint, a prefill cut at a snapshot point, and a restore from a
// snapshot taken at that point, leave what one uninterrupted prefill leaves: the last row's logits, the logits of the decode steps
// after it, every DeltaNet layer's conv ring and state, and every f32 attention layer's K and V rows.
//
//	GOINFER_HEAVY_TESTS=1 go test -tags 'cuda goinfer_testhooks' -run '^TestKV8Real_cutEqualsUninterrupted$' -v -timeout 20m ./backend/cuda/
//
// KV8_REAL_CKPT names another checkpoint directory (default ~/models/qwen3.5-0.8b).

// realCutDump is what one arm leaves behind.
type realCutDump struct {
	logits   []float32   // the last prompt row's
	steps    [][]float32 // the logits of each greedy decode step after the prompt
	win, st  [][]float32 // each DeltaNet layer's conv ring and recurrent state
	kv       [][]float32 // each f32 attention layer's K then V rows [0, n)
	argmaxes []int       // the arg-max of logits, then of every step
}

// realCutDiff counts the float32 words of a and b whose bits differ and the largest absolute difference among them.
func realCutDiff(a, b [][]float32) (words int, worst float64) {
	if len(a) != len(b) {
		return math.MaxInt, math.Inf(1)
	}
	for i := range a {
		if len(a[i]) != len(b[i]) {
			return math.MaxInt, math.Inf(1)
		}
		for j := range a[i] {
			if math.Float32bits(a[i][j]) != math.Float32bits(b[i][j]) {
				words++
				worst = max(worst, math.Abs(float64(a[i][j])-float64(b[i][j])))
			}
		}
	}
	return words, worst
}

func realCutArgmax(v []float32) int {
	best := 0
	for i := range v {
		if v[i] > v[best] {
			best = i
		}
	}
	return best
}

// realCutRig is the loaded checkpoint, its prompt, and the prompt's embeddings.
type realCutRig struct {
	m    *decoder.Model
	r    *cudaResident
	ids  []int
	emb  [][]float32
	ctx  context.Context
	n    int
	pass int
}

func (g *realCutRig) embOf(ids []int) [][]float32 {
	rows := make([][]float32, len(ids))
	for i, x := range ids {
		rows[i] = g.m.EmbedResidentForTest(x)
	}
	return rows
}

// dump reads the slot's state and K/V rows for the first n positions, then runs steps greedy decode steps from the prompt's last row.
func (g *realCutRig) dump(t *testing.T, last []float32, steps int) realCutDump {
	t.Helper()
	d := realCutDump{logits: slices.Clone(last)}
	d.argmaxes = append(d.argmaxes, realCutArgmax(last))
	r := g.r
	if err := r.do(func() error {
		if e := r.stream.Sync(); e != nil {
			return e
		}
		for l := range r.layers {
			Ly := &r.layers[l]
			switch {
			case Ly.isDeltaNet():
				w, s := make([]float32, Ly.dnWin.Len()), make([]float32, Ly.dnState.Len())
				if e := gpu.Download(Ly.dnWin, w); e != nil {
					return e
				}
				if e := gpu.Download(Ly.dnState, s); e != nil {
					return e
				}
				d.win, d.st = append(d.win, w), append(d.st, s)
			case Ly.noKV() || Ly.kvShared || Ly.kvHalf || Ly.kvDim == 0:
			default:
				k, v, e := r.kvRowsForTest(r.kvSlot, l, 0, g.n)
				if e != nil {
					return e
				}
				d.kv = append(d.kv, k, v)
			}
		}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	next := d.argmaxes[0]
	for i := range steps {
		lg, err := r.Forward(g.m.EmbedResidentForTest(next), g.n+i)
		if err != nil {
			t.Fatalf("decode step %d: %v", i, err)
		}
		d.steps = append(d.steps, slices.Clone(lg))
		next = realCutArgmax(lg)
		d.argmaxes = append(d.argmaxes, next)
	}
	return d
}

// prefillCut prefills the prompt in calls cut at cuts, calling between(from) after each call that does not end the prompt.
func (g *realCutRig) prefillCut(t *testing.T, between func(at int), cuts ...int) []float32 {
	t.Helper()
	var lg []float32
	from := 0
	for _, to := range append(slicesClone(cuts), g.n) {
		var err error
		if lg, err = g.r.PrefillLast(g.ctx, g.emb[from:to], from); err != nil {
			t.Fatalf("PrefillLast [%d,%d): %v", from, to, err)
		}
		from = to
		if between != nil && from < g.n {
			between(from)
		}
	}
	return lg
}

func slicesClone(a []int) []int { return slices.Clone(a) }

// minPass is the shortest call of a cut over n rows.
func realCutMinPass(n int, cuts []int) int {
	m, from := n, 0
	for _, to := range append(slicesClone(cuts), n) {
		m = min(m, to-from)
		from = to
	}
	return m
}

func TestKV8Real_cutEqualsUninterrupted(t *testing.T) {
	requireCUDADevice(t)
	testgate.RequireHeavy(t)
	ckpt := os.Getenv("KV8_REAL_CKPT")
	if ckpt == "" {
		ckpt = os.ExpandEnv("$HOME/models/qwen3.5-0.8b")
	}
	if _, err := os.Stat(filepath.Join(ckpt, "config.json")); err != nil {
		t.Skipf("no checkpoint at %s: %v", ckpt, err)
	}
	const n, steps = 3000, 8
	m, err := decoder.Load(ckpt, decoder.Options{Backend: "cuda", Quant: "int4", ResidentContext: 4096, KVHostBytes: 1 << 30})
	if err != nil {
		t.Fatalf("load %s: %v", ckpt, err)
	}
	defer m.Close()
	r, ok := m.ResidentForwardForTest().(*cudaResident)
	if !ok {
		t.Fatalf("%s is not CUDA-resident: %s", ckpt, m.ResidentDecline())
	}
	if !m.KeepsRecurrentSnapshots() {
		t.Fatalf("%s: snapshots do not carry the recurrent state", ckpt)
	}
	tk, err := modelload.Tokenizer(ckpt)
	if err != nil {
		t.Fatal(err)
	}
	text, err := os.ReadFile("../../CLAUDE.md")
	if err != nil {
		t.Fatal(err)
	}
	all, err := tk.Encode(string(text), false)
	if err != nil {
		t.Fatal(err)
	}
	if len(all) < n+400 {
		t.Fatalf("the prompt text has %d ids, need %d", len(all), n+400)
	}
	g := &realCutRig{m: m, r: r, ids: all[:n], ctx: context.Background(), n: n, pass: int(r.PrefillMarkAlign())}
	g.emb = g.embOf(g.ids)
	other := g.embOf(all[n : n+300]) // another conversation, which takes the slot between a snapshot and its restore
	t.Logf("%s: %d ids, passes of %d rows, %d slots", ckpt, n, g.pass, r.KVSlots())

	ref := g.dump(t, g.prefillCut(t, nil), steps)
	if len(ref.st) == 0 || len(ref.kv) == 0 {
		t.Fatalf("compared %d DeltaNet and %d f32 attention buffers: the checkpoint must have both", len(ref.st), len(ref.kv)/2)
	}
	u2 := g.dump(t, g.prefillCut(t, nil), steps)

	// compare grades one arm against U1 and returns whether it is bit-identical and whether it is behaviour-preserving.
	compare := func(name string, got realCutDump) (bitSame, behaves bool) {
		parts := []struct {
			what string
			a, b [][]float32
		}{
			{"last-row logits", [][]float32{ref.logits}, [][]float32{got.logits}},
			{"decode-step logits", ref.steps, got.steps},
			{"conv rings", ref.win, got.win},
			{"recurrent states", ref.st, got.st},
			{"K/V rows", ref.kv, got.kv},
		}
		bitSame, behaves = true, true
		for _, p := range parts {
			words, worst := realCutDiff(p.a, p.b)
			if words == 0 {
				continue
			}
			bitSame = false
			t.Logf("  %s: %s: %d words differ, max |diff| %.3g", name, p.what, words, worst)
			if p.what == "last-row logits" || p.what == "decode-step logits" {
				if worst > 1e-3 {
					behaves = false
				}
			}
		}
		for i := range ref.argmaxes {
			if ref.argmaxes[i] != got.argmaxes[i] {
				behaves = false
				t.Logf("  %s: the arg-max differs at row %d: %d against %d", name, i, ref.argmaxes[i], got.argmaxes[i])
				break
			}
		}
		return bitSame, behaves
	}

	// The instrument: U1 against U2 must be bit-identical, or no equality below means anything.
	if same, _ := compare("U1 against U2", u2); !same {
		t.Fatalf("VOID: two uninterrupted prefills of the same prompt differ, so the comparison cannot grade equality on this card")
	}

	var parked, failed []string
	grade := func(name string, gated bool, got realCutDump) {
		same, behaves := compare(name, got)
		t.Logf("%s: bit-identical to U1: %v (gated %v)", name, same, gated)
		switch {
		case !gated || same:
		case behaves:
			parked = append(parked, name)
		default:
			failed = append(failed, name)
		}
	}

	// A plant must differ, or the comparison sees nothing.
	zero := func(at int) {
		if err := r.do(func() error {
			for l := range r.layers {
				if Ly := &r.layers[l]; Ly.isDeltaNet() {
					if e := gpu.Upload(Ly.dnState, make([]float32, Ly.dnState.Len())); e != nil {
						return e
					}
				}
			}
			return nil
		}); err != nil {
			t.Fatal(err)
		}
	}
	if same, _ := compare("plant: state zeroed between the calls", g.dump(t, g.prefillCut(t, zero, 1152), steps)); same {
		t.Fatalf("VOID: zeroing the recurrent state between the two calls changed nothing, so the comparison cannot see a difference")
	}

	cuts := [][]int{{64}, {960}, {1152}, {2048}, {2368}, {960, 2368}, {64, 1152, 2368}}
	for _, c := range cuts {
		gated := realCutMinPass(n, c) >= 16
		name := fmt.Sprintf("cut %v", c)
		grade(name, gated, g.dump(t, g.prefillCut(t, nil, c...), steps))

		// A restore at the last point of the cut: the snapshot is taken between the calls, another conversation takes the slot,
		// and the snapshot is put back before the suffix.
		q := c[len(c)-1]
		for _, plant := range []bool{false, true} {
			var snap decoder.ResidentKVSnapshot
			g.prefillCut(t, func(at int) {
				if at != q {
					return
				}
				s, e := r.SnapshotKV(0, at)
				if e != nil {
					t.Fatalf("SnapshotKV(0, %d): %v", at, e)
				}
				snap = s
			}, c...)
			// the prefill above ran the whole prompt; run the other conversation over the slot, then restore the snapshot
			if _, err := r.PrefillLast(g.ctx, other, 0); err != nil {
				t.Fatal(err)
			}
			if plant {
				snap.(*cudaKVSnapshot).rec = nil // PLANT: the rows without the state
			}
			if err := r.RestoreKV(snap, 0, q); err != nil {
				t.Fatalf("RestoreKV(%d): %v", q, err)
			}
			lg, err := r.PrefillLast(g.ctx, g.emb[q:], q)
			if err != nil {
				t.Fatal(err)
			}
			got := g.dump(t, lg, steps)
			snap.Release()
			rn := fmt.Sprintf("restore at %d (cut %v)", q, c)
			if plant {
				if same, _ := compare("plant: "+rn+" without the state", got); same {
					t.Fatalf("VOID: restoring the rows without the state changed nothing, so the comparison cannot see the state")
				}
				continue
			}
			grade(rn, realCutMinPass(n, []int{q}) >= 16 && gated, got)
		}
	}
	if len(failed) > 0 {
		t.Errorf("FAIL: the cut changes a real model's numbers beyond 1e-3 or its arg-max in: %v", failed)
	}
	if len(parked) > 0 {
		t.Errorf("AMBIGUOUS (parked for Francis): behaviour-preserving but not bit-identical in: %v", parked)
	}
	if len(failed) == 0 && len(parked) == 0 {
		t.Logf("PASS: every gated cut and restore is bit-identical to the uninterrupted prefill")
	}
}

// TestQwen4Split_matchesWhole holds a Qwen4-MoE layer split to the whole model bit for bit. Each range is the single-device
// resident restricted to its layers, and the state that crosses a boundary is the four hyper-connection streams and the token id
// (downloadHandoff, uploadStreams), copied through host memory as f32, so nothing may differ. Both tiny fixtures run at int4 with
// their own routing and block selection, every split built on one device beside the whole model, from the same host load.
//
// The splits move the n-gram block's layer (the model's layer 1) from the first range to a later one, put a range with no QSA layer
// before one with all of them, and cut three ways. On each: 128 decoded tokens carrying the end-of-sequence id three times (the
// n-gram history restarts on every range alike), then after Reset a 50-token prefill through ForwardNoLogits and 30 decoded tokens,
// then after Reset a replay of the opening 16 tokens and 8 greedy steps through ForwardArgmax. Every logit row is compared by its
// bits. Then the batched prefill (exact class: GOINFER_CUDA_FAST_PREFILL=0) of a 150-token prompt past the indexer budget, pipelined
// and range after range, each range handing every row's streams and token id to the next (qwen4TailHandoff), and 16 decoded tokens
// after it: every logit row equals the whole model's batched prefill's bits.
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
			host, err := decoder.Load(dir, decoder.Options{Backend: "cpu", Quant: "int4", Knobs: &decoder.Knobs{"GOINFER_CUDA_FAST_PREFILL": "0"}})
			if err != nil {
				t.Fatal(err)
			}
			defer host.Close()
			qwen4SplitMatchesWhole(t, host, fx.eos, fx.splits)
		})
	}
}

// qwen4SplitTrace is one run's every logit row and greedy id, in order, then its device top-K rows and device draws.
type qwen4SplitTrace struct {
	rows    [][]float32
	ids     []int
	topk    []resident.TopKRow
	sampled []int
}

// qwen4SplitRunner is what the trace drives: the base contract and the decode paths the decoder takes besides Forward (a sampled
// request's device top-K and temperature draw among them, goinfer #143).
type qwen4SplitRunner struct {
	fwd      func([]float32, int) ([]float32, error)
	noLogits func([]float32, int) error
	argmax   func([]float32, int) (int, error)
	topk     func([]float32, int, int, float64, bool) (resident.TopKRow, error)
	sample   func([]float32, int, float64, uint64, uint64) (int, error)
	reset    func()
}

func qwen4SplitRun(t *testing.T, host *decoder.Model, eos int, r qwen4SplitRunner) qwen4SplitTrace {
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
	// A filtered sample's path: the 20 best logits at temperature 1 with their normaliser, the next token the best of them.
	r.reset()
	for i := range 16 {
		fwd(tok(i), i)
	}
	next = argmaxF32(tr.rows[len(tr.rows)-1])
	for pos := 16; pos < 24; pos++ {
		row, err := r.topk(host.EmbedResidentForTest(next), pos, 20, 1, true)
		if err != nil {
			t.Fatalf("top-K at %d: %v", pos, err)
		}
		tr.topk = append(tr.topk, resident.TopKRow{IDs: slices.Clone(row.IDs), Logits: slices.Clone(row.Logits), Z: row.Z})
		next = int(row.IDs[0])
	}
	// A temperature-only sample's path: the device's Gumbel-max draw at temperature 0.8.
	r.reset()
	for i := range 16 {
		fwd(tok(i), i)
	}
	next = argmaxF32(tr.rows[len(tr.rows)-1])
	for pos := 16; pos < 24; pos++ {
		id, err := r.sample(host.EmbedResidentForTest(next), pos, 0.8, 143, uint64(pos))
		if err != nil {
			t.Fatalf("draw at %d: %v", pos, err)
		}
		tr.sampled = append(tr.sampled, id)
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

func qwen4SplitMatchesWhole(t *testing.T, host *decoder.Model, eos int, splits [][]int) {
	nLayers := host.Config().NumLayers
	var want, wantPF qwen4SplitTrace
	var wholeLeased int64
	var whole0TopK, whole0Sample bool
	func() {
		s := &buildState{m: host}
		whole, err := s.build(false, nil)
		_ = s.kq.Close()
		if err != nil {
			t.Fatalf("whole model: %v", err)
		}
		defer whole.Close()
		wholeLeased = qwen4WeightsLeased(t, whole)
		whole0TopK, whole0Sample = whole.TopKAvailable(), whole.SampleAvailable()
		want = qwen4SplitRun(t, host, eos, qwen4SplitRunner{whole.Forward, whole.ForwardNoLogits, whole.ForwardArgmax, whole.ForwardTopK,
			whole.ForwardSample, whole.Reset})
		wantPF = qwen4SplitPrefillRun(t, host, eos, whole.PrefillLast, whole.Forward, whole.Reset)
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

			for _, pipelined := range []bool{true, false} {
				sr.pipelineOff = !pipelined
				b0, p0 := sr.batchedPrefills.Load(), sr.pipelinedPrefills.Load()
				gotPF := qwen4SplitPrefillRun(t, host, eos, sr.PrefillLast, sr.Forward, sr.Reset)
				if sr.batchedPrefills.Load() != b0+1 || (sr.pipelinedPrefills.Load() != p0) != pipelined {
					t.Errorf("pipelined %v: %d batched and %d pipelined prefills, want 1 and %d", pipelined, sr.batchedPrefills.Load()-b0,
						sr.pipelinedPrefills.Load()-p0, boolInt(pipelined))
				}
				for i := range wantPF.rows {
					if !slices.EqualFunc(wantPF.rows[i], gotPF.rows[i], func(a, b float32) bool { return math.Float32bits(a) == math.Float32bits(b) }) {
						t.Errorf("pipelined %v: batched prefill's logit row %d differs from the whole model's", pipelined, i)
						break
					}
				}
			}
			sr.pipelineOff = false

			// A prefill that gives the split up at its first chunk boundary (decoder.WithPrefillYield) and resumes where the partial says
			// leaves the same bits as one call.
			if !sr.PrefillYields() {
				t.Fatalf("a pipelined split reports PrefillYields false")
			}
			var yields []int
			yieldOnce := func(ctx context.Context, embs [][]float32, from int) ([]float32, error) {
				asked := false
				ctx = decoder.WithPrefillYield(ctx, func() bool { r := !asked; asked = true; return r })
				for {
					l, err := sr.PrefillLast(ctx, embs[from:], from)
					next, ok := 0, false
					if p, isP := errors.AsType[*decoder.PrefillPartial](err); isP && errors.Is(p.Err, decoder.ErrPrefillYielded) {
						next, ok = p.Next, true
					}
					if !ok {
						return l, err
					}
					if next <= from || next >= len(embs) {
						t.Fatalf("yielded at %d from %d of %d rows", next, from, len(embs))
					}
					yields, from = append(yields, next), next
				}
			}
			gotY := qwen4SplitPrefillRun(t, host, eos, yieldOnce, sr.Forward, sr.Reset)
			if len(yields) != 1 {
				t.Errorf("the yielding prefill stopped %d times (%v), want once", len(yields), yields)
			}
			for i := range wantPF.rows {
				if !slices.EqualFunc(wantPF.rows[i], gotY.rows[i], func(a, b float32) bool { return math.Float32bits(a) == math.Float32bits(b) }) {
					t.Errorf("yielded at %v: logit row %d differs from the whole model's", yields, i)
					break
				}
			}

			qwen4SplitOffersLastRange(t, sr)
			dec := splitDecodeSub{s: sr}
			got := qwen4SplitRun(t, host, eos, qwen4SplitRunner{sr.Forward, dec.ForwardNoLogits, dec.ForwardArgmax, dec.ForwardTopK,
				dec.ForwardSample, sr.Reset})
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
			if !dec.TopKAvailable() || !dec.SampleAvailable() {
				t.Errorf("the split offers device top-K %v and device draws %v; the whole model %v and %v", dec.TopKAvailable(),
					dec.SampleAvailable(), whole0TopK, whole0Sample)
			}
			same := func(a, b float32) bool { return math.Float32bits(a) == math.Float32bits(b) }
			for i := range want.topk {
				w, g := want.topk[i], got.topk[i]
				if !slices.Equal(w.IDs, g.IDs) || !slices.EqualFunc(w.Logits, g.Logits, same) || math.Float64bits(w.Z) != math.Float64bits(g.Z) {
					t.Errorf("top-K row %d differs: split %v %v Z %v, whole %v %v Z %v", i, g.IDs, g.Logits, g.Z, w.IDs, w.Logits, w.Z)
					break
				}
			}
			if i := firstDiff(want.sampled, got.sampled); i >= 0 {
				t.Errorf("device draw %d differs: split %v, whole %v", i, got.sampled, want.sampled)
			}
		})
	}
}

// qwen4SplitPrefillRun is a 150-token prompt past the indexer budget (the end-of-sequence id in it twice) through prefill, then 16
// greedy tokens through forward: the prompt's last logits and every decoded row.
func qwen4SplitPrefillRun(t *testing.T, host *decoder.Model, eos int, prefill func(context.Context, [][]float32, int) ([]float32, error),
	forward func([]float32, int) ([]float32, error), reset func()) qwen4SplitTrace {
	t.Helper()
	const n = 150
	_, _, _, _, _, _, vocab := host.Dims()
	embs := make([][]float32, n)
	for i := range embs {
		id := (i*97 + 5) % vocab
		if i == 40 || i == 111 {
			id = eos
		}
		embs[i] = host.EmbedResidentForTest(id)
	}
	reset()
	l, err := prefill(context.Background(), embs, 0)
	if err != nil {
		t.Fatalf("batched prefill: %v", err)
	}
	tr := qwen4SplitTrace{rows: [][]float32{slices.Clone(l)}}
	for j := range 16 {
		id := argmaxF32(tr.rows[len(tr.rows)-1])
		tr.ids = append(tr.ids, id)
		if l, err = forward(host.EmbedResidentForTest(id), n+j); err != nil {
			t.Fatalf("decode %d after the prefill: %v", j, err)
		}
		tr.rows = append(tr.rows, slices.Clone(l))
	}
	return tr
}

// TestPipelinePassCost_qwen4 holds a Qwen4-MoE split's pipelined prefill to its own pass cost: a pass streams every routed expert's
// weights once a layer, so the chunks are hundreds of rows where a dense model's pass cost cuts them at about a hundred.
func TestPipelinePassCost_qwen4(t *testing.T) {
	q4 := &splitResident{parts: []*cudaResident{{q4: &qwen4Resident{}}, {q4: &qwen4Resident{}}}}
	dense := &splitResident{parts: []*cudaResident{{}, {}}}
	for _, tc := range []struct {
		name     string
		s        *splitResident
		n, chunk int
	}{
		{"qwen4 2k", q4, 2060, 512}, {"qwen4 10k", q4, 10073, 1152}, {"qwen4 30k", q4, 31553, 1984}, {"dense 2k", dense, 2060, 128},
	} {
		if got := pipelineChunk(tc.n, 2048, len(tc.s.parts), tc.s.pipelinePassCost()); got != tc.chunk {
			t.Errorf("%s: a %d-row prompt is cut in chunks of %d rows, want %d", tc.name, tc.n, got, tc.chunk)
		}
	}
	q4.passRowsDense = true
	if got := pipelineChunk(2060, 2048, 2, q4.pipelinePassCost()); got != 128 {
		t.Errorf("with passRowsDense, a Qwen4-MoE split cuts 2060 rows in chunks of %d, want the dense model's 128", got)
	}
}

// qwen4SplitDiffers is every capability a split may answer differently from its last range, with why. Any other difference
// fails qwen4SplitOffersLastRange: a wrapper that embeds a no-op subsystem drops what it doesn't override and falls back
// without a sound (goinfer #143, #145), so a capability is wired through or listed here on purpose. The entries marked
// unexamined are the baseline found when the check was written (#146): each is a decision still to make, wire it or say why not.
var qwen4SplitDiffers = func() map[string]string {
	m := map[string]string{}
	for _, k := range []string{
		"Decode.BatchStepperAvailable", "Decode.RaggedStepperAvailable",
		"KV.KVCopierAvailable", "KV.KVDemoterAvailable", "KV.KVUploadPassAvailable",
		"Prefill.ImageBlocksPrefillAvailable", "Prefill.ImagePrefillAvailable", "Prefill.MRoPEDeepstackPrefillAvailable",
		"Prefill.MRoPEPrefillAvailable", "Prefill.PrefillChunksAvailable", "Prefill.PrefillRowsAvailable", "Prefill.SpanPrefillAvailable",
		"Runtime.AdapterAvailable", "Runtime.CostAvailable", "Runtime.ExpertCacheAvailable",
	} {
		m[k] = "not wired through the split; unexamined (#146)"
	}
	m["Runtime.RecurrentSpecAvailable"] = "a range of attention layers alone has no verify arena for its indexer tail, so the split offers no " +
		"verify while its last range, which has one, does (splitResident.specUncovered)"
	return m
}()

// qwen4SplitOffersLastRange compares every Available() of the split's four subsystems with its last range's, by reflection
// over the interfaces, so a capability added later is covered without anyone remembering the split.
func qwen4SplitOffersLastRange(t *testing.T, sr *splitResident) {
	t.Helper()
	got, want := sr.ResidentSubsystems(), sr.last().ResidentSubsystems()
	for _, d := range []struct {
		name      string
		iface     reflect.Type
		got, want any
	}{
		{"Decode", reflect.TypeFor[resident.DecodeSubsystem](), got.Decode, want.Decode},
		{"Prefill", reflect.TypeFor[resident.PrefillSubsystem](), got.Prefill, want.Prefill},
		{"KV", reflect.TypeFor[resident.KVSubsystem](), got.KV, want.KV},
		{"Runtime", reflect.TypeFor[resident.RuntimeSubsystem](), got.Runtime, want.Runtime},
	} {
		for i := range d.iface.NumMethod() {
			m := d.iface.Method(i)
			if !strings.HasSuffix(m.Name, "Available") || m.Type.NumIn() != 0 || m.Type.NumOut() != 1 || m.Type.Out(0).Kind() != reflect.Bool {
				continue
			}
			g := reflect.ValueOf(d.got).MethodByName(m.Name).Call(nil)[0].Bool()
			w := reflect.ValueOf(d.want).MethodByName(m.Name).Call(nil)[0].Bool()
			key := d.name + "." + m.Name
			why, listed := qwen4SplitDiffers[key]
			switch {
			case g != w && !listed:
				t.Errorf("%s: the split says %v, its last range %v; wire it through the split or list it in qwen4SplitDiffers with why", key, g, w)
			case g != w:
				t.Logf("%s: split %v, last range %v (%s)", key, g, w, why)
			}
		}
	}
}

// qwen4GraphsFixtures are the two tiny Qwen4-MoE fixtures TestQwen4Split_matchesWhole runs, each with a split that cuts it three ways
// (the n-gram block's layer, a range of DeltaNet layers alone, the QSA layer's range).
var qwen4GraphsFixtures = []struct {
	name  string
	eos   int
	micro bool
	split []int
}{
	{"qwen4-moe-tiny", 2, false, []int{1, 2, 1}},
	{"qwen4_moe-tiny", 255, true, []int{3, 3, 2}},
}

// qwen4GraphsHost loads a fixture on the CPU at int4 (the exact prefill class), or skips when it is absent.
func qwen4GraphsHost(t *testing.T, name string, micro bool) *decoder.Model {
	t.Helper()
	src := "../../decoder/testdata/" + name
	if _, err := os.Stat(src + "/model.safetensors"); err != nil {
		t.Skipf("no qwen4_moe fixture at %s: %v", src, err)
	}
	dir := t.TempDir()
	var err error
	if micro {
		err = qwen4RelayoutMicroCUDA(src, dir)
	} else {
		err = os.CopyFS(dir, os.DirFS(src))
	}
	if err != nil {
		t.Fatal(err)
	}
	host, err := decoder.Load(dir, decoder.Options{Backend: "cpu", Quant: "int4", Knobs: &decoder.Knobs{"GOINFER_CUDA_FAST_PREFILL": "0"}})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { host.Close() })
	return host
}

// qwen4GraphsBuild builds the fixture whole (counts nil) or split into counts on device 0, with CUDA graphs asked for or not. Graphs
// asked for must be admitted: this box's compute mode may be DEFAULT, so the tenancy gate is bypassed (GOINFER_CUDA_GRAPHS_UNSAFE) and
// the startup self-test still runs; a range whose graphs were declined fails the test rather than comparing live with live.
func qwen4GraphsBuild(t *testing.T, host *decoder.Model, counts []int, graphs bool) (qwen4SplitRunner, []*cudaResident, func()) {
	t.Helper()
	if graphs {
		t.Setenv("GOINFER_CUDA_GRAPHS", "1")
		t.Setenv("GOINFER_CUDA_GRAPHS_UNSAFE", "1")
	} else {
		t.Setenv("GOINFER_CUDA_GRAPHS", "")
	}
	build := func(p layerPart) *cudaResident {
		s := &buildState{m: host, part: p}
		r, err := s.build(false, nil)
		_ = s.kq.Close()
		if err != nil {
			t.Fatalf("build %+v: %v", p, err)
		}
		if graphs && (!r.graphs || r.q4 == nil || r.q4.graphs == nil) {
			_ = r.Close()
			t.Fatalf("range %d-%d: CUDA graphs were asked for and not admitted (graphs %v)", p.lo, p.hi-1, r.graphs)
		}
		return r
	}
	if counts == nil {
		r := build(layerPart{})
		return qwen4SplitRunner{r.Forward, r.ForwardNoLogits, r.ForwardArgmax, r.ForwardTopK, r.ForwardSample, r.Reset},
			[]*cudaResident{r}, func() { _ = r.Close() }
	}
	sr := &splitResident{}
	lo := 0
	for i, c := range counts {
		sr.parts = append(sr.parts, build(layerPart{lo: lo, hi: lo + c, dev: 0, head: i == len(counts)-1}))
		lo += c
	}
	dec := splitDecodeSub{s: sr}
	return qwen4SplitRunner{sr.Forward, dec.ForwardNoLogits, dec.ForwardArgmax, dec.ForwardTopK, dec.ForwardSample, sr.Reset},
		sr.parts, func() { _ = sr.Close() }
}

// qwen4TracesEqual reports the first difference between two traces' bits, or "".
func qwen4TracesEqual(want, got qwen4SplitTrace) string {
	same := func(a, b float32) bool { return math.Float32bits(a) == math.Float32bits(b) }
	if len(got.rows) != len(want.rows) {
		return fmt.Sprintf("%d logit rows, want %d", len(got.rows), len(want.rows))
	}
	for i := range want.rows {
		if !slices.EqualFunc(want.rows[i], got.rows[i], same) {
			return fmt.Sprintf("logit row %d differs", i)
		}
	}
	if i := firstDiff(want.ids, got.ids); i >= 0 {
		return fmt.Sprintf("greedy id %d differs: %v, want %v", i, got.ids, want.ids)
	}
	if len(got.topk) != len(want.topk) {
		return fmt.Sprintf("%d top-K rows, want %d", len(got.topk), len(want.topk))
	}
	for i := range want.topk {
		w, g := want.topk[i], got.topk[i]
		if !slices.Equal(w.IDs, g.IDs) || !slices.EqualFunc(w.Logits, g.Logits, same) || math.Float64bits(w.Z) != math.Float64bits(g.Z) {
			return fmt.Sprintf("top-K row %d differs: %v %v Z %v, want %v %v Z %v", i, g.IDs, g.Logits, g.Z, w.IDs, w.Logits, w.Z)
		}
	}
	if i := firstDiff(want.sampled, got.sampled); i >= 0 {
		return fmt.Sprintf("device draw %d differs: %v, want %v", i, got.sampled, want.sampled)
	}
	return ""
}

// TestQwen4Graphs_matchLive holds Qwen4-MoE decode under CUDA graphs (qwen4_graphs.go) to the live launches bit for bit, whole and
// split, on both tiny fixtures: every path TestQwen4Split_matchesWhole drives (128 decoded tokens with the end-of-sequence id three
// times, a ForwardNoLogits prefill then decode, greedy through ForwardArgmax, device top-K, device draws), and a 150-token batched
// prefill past the indexer budget then 16 decoded tokens, the graphs reading the state the prefill left.
func TestQwen4Graphs_matchLive(t *testing.T) {
	requireCUDADevice(t)
	for _, fx := range qwen4GraphsFixtures {
		t.Run(fx.name, func(t *testing.T) {
			host := qwen4GraphsHost(t, fx.name, fx.micro)
			var want, wantPF qwen4SplitTrace
			t.Run("live", func(t *testing.T) {
				run, parts, done := qwen4GraphsBuild(t, host, nil, false)
				defer done()
				want = qwen4SplitRun(t, host, fx.eos, run)
				wantPF = qwen4SplitPrefillRun(t, host, fx.eos, parts[0].PrefillLast, run.fwd, run.reset)
			})
			if want.rows == nil {
				t.FailNow()
			}
			for _, counts := range [][]int{nil, fx.split} {
				t.Run(fmt.Sprintf("graphs split %v", counts), func(t *testing.T) {
					run, parts, done := qwen4GraphsBuild(t, host, counts, true)
					defer done()
					for _, p := range parts {
						g := p.q4.graphs
						t.Logf("range %d-%d: %d graphs holding %d launches, %d pieces", p.part.lo, max(p.part.hi, len(p.layers))-1, g.graphs,
							g.launches, len(g.pieces))
					}
					if d := qwen4TracesEqual(want, qwen4SplitRun(t, host, fx.eos, run)); d != "" {
						t.Errorf("decode under graphs: %s", d)
					}
					prefill := parts[0].PrefillLast
					if counts != nil {
						sr := &splitResident{parts: parts}
						prefill = sr.PrefillLast
					}
					if d := qwen4TracesEqual(wantPF, qwen4SplitPrefillRun(t, host, fx.eos, prefill, run.fwd, run.reset)); d != "" {
						t.Errorf("decode after a batched prefill under graphs: %s", d)
					}
				})
			}
		})
	}
}

// qwen4SideReps is how often the side-stream test repeats its decode: a missing join is a race, and one run in three caught the
// DeltaNet's on the tiny fixtures, whose kernels are short.
const qwen4SideReps = 12

// TestQwen4SideStream_matchesOneStream holds the side stream (on unless a test sets qwen4OneStream, goinfer #150) to bit-identity: each
// sublayer's branch run beside the other (qwen4Beside) must give every decoded row exactly as on one stream, whole and split, and after
// a batched prefill.
func TestQwen4SideStream_matchesOneStream(t *testing.T) {
	requireCUDADevice(t)
	for _, fx := range qwen4GraphsFixtures {
		t.Run(fx.name, func(t *testing.T) {
			host := qwen4GraphsHost(t, fx.name, fx.micro)
			var want, wantPF qwen4SplitTrace
			t.Run("one stream", func(t *testing.T) {
				testgate.SetForTest(t, &qwen4OneStream, true)
				run, parts, done := qwen4GraphsBuild(t, host, nil, false)
				defer done()
				want = qwen4SplitRun(t, host, fx.eos, run)
				wantPF = qwen4SplitPrefillRun(t, host, fx.eos, parts[0].PrefillLast, run.fwd, run.reset)
			})
			if want.rows == nil {
				t.FailNow()
			}
			for _, counts := range [][]int{nil, fx.split} {
				t.Run(fmt.Sprintf("side stream split %v", counts), func(t *testing.T) {
					run, parts, done := qwen4GraphsBuild(t, host, counts, false)
					defer done()
					for _, p := range parts {
						if !p.q4.sideOn {
							t.Fatalf("range %d-%d: the side stream is off", p.part.lo, p.part.hi)
						}
					}
					for rep := range qwen4SideReps {
						if d := qwen4TracesEqual(want, qwen4SplitRun(t, host, fx.eos, run)); d != "" {
							t.Fatalf("decode on the side stream, run %d: %s", rep, d)
						}
					}
					prefill := parts[0].PrefillLast
					if counts != nil {
						sr := &splitResident{parts: parts}
						prefill = sr.PrefillLast
					}
					if d := qwen4TracesEqual(wantPF, qwen4SplitPrefillRun(t, host, fx.eos, prefill, run.fwd, run.reset)); d != "" {
						t.Errorf("decode after a batched prefill on the side stream: %s", d)
					}
				})
			}
		})
	}
}

// TestQwen4Graphs_selfTestCatches holds the startup self-test to its job on a Qwen4-MoE range: a graph that replays a stale step
// (here, the n-gram block's live step dropped from the pieces, so its contribution never lands) must fail it.
func TestQwen4Graphs_selfTestCatches(t *testing.T) {
	requireCUDADevice(t)
	fx := qwen4GraphsFixtures[0]
	host := qwen4GraphsHost(t, fx.name, fx.micro)
	_, parts, done := qwen4GraphsBuild(t, host, nil, true)
	defer done()
	r := parts[0]
	g := r.q4.graphs
	kept := slices.Clone(g.pieces)
	defer func() { g.pieces = kept }()
	// The n-gram block adds into the streams, which the self-test's reset zeroes, so its absence shows. A dropped QSA core would not:
	// the live run before the replay leaves the very context it computes in its scratch.
	i := slices.IndexFunc(g.pieces, func(p qwen4Piece) bool { return p.name == "ngram" })
	if i < 0 {
		t.Fatal("the fixture's graphs have no n-gram piece")
	}
	g.pieces = slices.Delete(slices.Clone(g.pieces), i, i+1)
	if err := r.do(func() error { return r.graphsSelfTest() }); err == nil {
		t.Error("the self-test passed with a live step missing from the graphs")
	}
	g.pieces = kept
	if err := r.do(func() error { return r.graphsSelfTest() }); err != nil {
		t.Errorf("the self-test failed on the intact graphs: %v", err)
	}
}

// TestQwen4Graphs_hostTime logs what graphs save the host on the micro fixture's token: launches issued and wall time per greedy
// step, live and replayed, ABBA. A tiny model's step is all dispatch, so the ratio overstates a real model's, whose GPU work hides
// part of the dispatch; it measures the mechanism, not the real model's speed (which needs the real model on the real split).
func TestQwen4Graphs_hostTime(t *testing.T) {
	requireCUDADevice(t)
	fx := qwen4GraphsFixtures[1]
	host := qwen4GraphsHost(t, fx.name, fx.micro)
	const warm, steps = 16, 200
	measure := func(graphs bool) (perStep time.Duration, launches float64) {
		run, parts, done := qwen4GraphsBuild(t, host, fx.split, graphs)
		defer done()
		run.reset()
		id := 5
		for pos := range warm {
			var err error
			if id, err = run.argmax(host.EmbedResidentForTest(id), pos); err != nil {
				t.Fatal(err)
			}
		}
		count := func() (n int) {
			for _, p := range parts {
				_ = p.do(func() error { n += p.launchN; return nil })
			}
			return n
		}
		n0 := count()
		t0 := time.Now()
		for pos := warm; pos < warm+steps; pos++ {
			var err error
			if id, err = run.argmax(host.EmbedResidentForTest(id), pos); err != nil {
				t.Fatal(err)
			}
		}
		el := time.Since(t0)
		return el / steps, float64(count()-n0) / steps
	}
	var live, rep []time.Duration
	var liveL, repL float64
	for _, graphs := range []bool{false, true, true, false} {
		d, l := measure(graphs)
		if graphs {
			rep, repL = append(rep, d), l
		} else {
			live, liveL = append(live, d), l
		}
	}
	avg := func(ds []time.Duration) time.Duration { return (ds[0] + ds[1]) / 2 }
	t.Logf("micro fixture split %v, greedy step: live %v (%.0f launches), graphs %v (%.0f launches outside the graphs), %.2fx",
		fx.split, avg(live), liveL, avg(rep), repL, float64(avg(live))/float64(avg(rep)))
	if repL >= liveL {
		t.Errorf("graphs issue %.0f launches a step, live %.0f: nothing was replayed", repL, liveL)
	}
}
