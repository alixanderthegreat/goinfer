//go:build cuda && goinfer_testhooks

package cuda

import (
	"bufio"
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/internal/app/serveapp"
)

// The prefix snapshot's gates on CUDA: a restored prefix is the prefix computed, bit
// for bit, in every K and V row the next position reads and in the logits that follow; a snapshot declines what its ring cannot serve
// and nothing is written when it does.
//
//	go test -count=1 -timeout 20m -tags 'cuda goinfer_testhooks' -run '^TestKV7_' -v ./cuda/

// kv7Restore is G-snap(a): slot 0 computes a prompt of end+16 ids and a snapshot of its first end rows is taken; another conversation
// then overwrites slot 0 (the one-slot card's next session) and the rows are restored into slot 0 and into slot 1, each of which held
// other rows. Slot 2 computes the prefix cold. The destination's rows must be slot 2's, from the first row its window reads, and a
// continuation must give slot 2's logits bit for bit.
func kv7Restore(t *testing.T, g *kv2Rig, end int) {
	t.Helper()
	pre := g.toks(end+16, 31) // the prompt goes on 16 ids past the snapshot's end, the lowered rollback of these fixtures
	g.fill(0, pre, 0, false)
	snapLo := 0
	if g.r.kvWin {
		_, base := g.raw(0)
		snapLo = max(0, base, end-(g.r.kvWindow-1)-g.r.kvRollback())
		if base == 0 {
			t.Fatal("VOID: slot 0's base is 0 at the snapshot, so no windowed layer has released a block below it and the moved ring is not exercised")
		}
	}
	snap, err := g.r.SnapshotKV(0, end)
	if err != nil {
		t.Fatalf("SnapshotKV(0, %d): %v", end, err)
	}
	t.Cleanup(snap.Release)
	if snap.Rows() != end || snap.Bytes() <= 0 || snap.Bytes() > g.r.KVSnapshotBytes(end) {
		t.Errorf("snapshot: %d rows, %d bytes (the estimate is %d)", snap.Rows(), snap.Bytes(), g.r.KVSnapshotBytes(end))
	}
	for _, dst := range []int{0, 1} {
		g.fill(dst, g.toks(300, 32+uint32(dst)), 0, false) // the slot holds another conversation's rows
		g.fill(2, pre[:end], 0, false)                     // the reference computes the prefix cold
		ref, refBase := g.raw(2)
		before, _ := g.raw(dst)
		if err := g.r.RestoreKV(snap, dst, end); err != nil {
			t.Fatalf("slot %d: RestoreKV(%d): %v", dst, end, err)
		}
		after, dstBase := g.raw(dst)
		differed := false
		if g.r.kvWin {
			if dstBase != snapLo {
				t.Errorf("slot %d: ring base %d after the restore, want %d", dst, dstBase, snapLo)
			}
			if snapLo < refBase {
				t.Fatalf("VOID: the reference holds rows from %d, the restore from %d", refBase, snapLo)
			}
		}
		for i, b := range g.bufs() {
			if b.win {
				n := (end - snapLo) * b.row
				want := ref[i][(snapLo-refBase)*b.row : (snapLo-refBase)*b.row+n]
				differed = differed || !bytes.Equal(before[i][:n], want)
				if !bytes.Equal(after[i][:n], want) {
					t.Errorf("slot %d layer %d %s (windowed): rows [%d, %d) are not the computed ones", dst, b.layer, kv2KV(b.v), snapLo, end)
				}
				continue
			}
			n := end * b.row
			differed = differed || !bytes.Equal(before[i][:n], ref[i][:n])
			if !bytes.Equal(after[i][:n], ref[i][:n]) {
				t.Errorf("slot %d layer %d %s: rows [0, %d) are not the computed ones", dst, b.layer, kv2KV(b.v), end)
			}
		}
		if !differed {
			t.Errorf("slot %d: it already held the computed rows before the restore, so the check could not see a restore that did nothing", dst)
		}
		tail := g.toks(200, 34)
		got := g.fill(dst, tail, end, false)
		want := g.fill(2, tail, end, false)
		for i := range got {
			if j, ok := sameBits(got[i], want[i]); !ok {
				t.Fatalf("slot %d: step %d (position %d): logits differ from the computed prefix's (first at %d)", dst, i, end+i, j)
			}
		}
	}
}

// TestKV7_restoreWindowed runs it on the three windowed fixtures, the slack lowered so every slot's base is past 0.
func TestKV7_restoreWindowed(t *testing.T) {
	eachWindowFixture(t, func(t *testing.T, fx string) {
		requireCUDADevice(t)
		withWindowedKV(t, windowedKVTestSlack, windowedKVTestStep, windowedKVTestSlack-windowedKVTestStep)
		g := kv2Load(t, filepath.Join("../../testdata", fx), decoder.Options{ResidentKVSlots: 3, ResidentWindowedKV: true})
		if !g.r.kvWin {
			t.Fatalf("windowed KV did not engage (ctxCap %d, window %d)", g.r.ctxCap, g.r.kvWindow)
		}
		kv7Restore(t, g, 256)
	})
}

// TestKV7_restoreFull runs it on a whole-context fixture, f32, f16 and int8 (the raw words of an f16 or int8 cache are copied as they are, and
// an int8 cache's scales with them: kv2Rig compares them too).
func TestKV7_restoreFull(t *testing.T) {
	const dir = "../../testdata/llama-attnfa-tiny"
	requireDeviceAndFixture(t, dir)
	for _, kv := range []string{"f32", "f16", "i8"} {
		t.Run(kv, func(t *testing.T) {
			g := kv2Load(t, dir, decoder.Options{ResidentKVSlots: 3, ResidentContext: 1024, KVPrecision: kv})
			kv7Restore(t, g, 256)
		})
	}
}

// TestKV7_declines: a snapshot of a slot whose ring has moved past the rows its window needs is refused before anything is
// allocated, and a restore its ring cannot serve, or into another geometry, is refused with the slot untouched.
func TestKV7_declines(t *testing.T) {
	eachWindowFixture(t, func(t *testing.T, fx string) {
		requireCUDADevice(t)
		withWindowedKV(t, windowedKVTestSlack, windowedKVTestStep, windowedKVTestSlack-windowedKVTestStep)
		g := kv2Load(t, filepath.Join("../../testdata", fx), decoder.Options{ResidentKVSlots: 3, ResidentWindowedKV: true})
		const end = 256
		pre := g.toks(end+16, 31)

		// a snapshot taken after the slot decoded on: its ring has moved past the rows position end reads
		g.fill(0, pre, 0, false)
		g.fill(0, g.toks(200, 35), end+16, false)
		if _, base := g.raw(0); base <= end-(g.r.kvWindow-1) {
			t.Fatalf("VOID: slot 0's base %d still holds the rows from %d", base, end-(g.r.kvWindow-1))
		}
		if s, err := g.r.SnapshotKV(0, end); !kv2IsDecline(err) || s != nil || !strings.Contains(err.Error(), "windowed layers hold rows from") {
			t.Fatalf("SnapshotKV after the ring moved on: got %v, want a KVCopyDecline naming the ring", err)
		}

		// a snapshot at the end of a prefill restores to its end and to nothing earlier than the rollback allows
		g.fill(0, pre, 0, false)
		snap, err := g.r.SnapshotKV(0, end)
		if err != nil {
			t.Fatal(err)
		}
		defer snap.Release()
		if !snap.Serves(end) || snap.Serves(end+64) || snap.Serves(0) || snap.Serves(end-1) {
			t.Errorf("Serves: end %v (want true), end+64 %v, 0 %v, end-1 %v (want false)", snap.Serves(end), snap.Serves(end+64), snap.Serves(0), snap.Serves(end-1))
		}
		g.fill(1, g.toks(300, 36), 0, false)
		before, bb := g.raw(1)
		for _, e := range []int{64, 128, 192} {
			if snap.Serves(e) {
				t.Errorf("Serves(%d) with a rollback of %d from %d: the ring behind it is not held", e, g.r.kvRollback(), end)
			}
			if err := g.r.RestoreKV(snap, 1, e); !kv2IsDecline(err) {
				t.Errorf("RestoreKV to %d: got %v, want a KVCopyDecline", e, err)
			}
		}
		// another geometry: the same bytes laid out for a different ring
		g.r.kvSlack++
		if snap.Serves(end) {
			t.Error("a snapshot served a restore after the ring's slack changed")
		}
		if err := g.r.RestoreKV(snap, 1, end); !kv2IsDecline(err) {
			t.Errorf("RestoreKV into another geometry: got %v, want a KVCopyDecline", err)
		}
		g.r.kvSlack--
		after, ab := g.raw(1)
		if !kv2SameRaw(before, after) || ab != bb {
			t.Errorf("a refused restore changed the slot (base %d -> %d)", bb, ab)
		}
		for _, bad := range [][2]int{{3, end}, {-1, end}, {1, 0}, {1, 63}} {
			if err := g.r.RestoreKV(snap, bad[0], bad[1]); err == nil || kv2IsDecline(err) {
				t.Errorf("RestoreKV(%d, %d): got %v, want a plain error", bad[0], bad[1], err)
			}
		}
	})
}

// TestKV7_optionKVHostBytes_resident is the option's end-to-end gate on the real resident: three conversations on a one-slot load,
// the second unrelated and taking the slot, the third starting with the first's prefix. With a budget the third restores the
// prefix from the snapshot and its reply is the reply of the same load with no budget, which computed it; with 0 nothing is held.
func TestKV7_optionKVHostBytes_resident(t *testing.T) {
	type fx struct {
		name, dir string
		opts      decoder.Options
		windowed  bool
	}
	cases := []fx{
		{"full/f32", "../../testdata/llama-attnfa-tiny", decoder.Options{ResidentKVSlots: 1, ResidentContext: 4096, KVPrecision: "f32"}, false},
		{"full/f16", "../../testdata/llama-attnfa-tiny", decoder.Options{ResidentKVSlots: 1, ResidentContext: 4096, KVPrecision: "f16"}, false},
	}
	for _, name := range windowFixtures {
		cases = append(cases, fx{"windowed/" + name, filepath.Join("../../testdata", name), decoder.Options{ResidentKVSlots: 1, ResidentWindowedKV: true}, true})
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			requireDeviceAndFixture(t, c.dir)
			if c.windowed {
				withWindowedKV(t, windowedKVTestSlack, windowedKVTestStep, windowedKVTestSlack-windowedKVTestStep)
			}
			dir := kv2WideFixture(t, c.dir, 4096)
			run := func(budget int64) (reply []int, gen *decoder.Generation, stats decoder.KVSnapshotStats, kept bool) {
				o := c.opts
				o.KVHostBytes = budget
				if c.windowed {
					o.ResidentContext = 4096
				}
				g := kv2Load(t, dir, o)
				pre := g.toks(2432, 41)
				a := append(slices.Clone(pre), g.toks(16, 42)...) // 16 past its last block: within the lowered rollback of the windowed fixtures
				b := append(slices.Clone(pre), g.toks(40, 43)...) // 40 left to compute: over the 16-row fast-pass minimum
				kv2Generate(t, g.m, a, 6)
				kv2Generate(t, g.m, g.toks(2300, 44), 6) // takes the one slot
				reply, gen = kv2Generate(t, g.m, b, 6)
				stats, kept = g.m.KVSnapshotStats()
				return
			}
			want, gc, _, keptC := run(0)
			if gc.KVSnapRestored != 0 || keptC {
				t.Fatalf("with no budget: %d rows restored, stats kept %v", gc.KVSnapRestored, keptC)
			}
			got, g, st, kept := run(1 << 28)
			if !kept || st.Taken < 1 || st.Restored != 1 || g.KVSnapRestored != 2432 {
				t.Fatalf("VOID: the restore case is not set up: kept %v, %+v, restored %d rows (want 2432)", kept, st, g.KVSnapRestored)
			}
			if !slices.Equal(got, want) {
				t.Errorf("the reply with a restored prefix %v differs from the computed one %v", got, want)
			}
			if st.Used > st.Budget || st.Held < 1 {
				t.Errorf("budget %d, used %d, held %d", st.Budget, st.Used, st.Held)
			}
		})
	}
}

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

// qwen4SnapServeCheckpoint is the tiny Qwen4-MoE fixture in the layout the CUDA loader reads (qwen4RelayoutMicroCUDA), its window
// widened to 8192 positions, with a byte-level tokenizer small enough for its 256-id vocabulary and the Qwen4 chat template, so serve's
// handlers run on it end to end.
func qwen4SnapServeCheckpoint(t *testing.T) string {
	t.Helper()
	return qwen4SnapServeCheckpointOf(t, "../../decoder/testdata/qwen4_moe-tiny", false)
}

// qwen4SnapServeCheckpointOf is qwen4SnapServeCheckpoint of the micro checkpoint at src; vision also places <|vision_start|>,
// <|vision_end|>, <|image_pad|> and <|video_pad|> at the ids the image fixture's config names (248 to 251).
func qwen4SnapServeCheckpointOf(t *testing.T, src string, vision bool) string {
	t.Helper()
	if _, err := os.Stat(src + "/model.safetensors"); err != nil {
		t.Skipf("no qwen4_moe fixture at %s: %v", src, err)
	}
	dir := t.TempDir()
	if err := qwen4RelayoutMicroCUDA(src, dir); err != nil {
		t.Fatal(err)
	}
	var cfg map[string]any
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil || json.Unmarshal(raw, &cfg) != nil {
		t.Fatalf("config.json: %v", err)
	}
	cfg["max_position_embeddings"] = 8192
	var golden struct {
		ChatTemplate string `json:"chat_template"`
	}
	raw, err = os.ReadFile("../../testdata/chat_think_goldens/qwen4.json")
	if err != nil || json.Unmarshal(raw, &golden) != nil || golden.ChatTemplate == "" {
		t.Fatalf("the Qwen4 chat template golden: %v", err)
	}
	vocab := map[string]int{"Ġ": 0, "Ċ": 1}
	for c := '!'; c <= '~'; c++ {
		vocab[string(c)] = len(vocab)
	}
	var added []map[string]any
	for _, s := range []string{"<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>"} {
		vocab[s] = len(vocab)
		added = append(added, map[string]any{"id": vocab[s], "content": s, "special": true})
	}
	vocab["hi"] = len(vocab) // one merge: a vocabulary with none loads decode-only
	if vision {
		for k := 0; len(vocab) < 248; k++ {
			vocab[string(rune('A'+k%26))+string(rune('a'+k/26))] = len(vocab)
		}
		for _, s := range []string{"<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>"} {
			vocab[s] = len(vocab)
			added = append(added, map[string]any{"id": vocab[s], "content": s, "special": true})
		}
	}
	tok, _ := json.Marshal(map[string]any{
		"model":         map[string]any{"type": "BPE", "vocab": vocab, "merges": []string{"h i"}},
		"pre_tokenizer": map[string]any{"type": "ByteLevel", "add_prefix_space": false},
		"decoder":       map[string]any{"type": "ByteLevel"},
		"added_tokens":  added,
	})
	conf, _ := json.Marshal(cfg)
	compat := filepath.Join(dir, "tokenizer-compat")
	if err := os.Mkdir(compat, 0o755); err != nil {
		t.Fatal(err)
	}
	for path, b := range map[string][]byte{
		filepath.Join(dir, "config.json"):              conf,
		filepath.Join(compat, "tokenizer.json"):        tok,
		filepath.Join(compat, "chat_template.jinja"):   []byte(golden.ChatTemplate),
		filepath.Join(compat, "tokenizer_config.json"): []byte(`{"eos_token": "<|im_end|>", "pad_token": "<|endoftext|>", "bos_token": null}`),
	} {
		if err := os.WriteFile(path, b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	return dir
}

// qwen4SnapReply is one streamed chat completion as a client reads it: the text it received, the error event if any, and the usage.
type qwen4SnapReply struct {
	text, err             string
	completion, hostReuse int
}

// qwen4SnapServer is serve's in-process handler on dir behind a real HTTP listener, one CUDA slot, with prefix snapshots on.
type qwen4SnapServer struct {
	url   string
	close func()
}

func newQwen4SnapServer(t *testing.T, dir string, extra ...string) *qwen4SnapServer {
	t.Helper()
	h, closer, err := serveapp.NewHandler(append([]string{"-model", "tiny=" + dir, "-backend", "cuda", "-quant", "int4", "-ctx", "4096",
		"-kv-sessions", "1", "-kv-host-bytes", "256M", "-log-requests"}, extra...))
	if err != nil {
		t.Fatalf("NewHandler: %v", err)
	}
	ts := httptest.NewServer(h)
	return &qwen4SnapServer{url: ts.URL, close: func() { ts.Close(); _ = closer.Close() }}
}

// chat streams a greedy chat completion of msgs, thinking off, and returns what the client received.
func (s *qwen4SnapServer) chat(t *testing.T, msgs []any) qwen4SnapReply {
	t.Helper()
	b, _ := json.Marshal(map[string]any{"model": "tiny", "max_tokens": 24, "temperature": 0, "stream": true,
		"stream_options": map[string]any{"include_usage": true}, "chat_template_kwargs": map[string]any{"enable_thinking": false}, "messages": msgs})
	resp, err := http.Post(s.url+"/v1/chat/completions", "application/json", strings.NewReader(string(b)))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		raw, _ := io.ReadAll(resp.Body)
		return qwen4SnapReply{err: resp.Status + ": " + string(raw)}
	}
	var r qwen4SnapReply
	var text strings.Builder
	sc := bufio.NewScanner(resp.Body)
	for sc.Scan() {
		d, ok := strings.CutPrefix(sc.Text(), "data: ")
		if !ok || d == "[DONE]" {
			continue
		}
		var ev struct {
			Error   *struct{ Message string } `json:"error"`
			Choices []struct {
				Delta struct {
					Content          string `json:"content"`
					ReasoningContent string `json:"reasoning_content"`
				} `json:"delta"`
			} `json:"choices"`
			Usage *struct {
				CompletionTokens int `json:"completion_tokens"`
				PrefillReuse     *struct {
					HostTokens int `json:"host_tokens"`
				} `json:"prefill_reuse"`
			} `json:"usage"`
		}
		if err := json.Unmarshal([]byte(d), &ev); err != nil {
			t.Fatalf("SSE data %q: %v", d, err)
		}
		if ev.Error != nil {
			r.err = ev.Error.Message
		}
		for _, c := range ev.Choices {
			text.WriteString(c.Delta.ReasoningContent + c.Delta.Content)
		}
		if u := ev.Usage; u != nil {
			r.completion = u.CompletionTokens
			if u.PrefillReuse != nil {
				r.hostReuse = u.PrefillReuse.HostTokens
			}
		}
	}
	r.text = text.String()
	return r
}

// TestServe_qwen4SnapshotRestoreAfterOtherConversations runs, through serve's HTTP handlers on one CUDA device, conversation A (long
// enough for a message-boundary prefix snapshot), two other conversations in the one slot, then A's next turn, which restores the
// snapshot. The reply must be a real one, byte for byte what a fresh server answers to the same messages, and served from the snapshot
// (its usage counts host-restored tokens), not from an error or a cold re-prefill. A restore the resident cannot continue from shows
// as a 200 whose stream carries an error event and no tokens.
func TestServe_qwen4SnapshotRestoreAfterOtherConversations(t *testing.T) {
	requireCUDADevice(t)
	dir := qwen4SnapServeCheckpoint(t)
	var long strings.Builder
	for i := 0; long.Len() < 2400; i++ {
		long.WriteString([]string{"alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta"}[(i*5+i/3)%8])
		long.WriteString([]string{" ", ", ", ". ", "\n"}[i%4])
	}
	user := func(s string) any { return map[string]any{"role": "user", "content": s} }
	asst := func(s string) any { return map[string]any{"role": "assistant", "content": s} }
	a1 := []any{user(long.String()), asst("Noted."), user("What is the first word?")}

	// A fresh server's replies: A's first turn, then A's second turn sent cold.
	fresh := newQwen4SnapServer(t, dir)
	r1 := fresh.chat(t, a1)
	if r1.err != "" || r1.completion == 0 {
		fresh.close()
		t.Fatalf("A's first turn on a fresh server: %+v", r1)
	}
	a2 := append(append([]any{}, a1...), asst(r1.text), user("And the last one?"))
	fresh.close()
	fresh = newQwen4SnapServer(t, dir)
	want := fresh.chat(t, a2)
	fresh.close()
	if want.err != "" || want.completion == 0 {
		t.Fatalf("A's second turn on a fresh server: %+v", want)
	}

	s := newQwen4SnapServer(t, dir)
	defer s.close()
	if got := s.chat(t, a1); got.text != r1.text || got.err != "" {
		t.Fatalf("A's first turn: %+v, a fresh server's %+v", got, r1)
	}
	var b strings.Builder
	for b.Len() < 846 {
		b.WriteString("Summarize this line of text for me please. ")
	}
	for _, m := range [][]any{{user(b.String())}, {user("Say hi.")}} {
		if r := s.chat(t, m); r.err != "" || r.completion == 0 {
			t.Fatalf("another conversation: %+v", r)
		}
	}
	got := s.chat(t, a2)
	t.Logf("A's second turn after two other conversations: %d tokens, %d restored from host, error %q; a fresh server: %d tokens",
		got.completion, got.hostReuse, got.err, want.completion)
	switch {
	case got.err != "" || got.completion == 0:
		t.Fatalf("A's second turn after two other conversations got no answer: %d tokens, error %q", got.completion, got.err)
	case got.text != want.text:
		t.Errorf("A's second turn after the restore %q differs from a fresh server's %q", got.text, want.text)
	case got.hostReuse == 0:
		t.Errorf("A's second turn restored nothing from host memory: the snapshot was declined or re-prefilled cold, so the restore is untested")
	}
}

// TestServe_qwen4ImageSnapshotRestore is TestServe_qwen4SnapshotRestoreAfterOtherConversations with image turns, on the micro image
// checkpoint served with -vision: a conversation's next turn, after other conversations used the one slot, restores its snapshot and
// answers byte for byte what a fresh server answers. An image conversation returning after a text one, and a text conversation
// returning right after an image one: the slot's m-RoPE block table (the triples the QSA indexer's keys rotate at) must be the
// returning conversation's after the restore, not the image conversation's.
func TestServe_qwen4ImageSnapshotRestore(t *testing.T) {
	requireCUDADevice(t)
	dir := qwen4SnapServeCheckpointOf(t, qwen4VLSrc, true)
	png, err := os.ReadFile(qwen4VLSrc + "/image.png")
	if err != nil {
		t.Fatal(err)
	}
	var long strings.Builder
	for i := 0; long.Len() < 2400; i++ {
		long.WriteString([]string{"alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta"}[(i*5+i/3)%8])
		long.WriteString([]string{" ", ", ", ". ", "\n"}[i%4])
	}
	user := func(s string) any { return map[string]any{"role": "user", "content": s} }
	asst := func(s string) any { return map[string]any{"role": "assistant", "content": s} }
	image := func(s string) any {
		return map[string]any{"role": "user", "content": []any{
			map[string]any{"type": "image_url", "image_url": map[string]any{"url": "data:image/png;base64," + base64.StdEncoding.EncodeToString(png)}},
			map[string]any{"type": "text", "text": s}}}
	}
	server := func() *qwen4SnapServer { return newQwen4SnapServer(t, dir, "-vision", dir, "-vision-device", "cpu") }
	imageConv := []any{image("What is this? " + long.String()), asst("Noted."), user("Describe it.")}
	textConv := []any{user(long.String()), asst("Noted."), user("What is the first word?")}
	var b strings.Builder
	for b.Len() < 846 {
		b.WriteString("Summarize this line of text for me please. ")
	}
	for _, tc := range []struct {
		name          string
		conv, between []any
		restores      bool // an image prompt is not served from a host snapshot: its turn re-prefills, so only its bytes are checked
	}{
		{"image after text", imageConv, textConv, false},
		{"text after image", textConv, imageConv, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			fresh := server()
			r1 := fresh.chat(t, tc.conv)
			fresh.close()
			if r1.err != "" || r1.completion == 0 {
				t.Fatalf("the first turn on a fresh server: %+v", r1)
			}
			next := append(append([]any{}, tc.conv...), asst(r1.text), user("And then?"))
			fresh = server()
			want := fresh.chat(t, next)
			fresh.close()
			if want.err != "" || want.completion == 0 {
				t.Fatalf("the second turn on a fresh server: %+v", want)
			}

			s := server()
			defer s.close()
			if got := s.chat(t, tc.conv); got.text != r1.text || got.err != "" {
				t.Fatalf("the first turn: %+v, a fresh server's %+v", got, r1)
			}
			for _, m := range [][]any{{user(b.String())}, tc.between} {
				if r := s.chat(t, m); r.err != "" || r.completion == 0 {
					t.Fatalf("another conversation: %+v", r)
				}
			}
			got := s.chat(t, next)
			t.Logf("the second turn after other conversations: %d tokens, %d restored from host, error %q; a fresh server: %d tokens",
				got.completion, got.hostReuse, got.err, want.completion)
			switch {
			case got.err != "" || got.completion == 0:
				t.Fatalf("the second turn got no answer: %d tokens, error %q", got.completion, got.err)
			case got.text != want.text:
				t.Errorf("the second turn after the restore %q differs from a fresh server's %q", got.text, want.text)
			case tc.restores && got.hostReuse == 0:
				t.Errorf("the second turn restored nothing from host memory, so the restore is untested")
			}
		})
	}
}

// TestKV7_optionKVDiskBytes_resident verifies CUDA KVSnapshotSpiller (MarshalKVSnapshot /
// UnmarshalKVSnapshot) and end-to-end local SSD spillover (Options.KVDiskBytes + KVDiskDir) on a
// 1-slot CUDA resident: an evicted host prefix snapshot spills to disk, promotes back on a later
// prefix hit, and yields the exact same greedy tokens as a cold run.
func TestKV7_optionKVDiskBytes_resident(t *testing.T) {
	const fx = "../../testdata/llama-attnfa-tiny"
	requireDeviceAndFixture(t, fx)
	dir := kv2WideFixture(t, fx, 4096)

	// 1. Direct MarshalKVSnapshot -> UnmarshalKVSnapshot -> RestoreKV round-trip and geometry check.
	t.Run("direct/marshal_unmarshal", func(t *testing.T) {
		g := kv2Load(t, dir, decoder.Options{ResidentKVSlots: 2, ResidentContext: 4096, KVPrecision: "f16"})
		const end = 192
		pre := g.toks(end+16, 51)
		g.fill(0, pre, 0, false)
		snap, err := g.r.SnapshotKV(0, end)
		if err != nil {
			t.Fatalf("SnapshotKV(0, %d): %v", end, err)
		}
		var wire bytes.Buffer
		if err := g.r.MarshalKVSnapshot(snap, &wire); err != nil {
			snap.Release()
			t.Fatalf("MarshalKVSnapshot: %v", err)
		}
		snap.Release()

		// Geometry mismatch must be rejected on unmarshal.
		g.r.ctxCap++
		if _, err := g.r.UnmarshalKVSnapshot(bytes.NewReader(wire.Bytes())); err == nil {
			g.r.ctxCap--
			t.Fatal("UnmarshalKVSnapshot accepted mismatched ctxCap")
		}
		g.r.ctxCap--

		rebuilt, err := g.r.UnmarshalKVSnapshot(&wire)
		if err != nil {
			t.Fatalf("UnmarshalKVSnapshot: %v", err)
		}
		defer rebuilt.Release()

		// Overwrite slot 0 with another sequence, restore rebuilt snapshot, and compare against slot 1 cold.
		g.fill(0, g.toks(256, 52), 0, false)
		g.fill(1, pre[:end], 0, false)
		if err := g.r.RestoreKV(rebuilt, 0, end); err != nil {
			t.Fatalf("RestoreKV(rebuilt): %v", err)
		}
		tail := g.toks(8, 53)
		want := g.fill(1, tail, end, false)
		got := g.fill(0, tail, end, false)
		if len(got) != len(want) {
			t.Fatalf("continuation length %d, want %d", len(got), len(want))
		}
		for i := range want {
			if !slices.Equal(got[i], want[i]) {
				t.Fatalf("continuation logits at step %d after spilled snapshot restore differ from cold slot", i)
			}
		}
	})

	// 2. End-to-end decoder.Load with KVHostBytes + KVDiskBytes + KVDiskDir on 1-slot CUDA.
	t.Run("e2e/disk_spill_and_promote", func(t *testing.T) {
		baseOpts := decoder.Options{ResidentKVSlots: 1, ResidentContext: 4096, KVPrecision: "f16"}

		// Reference cold run with snapshots disabled.
		ref := kv2Load(t, dir, baseOpts)
		pre := ref.toks(2432, 61)
		promptA := append(slices.Clone(pre), ref.toks(16, 62)...)
		promptB := ref.toks(2448, 63)
		promptA2 := append(slices.Clone(pre), ref.toks(40, 64)...)
		want, _ := kv2Generate(t, ref.m, promptA2, 6)

		// Measure one snapshot's host bytes so KVHostBytes holds one snapshot and spills the second.
		probeOpts := baseOpts
		probeOpts.KVHostBytes = 1 << 28
		probe := kv2Load(t, dir, probeOpts)
		kv2Generate(t, probe.m, promptA, 2)
		probeSt, ok := probe.m.KVSnapshotStats()
		if !ok || probeSt.Used <= 0 {
			t.Fatalf("VOID: probe snapshot not taken: ok=%v stats=%+v", ok, probeSt)
		}
		oneSnap := probeSt.Used

		spillOpts := baseOpts
		spillOpts.KVHostBytes = oneSnap + oneSnap/2
		spillOpts.KVDiskBytes = 64 << 20
		spillOpts.KVDiskDir = t.TempDir()
		g := kv2Load(t, dir, spillOpts)

		kv2Generate(t, g.m, promptA, 2)
		kv2Generate(t, g.m, promptB, 2)
		stMid, _ := g.m.KVSnapshotStats()
		if stMid.Spilled < 1 || stMid.DiskHeld < 1 {
			t.Fatalf("expected promptA snapshot to spill to disk after promptB: stats=%+v", stMid)
		}

		got, gen := kv2Generate(t, g.m, promptA2, 6)
		stEnd, _ := g.m.KVSnapshotStats()
		if stEnd.DiskPromoted < 1 || stEnd.Restored < 1 || gen.KVSnapRestored != 2432 {
			t.Fatalf("expected disk promotion and 2432-row restore: stats=%+v restored=%d", stEnd, gen.KVSnapRestored)
		}
		if !slices.Equal(got, want) {
			t.Fatalf("reply after disk-promoted restore = %v, want %v", got, want)
		}
	})
}
