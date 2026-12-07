//go:build cuda

package eg2cuda

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/townsendmerino/goinfer/embeddinggemma2"
)

// deviceTokens is the longest input the CUDA tower's attention covers on google/embeddinggemma-2 (sliding_window+1),
// the limit a server sets so every text input runs on the device.
const deviceTokens = 513

// realCUDAEncoder loads the real google/embeddinggemma-2 (GOINFER_EG2_DIR, default ~/models/embeddinggemma-2) on the
// CUDA accelerator with its text limit at deviceTokens, or skips without GOINFER_EG2_REAL=1. The accelerator closes
// at the end of the test.
func realCUDAEncoder(tb testing.TB) *embeddinggemma2.Encoder {
	tb.Helper()
	if os.Getenv("GOINFER_EG2_REAL") != "1" {
		tb.Skip("set GOINFER_EG2_REAL=1 (loads the real checkpoint)")
	}
	dir := os.Getenv("GOINFER_EG2_DIR")
	if dir == "" {
		home, _ := os.UserHomeDir()
		dir = filepath.Join(home, "models", "embeddinggemma-2")
	}
	if strings.HasPrefix(dir, "/Volumes/") || strings.HasPrefix(dir, "/srv/models") {
		tb.Fatalf("%s is on the archive, not the bench set (CLAUDE.md)", dir)
	}
	e, err := embeddinggemma2.LoadEncoder(dir)
	if err != nil {
		tb.Fatal(err)
	}
	if err := e.SetMaxTokens(deviceTokens); err != nil {
		tb.Fatal(err)
	}
	register(tb)
	acc, err := e.UseAccelerator("cuda")
	if err != nil {
		tb.Fatal(err)
	}
	tb.Cleanup(func() { _ = acc.Close() })
	return e
}

// passages cuts the committed golden texts' words into n passages, passage i taking words(i) words, cycling through
// the corpus.
func passages(tb testing.TB, n int, words func(i int) int) []string {
	tb.Helper()
	raw, err := os.ReadFile("../../../../testdata/embeddinggemma2-real/golden.json")
	if err != nil {
		tb.Fatal(err)
	}
	var g struct {
		Items []struct {
			Text string `json:"text"`
		} `json:"items"`
	}
	if err := json.Unmarshal(raw, &g); err != nil {
		tb.Fatal(err)
	}
	var corpus []string
	for _, it := range g.Items {
		corpus = append(corpus, strings.Fields(it.Text)...)
	}
	out := make([]string, n)
	at := 0
	for i := range out {
		w := make([]string, words(i))
		for j := range w {
			w[j] = corpus[at%len(corpus)]
			at++
		}
		out[i] = strings.Join(w, " ")
	}
	return out
}

// TestReal_batchEqualsAlone: on the real checkpoint and the CUDA accelerator, a batch of 32 inputs of mixed lengths
// (4 to ~500 tokens) under alternating query and document prompts gives each input the vector and token count it gets
// alone, to cosine 0.99999 and max |diff| 1e-4 (the GEMM kernel a row count picks may sum in another order); and
// EncodeTasksTruncated over passages cut at the device limit gives each the vector it gets alone.
//
//	GOINFER_EG2_REAL=1 go test -tags cuda -count=1 -run '^TestReal_batchEqualsAlone$' -v ./backend/cuda/internal/eg2cuda/
func TestReal_batchEqualsAlone(t *testing.T) {
	e := realCUDAEncoder(t)
	texts := passages(t, 32, func(i int) int { return 2 + (i*53)%330 })
	isQ := make([]bool, len(texts))
	for i := range texts {
		isQ[i] = i%2 == 1
		for e.CountTokens(texts[i], isQ[i]) == 0 { // over the limit: drop words until it fits
			texts[i] = texts[i][:strings.LastIndexByte(texts[i], ' ')]
		}
	}
	check := func(what string, i int, got, want []float32, gotN, wantN int) {
		c, d := eg2Cos(got, want), eg2MaxDiff(got, want)
		fmt.Fprintf(os.Stderr, "[eg2b] %s input %2d: %3d tokens, cosine %.9f, max |diff| %.3g\n", what, i, gotN, c, d)
		if gotN != wantN || c < 0.99999 || d > 1e-4 {
			t.Errorf("%s input %d: %d tokens (alone %d), cosine %.9f, max |diff| %.3g to it alone", what, i, gotN, wantN, c, d)
		}
	}
	vecs, counts, err := e.EncodeBatchCounted(texts, isQ, 0)
	if err != nil {
		t.Fatal(err)
	}
	for i, txt := range texts {
		prompt := "document"
		if isQ[i] {
			prompt = "query"
		}
		want, n, err := e.EmbedText(txt, prompt)
		if err != nil {
			t.Fatal(err)
		}
		check("mixed", i, vecs[i], want, counts[i], n)
	}
	long := passages(t, 8, func(i int) int { return 300 + 40*i })
	tv, tc, err := e.EncodeTasksTruncated(long, "document")
	if err != nil {
		t.Fatal(err)
	}
	for i := range long {
		want, n, err := e.EncodeTasksTruncated(long[i:i+1], "document")
		if err != nil {
			t.Fatal(err)
		}
		check("truncated", i, tv[i], want[0], tc[i], n[0])
	}
}

// BenchmarkReal_batch times 32 passages embedded one request at a time (batch1) against one request of 32
// (batch32), on the real checkpoint and the CUDA accelerator, through EncodeTasksTruncated as a server calls it, at
// four lengths: passages of 10 to 40 words, 20 to 80 words, 125 words, and long ones (cut at the device limit). It
// reports passages/s and the tokens per passage.
//
//	GOINFER_EG2_REAL=1 go test -tags cuda -count=1 -run '^$' -bench '^BenchmarkReal_batch$' -benchtime 5x -v ./backend/cuda/internal/eg2cuda/
func BenchmarkReal_batch(b *testing.B) {
	e := realCUDAEncoder(b)
	sets := []struct {
		name  string
		texts []string
	}{
		{"short", passages(b, 32, func(i int) int { return 10 + (i*29)%31 })},
		{"mid", passages(b, 32, func(i int) int { return 20 + (i*29)%61 })},
		{"half", passages(b, 32, func(i int) int { return 125 })},
		{"long", passages(b, 32, func(i int) int { return 600 })},
	}
	for _, s := range sets {
		var tokens int
		if _, counts, err := e.EncodeTasksTruncated(s.texts, "document"); err != nil { // also warms the device
			b.Fatal(err)
		} else {
			for _, n := range counts {
				tokens += n
			}
		}
		for _, batch := range []int{1, 32} {
			b.Run(fmt.Sprintf("%s/batch%d", s.name, batch), func(b *testing.B) {
				t0 := time.Now()
				for b.Loop() {
					for lo := 0; lo < len(s.texts); lo += batch {
						if _, _, err := e.EncodeTasksTruncated(s.texts[lo:min(lo+batch, len(s.texts))], "document"); err != nil {
							b.Fatal(err)
						}
					}
				}
				secs := time.Since(t0).Seconds()
				b.ReportMetric(float64(b.N*len(s.texts))/secs, "passages/s")
				b.ReportMetric(math.Round(float64(tokens)/float64(len(s.texts))), "tokens/passage")
			})
		}
	}
}

// TestReal_batch is the batched forward's speed bar on the real checkpoint (GOINFER_EG2_DIR, default ~/models/embeddinggemma-2):
// the encoder on the CUDA accelerator, every text input held to 513 tokens as the server holds it, embeds 32 short
// passages of mixed lengths, half queries and half documents, in one EncodeBatchCounted call:
//
//   - each vector at cosine >= 0.99999 with the same input through EmbedText alone;
//
//   - each token count the one EmbedText reports;
//
//   - the batch at least 3x faster than the 32 single calls (the best of 3 timings of each, after a warm-up).
//
//     GOINFER_EG2_REAL=1 go test -tags 'cuda goinfer_testhooks' -count=1 -run '^TestReal_batch$' -v ./backend/cuda/internal/eg2cuda/
func TestReal_batch(t *testing.T) {
	if os.Getenv("GOINFER_EG2_REAL") != "1" {
		t.Skip("set GOINFER_EG2_REAL=1 (loads the real checkpoint)")
	}
	home, _ := os.UserHomeDir()
	dir := os.Getenv("GOINFER_EG2_DIR")
	if dir == "" {
		dir = filepath.Join(home, "models", "embeddinggemma-2")
	}
	if strings.HasPrefix(dir, "/Volumes/") || strings.HasPrefix(dir, "/srv/models") {
		t.Fatalf("%s is on the archive, not the bench set (CLAUDE.md)", dir)
	}
	raw, err := os.ReadFile("../../../../testdata/embeddinggemma2-real/golden.json")
	if err != nil {
		t.Fatal(err)
	}
	var g struct {
		Items []struct {
			Text string `json:"text"`
			IDs  []int  `json:"ids"`
		} `json:"items"`
	}
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatal(err)
	}
	// Short passages: the golden texts under 400 tokens, repeated in turn to make 32.
	var short []string
	for _, it := range g.Items {
		if len(it.IDs) < 400 {
			short = append(short, it.Text)
		}
	}
	if len(short) < 8 {
		t.Fatalf("only %d golden texts under 400 tokens", len(short))
	}
	const n = 32
	texts := make([]string, n)
	queries := make([]bool, n)
	for i := range texts {
		texts[i] = short[i%len(short)]
		queries[i] = i%2 == 0
	}
	e, err := embeddinggemma2.LoadEncoder(dir)
	if err != nil {
		t.Fatal(err)
	}
	if err := e.SetMaxTokens(513); err != nil {
		t.Fatal(err)
	}
	register(t)
	acc, err := e.UseAccelerator("cuda")
	if err != nil {
		t.Fatal(err)
	}
	defer acc.Close()
	prompt := func(q bool) string {
		if q {
			return "query"
		}
		return "document"
	}
	singles := func() ([][]float32, []int, error) {
		vs, ns := make([][]float32, n), make([]int, n)
		for i, text := range texts {
			v, c, err := e.EmbedText(text, prompt(queries[i]))
			if err != nil {
				return nil, nil, err
			}
			vs[i], ns[i] = v, c
		}
		return vs, ns, nil
	}
	want, wantN, err := singles()
	if err != nil {
		t.Fatal(err)
	}
	got, gotN, err := e.EncodeBatchCounted(texts, queries, 0)
	if err != nil {
		t.Fatal(err)
	}
	tokens := 0
	for i := range texts {
		tokens += wantN[i]
		if gotN[i] != wantN[i] {
			t.Errorf("input %d: count %d, alone %d", i, gotN[i], wantN[i])
		}
		if c := eg2Cos(got[i], want[i]); c < 0.99999 {
			t.Errorf("input %d (%d tokens, query %v): cosine %.7f with the input alone", i, wantN[i], queries[i], c)
		}
	}
	best := func(f func() error) time.Duration {
		d := time.Duration(math.MaxInt64)
		for range 3 {
			s := time.Now()
			if err := f(); err != nil {
				t.Fatal(err)
			}
			d = min(d, time.Since(s))
		}
		return d
	}
	ds := best(func() error { _, _, err := singles(); return err })
	db := best(func() error { _, _, err := e.EncodeBatchCounted(texts, queries, 0); return err })
	speed := ds.Seconds() / db.Seconds()
	fmt.Fprintf(os.Stderr, "[eg2b] RESULT %d inputs, %d tokens: singles %.3f s (%.1f inputs/s), batch %.3f s (%.1f inputs/s), %.2fx\n",
		n, tokens, ds.Seconds(), n/ds.Seconds(), db.Seconds(), n/db.Seconds(), speed)
	if speed < 3 {
		t.Errorf("a batch of %d is %.2fx the single calls; want at least 3x", n, speed)
	}
}
