//go:build cuda && pending

package eg2cuda

// The device half of #96's spec: the CUDA accelerator runs many inputs in one forward (ForwardBatch), so the encoder's
// batch path (embeddinggemma2/batch_test.go) gets one device pass per batch instead of one per input. How the
// batch is laid out on the device is the implementation's choice: padded to the longest input with an attention mask,
// or packed with each input's attention kept to its own rows. Either way no input sees another, and padding changes
// nothing. TestTiny_batchMatchesSingle (batch_test.go) holds the device half's equality; this test, the speed bar on the
// real checkpoint, stays behind the pending tag until the batch meets it.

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

// TestReal_batch is #96's finish line on the real checkpoint (GOINFER_EG2_DIR, default ~/models/embeddinggemma-2):
// the encoder on the CUDA accelerator, every text input held to 513 tokens as the server holds it, embeds 32 short
// passages of mixed lengths, half queries and half documents, in one EncodeBatchCounted call:
//
//   - each vector at cosine >= 0.99999 with the same input through EmbedText alone;
//
//   - each token count the one EmbedText reports;
//
//   - the batch at least 3x faster than the 32 single calls (the best of 3 timings of each, after a warm-up).
//
//     GOINFER_EG2_REAL=1 go test -tags 'cuda goinfer_testhooks pending' -count=1 -run '^TestReal_batch$' -v ./backend/cuda/internal/eg2cuda/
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
