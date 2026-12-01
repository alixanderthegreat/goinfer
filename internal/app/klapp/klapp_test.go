package klapp

import (
	"bytes"
	"context"
	"fmt"
	"math"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/internal/kld"
)

const nCtx, nVocab, nChunk = 12, 9, 3

// truth is the "model": the logits at position pos of a chunk whose tokens are ids. A fixture base is written from it,
// and fakeModel scores with it, so scoring the base against the same model must give KL ~0 and PPL(Q) = PPL(base).
func truth(ids []int, pos int) []float32 {
	l := make([]float32, nVocab)
	for v := range l {
		l[v] = float32(math.Sin(float64(ids[pos]*5+pos*3+v*7))) * 4
	}
	l[(ids[pos]+pos)%nVocab] = 9
	return l
}

type fakeModel struct {
	prompts [][]int
	froms   []int
}

func (f *fakeModel) Score(_ context.Context, prompt []int, from int, fn func(int, []float32) error) error {
	f.prompts = append(f.prompts, append([]int(nil), prompt...))
	f.froms = append(f.froms, from)
	for p := from; p < len(prompt); p++ {
		if err := fn(p, truth(prompt, p)); err != nil {
			return err
		}
	}
	return nil
}

func base(t *testing.T, bos int) *kld.Reader {
	t.Helper()
	h := kld.Header{NCtx: nCtx, NVocab: nVocab, NChunk: nChunk}
	toks := make([]int32, nCtx*nChunk)
	for i := range toks {
		toks[i] = int32((i*5 + 2) % nVocab)
	}
	var buf bytes.Buffer
	w, err := kld.NewWriter(&buf, h, toks)
	if err != nil {
		t.Fatal(err)
	}
	for c := range nChunk {
		ids := make([]int, nCtx)
		for i := range ids {
			ids[i] = int(toks[c*nCtx+i])
		}
		if bos >= 0 {
			ids[0] = bos
		}
		for p := h.First(); p < nCtx-1; p++ {
			if err := w.WriteRow(truth(ids, p)); err != nil {
				t.Fatal(err)
			}
		}
	}
	if err := w.Flush(); err != nil {
		t.Fatal(err)
	}
	r, err := kld.NewReader(&buf)
	if err != nil {
		t.Fatal(err)
	}
	return r
}

func report(t *testing.T, out string, key string) float64 {
	t.Helper()
	for _, line := range strings.Split(out, "\n") {
		if strings.HasPrefix(line, key) {
			var v float64
			if _, err := fmt.Sscan(strings.TrimSpace(strings.TrimPrefix(line, key)), &v); err != nil {
				t.Fatalf("%q: %v", line, err)
			}
			return v
		}
	}
	t.Fatalf("no %q line in\n%s", key, out)
	return 0
}

// TestScore_alignsWithTheBase: every chunk runs once, without its last token, scored from n_ctx/2, and each position is
// paired with the base row and the token after it, so the same model scores KL ~0, the same top everywhere, and
// PPL(Q) = PPL(base). An off-by-one in either pairing breaks all three.
func TestScore_alignsWithTheBase(t *testing.T) {
	for _, bos := range []int{-1, 4} {
		m := &fakeModel{}
		var out, log bytes.Buffer
		if err := score(context.Background(), m, base(t, bos), bos, 0, &out, &log); err != nil {
			t.Fatal(err)
		}
		if len(m.prompts) != nChunk {
			t.Fatalf("bos %d: %d chunks run, want %d", bos, len(m.prompts), nChunk)
		}
		for c, p := range m.prompts {
			if len(p) != nCtx-1 || m.froms[c] != nCtx/2 {
				t.Errorf("chunk %d: %d tokens from %d, want %d from %d", c, len(p), m.froms[c], nCtx-1, nCtx/2)
			}
			if want := (c*nCtx*5 + 2) % nVocab; bos < 0 && p[0] != want || bos >= 0 && p[0] != bos {
				t.Errorf("bos %d, chunk %d: first token %d", bos, c, p[0])
			}
		}
		o := out.String()
		if k := report(t, o, "Mean    KLD:"); math.Abs(k) > 1e-5 {
			t.Errorf("bos %d: KLD %g, want ~0\n%s", bos, k, o)
		}
		if s := report(t, o, "Same top p:"); s != 100 {
			t.Errorf("bos %d: same top %g%%, want 100", bos, s)
		}
		if q, b := report(t, o, "Mean PPL(Q)                   :"), report(t, o, "Mean PPL(base)                :"); math.Abs(q/b-1) > 1e-4 {
			t.Errorf("bos %d: PPL(Q) %g, PPL(base) %g", bos, q, b)
		}
		// The absolute anchor: the same model on both sides cannot show a wrong next token (it moves both PPLs alike), the
		// perplexity computed here from the true next tokens can.
		if q, want := report(t, o, "Mean PPL(Q)                   :"), wantPPL(m.prompts); math.Abs(q/want-1) > 1e-4 {
			t.Errorf("bos %d: PPL(Q) %g, want %g from each position's next token", bos, q, want)
		}
	}
}

// wantPPL is the perplexity of truth over the scored positions of prompts (each chunk without its last token): position
// p predicts the chunk's token p+1, which for the last scored position is the token the prompt left off.
func wantPPL(prompts [][]int) float64 {
	var nll float64
	n := 0
	for c, p := range prompts {
		full := append(append([]int(nil), p...), (((c+1)*nCtx-1)*5+2)%nVocab)
		for pos := nCtx / 2; pos < nCtx-1; pos++ {
			l := truth(full, pos)
			var z float64
			for _, v := range l {
				z += math.Exp(float64(v))
			}
			nll += math.Log(z) - float64(l[full[pos+1]])
			n++
		}
	}
	return math.Exp(nll / float64(n))
}

// TestScore_chunkLimit: -chunks N scores the first N chunks only.
func TestScore_chunkLimit(t *testing.T) {
	m := &fakeModel{}
	var out, log bytes.Buffer
	if err := score(context.Background(), m, base(t, -1), -1, 2, &out, &log); err != nil {
		t.Fatal(err)
	}
	if len(m.prompts) != 2 || !strings.Contains(out.String(), "Same top p") {
		t.Errorf("%d chunks run, want 2", len(m.prompts))
	}
}

// TestKnobs: the environment's GOINFER_* variables become knobs; nothing else does.
func TestKnobs(t *testing.T) {
	k := knobs([]string{"GOINFER_CUDA_SPLIT=even", "HOME=/x", "GOINFER_PREFILL_CHUNK=256", "NOT_GOINFER_X=1"})
	if len(k) != 2 || k["GOINFER_CUDA_SPLIT"] != "even" || k["GOINFER_PREFILL_CHUNK"] != "256" {
		t.Errorf("knobs %v", k)
	}
}

// TestRun_needsModelAndBase: the two inputs are required.
func TestRun_needsModelAndBase(t *testing.T) {
	var out, log bytes.Buffer
	if err := Run(context.Background(), []string{"-model", "x.gguf"}, nil, &out, &log); err == nil {
		t.Error("no -base: no error")
	}
}
