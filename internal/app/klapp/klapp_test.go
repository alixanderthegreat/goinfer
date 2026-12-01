package klapp

import (
	"bytes"
	"context"
	"fmt"
	"math"
	"path/filepath"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/internal/kld"
	"github.com/townsendmerino/goinfer/internal/testpath"
)

const nCtx, nVocab, nChunk, nHidden = 12, 9, 3, 6

// hiddenAt and headRow are the fake model: its final-normed hidden state at position pos of prompt, and its LM head.
// truth (their product) writes the fixture base, so scoring the base against the same model gives KL ~0.
func hiddenAt(prompt []int, pos int) []float32 {
	h := make([]float32, nHidden)
	for j := range h {
		h[j] = float32(math.Sin(float64(prompt[pos]*5+pos*3+j*7))) * 2
	}
	return h
}

func headRow(id int) []float32 {
	r := make([]float32, nHidden)
	for j := range r {
		r[j] = float32(math.Cos(float64(id*11+j*3))) * 1.5
	}
	return r
}

func truth(prompt []int, pos int) []float32 {
	h, l := hiddenAt(prompt, pos), make([]float32, nVocab)
	for v := range l {
		for j, x := range headRow(v) {
			l[v] += x * h[j]
		}
	}
	return l
}

type fakeModel struct {
	prompts [][]int
	softcap float32 // non-zero: the model's own head caps its logits, which the copy does not
}

func (f *fakeModel) PromptHiddenAll(_ context.Context, prompt []int) ([][]float32, error) {
	f.prompts = append(f.prompts, append([]int(nil), prompt...))
	rows := make([][]float32, len(prompt))
	for p := range prompt {
		rows[p] = hiddenAt(prompt, p)
	}
	return rows, nil
}

func (f *fakeModel) PromptLogitsMany(_ context.Context, prompts [][]int) ([][]float32, error) {
	out := make([][]float32, len(prompts))
	for i, p := range prompts {
		out[i] = truth(p, len(p)-1)
		if f.softcap > 0 {
			for v := range out[i] {
				out[i][v] = f.softcap * float32(math.Tanh(float64(out[i][v]/f.softcap)))
			}
		}
	}
	return out, nil
}

func (f *fakeModel) OutputEmbeddingRow(id int, dst []float32) error { copy(dst, headRow(id)); return nil }
func (f *fakeModel) HiddenSize() int                               { return nHidden }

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
			if len(p) != nCtx-1 {
				t.Errorf("chunk %d: %d tokens, want %d", c, len(p), nCtx-1)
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

// TestScore_refusesAHeadItCannotCopy: when the model's own head does something the copy does not (here a softcap), the
// head check stops the run before a number is printed.
func TestScore_refusesAHeadItCannotCopy(t *testing.T) {
	var out, log bytes.Buffer
	err := score(context.Background(), &fakeModel{softcap: 1}, base(t, -1), -1, 0, &out, &log)
	if err == nil || !strings.Contains(err.Error(), "head check") || out.Len() != 0 {
		t.Errorf("err %v, output %q; want the head check's refusal and no report", err, out.String())
	}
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

// TestHeadCopy_matchesTheModel: on the tiny Qwen3.5 fixture, the head copied from OutputEmbeddingRow, applied to
// PromptHiddenAll's rows, gives at every position the logits the model's own head gives there (PromptLogitsMany on the
// prompt up to that position). f32 to 1e-5; int4's own head quantizes its activations to int8, so 2e-2.
func TestHeadCopy_matchesTheModel(t *testing.T) {
	dir := filepath.Join(testpath.Root(t), "decoder", "testdata", "qwen3_5-tiny-normw")
	for _, tc := range []struct {
		quant string
		tol   float64
	}{{"", 1e-5}, {"int4", 2e-2}} {
		m, err := decoder.Load(dir, decoder.Options{Quant: tc.quant})
		if err != nil {
			t.Fatal(err)
		}
		vocab := m.Config().VocabSize
		hd, err := head(m, vocab)
		if err != nil {
			t.Fatal(err)
		}
		prompt := make([]int, 24)
		for i := range prompt {
			prompt[i] = (i*37 + 11) % vocab
		}
		rows, err := m.PromptHiddenAll(context.Background(), prompt)
		if err != nil {
			t.Fatal(err)
		}
		worst := 0.0
		err = logits(hd, vocab, m.HiddenSize(), rows, func(p int, lg []float32) error {
			own, err := m.PromptLogitsMany(context.Background(), [][]int{prompt[:p+1]})
			if err != nil {
				return err
			}
			worst = max(worst, relL2(lg, own[0][:vocab]))
			return nil
		})
		if err != nil {
			t.Fatal(err)
		}
		if worst > tc.tol {
			t.Errorf("quant %q: worst position %g from the model's own logits, want <= %g", tc.quant, worst, tc.tol)
		}
		_ = m.Close()
	}
}
