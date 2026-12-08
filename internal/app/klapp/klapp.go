// Package klapp is goinfer-kl (#31): it scores a model's next-token distributions against a llama.cpp KL-divergence
// base file (`llama-perplexity --kl-divergence-base`, usually written from the BF16 model) and prints what
// `llama-perplexity --kl-divergence` prints, so goinfer's loads and llama.cpp's quantizations are measured on one scale.
//
//	goinfer-kl -model MODEL.gguf -base BASE.bin [-backend cuda] [-quant int4] [-kv-precision ...] [-bos ID] [-chunks N]
//
// The load mirrors a server's: -backend, -quant and -kv-precision become the decoder.Options of the same names, and every
// GOINFER_* variable in the environment is passed as a knob (GOINFER_CUDA_SPLIT and the rest), so a model is scored as
// it is served. Each chunk of the base file runs once (decoder.Model.PromptHiddenAll), and the LM head, copied from the
// model (OutputEmbeddingRow), is applied to positions n_ctx/2 .. n_ctx-2, as llama.cpp scores them. The copy is checked
// against the model's own head on the first chunk and the run refused if they disagree. With -bos, each chunk's first token is replaced by that id while it runs, as
// llama.cpp does for a vocabulary that adds BOS; the default replaces nothing (Qwen-family models add none).
package klapp

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"os/signal"
	"strings"
	"time"

	"github.com/townsendmerino/aikit/v2/linalg"

	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/internal/kld"
)

// Main runs goinfer-kl with os.Args and exits.
func Main() {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	if err := Run(ctx, os.Args[1:], os.Environ(), os.Stdout, os.Stderr); err != nil {
		fmt.Fprintln(os.Stderr, "goinfer-kl:", err)
		if errors.Is(err, flag.ErrHelp) {
			os.Exit(2)
		}
		os.Exit(1)
	}
}

// Run is Main with its inputs explicit.
func Run(ctx context.Context, args, environ []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("goinfer-kl", flag.ContinueOnError)
	fs.SetOutput(stderr)
	model := fs.String("model", "", "the model to score: a .gguf file, a checkpoint directory or a .giw bundle")
	base := fs.String("base", "", "the llama.cpp KL-divergence base file (llama-perplexity --kl-divergence-base)")
	backend := fs.String("backend", "cpu", "decoder backend: cpu, cuda, metal, webgpu or auto (a GPU backend must be compiled in)")
	quant := fs.String("quant", "", "resident weight precision (decoder.Options.Quant): \"\" (f32), int8, int8int8, int4, int4mix")
	kvPrec := fs.String("kv-precision", "", "KV cache precision (decoder.Options.KVPrecision); \"\" is goinfer's default")
	bos := fs.Int("bos", -1, "replace each chunk's first token with this id while it runs, as llama.cpp does when the vocabulary adds BOS (-1: none)")
	chunks := fs.Int("chunks", 0, "score only the first N chunks (0: all)")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *model == "" || *base == "" {
		fs.Usage()
		return fmt.Errorf("-model and -base are required")
	}

	f, err := os.Open(*base)
	if err != nil {
		return err
	}
	defer f.Close()
	rd, err := kld.NewReader(f)
	if err != nil {
		return err
	}

	opts := decoder.Options{
		Backend:         *backend,
		Quant:           *quant,
		KVPrecision:     *kvPrec,
		DirectLoad:      true,
		RequireBackend:  *backend != "cpu" && *backend != "auto",
		ResidentContext: rd.NCtx,
	}
	if k := knobs(environ); len(k) > 0 {
		opts.Knobs = &k
	}
	t0 := time.Now()
	m, err := decoder.Load(*model, opts)
	if err != nil {
		return fmt.Errorf("load %s: %w", *model, err)
	}
	defer m.Close()
	fmt.Fprintf(stderr, "goinfer-kl: loaded %s in %s: backend %s, %s\n", *model, time.Since(t0).Round(time.Millisecond), m.EffectiveBackend(), m.DecodePath())
	return score(ctx, m, rd, *bos, *chunks, stdout, stderr)
}

// knobs are the environment's GOINFER_* variables, as a server passes its backend options (decoder ignores names that
// are not its knobs).
func knobs(environ []string) decoder.Knobs {
	k := decoder.Knobs{}
	for _, kv := range environ {
		if name, v, ok := strings.Cut(kv, "="); ok && strings.HasPrefix(name, "GOINFER_") {
			k[name] = v
		}
	}
	return k
}

// Model is the public decoder.Model API goinfer-kl uses: nothing added to decoder for it. PromptHiddenAll gives the
// final-normed hidden state at every position (on a resident backend, the whole prompt in one device pass); the LM head
// is applied here from OutputEmbeddingRow's rows, as loaded. PromptLogitsMany, the model's own head, checks that copy.
type Model interface {
	PromptHiddenAll(ctx context.Context, prompt []int) ([][]float32, error)
	PromptLogitsMany(ctx context.Context, prompts [][]int) ([][]float32, error)
	OutputEmbeddingRow(id int, dst []float32) error
	HiddenSize() int
}

// headRows rows go through the head at once: the head is read once per block, not once per row (per row, a 248k-row head
// made a 27B's 255-position chunk take over a minute), and the block's logits stay ~32 MB.
const headRows = 32

// headCheckTol is how far (relative L2) the head copy's logits may sit from the model's own at the check position. A
// resident model's head runs on the device in its own precision, so the two are close, not equal; a softcap or logit
// scale this copy does not apply moves them far more.
const headCheckTol = 0.05

// head copies the LM head's first vocab rows (vocab x hidden f32).
func head(m Model, vocab int) ([]float32, error) {
	hidden := m.HiddenSize()
	h := make([]float32, vocab*hidden)
	for id := range vocab {
		if err := m.OutputEmbeddingRow(id, h[id*hidden:(id+1)*hidden]); err != nil {
			return nil, fmt.Errorf("LM head row %d: %w", id, err)
		}
	}
	return h, nil
}

// logits applies the head to rows (each hidden wide), headRows at a time, calling fn with each row's logits.
func logits(hd []float32, vocab, hidden int, rows [][]float32, fn func(i int, lg []float32) error) error {
	block := min(headRows, len(rows))
	in, out := make([]float32, block*hidden), make([]float32, block*vocab)
	for lo := 0; lo < len(rows); lo += block {
		n := min(block, len(rows)-lo)
		for i := range n {
			copy(in[i*hidden:(i+1)*hidden], rows[lo+i])
		}
		linalg.MatmulBT(in[:n*hidden], hd, out[:n*vocab], n, hidden, vocab)
		for i := range n {
			if err := fn(lo+i, out[i*vocab:(i+1)*vocab]); err != nil {
				return err
			}
		}
	}
	return nil
}

// relL2 is |a-b| / |b|.
func relL2(a, b []float32) float64 {
	var d, n float64
	for i := range a {
		e := float64(a[i]) - float64(b[i])
		d, n = d+e*e, n+float64(b[i])*float64(b[i])
	}
	return math.Sqrt(d / n)
}

func score(ctx context.Context, m Model, rd *kld.Reader, bos, maxChunks int, stdout, stderr io.Writer) error {
	n := rd.NChunk
	if maxChunks > 0 {
		n = min(n, maxChunks)
	}
	hidden, first := m.HiddenSize(), rd.First()
	hd, err := head(m, rd.NVocab)
	if err != nil {
		return err
	}
	var st kld.Stats
	ids := make([]int, rd.NCtx)
	lgs := make([][]float32, rd.Scored())
	t0 := time.Now()
	for c := range n {
		for i, t := range rd.ChunkTokens(c) {
			ids[i] = int(t)
		}
		if bos >= 0 {
			ids[0] = bos
		}
		prompt := ids[:rd.NCtx-1] // the last token is only ever predicted
		rows, err := m.PromptHiddenAll(ctx, prompt)
		if err != nil {
			return fmt.Errorf("chunk %d: %w", c, err)
		}
		if len(rows) != len(prompt) {
			return fmt.Errorf("chunk %d: %d hidden rows for %d tokens", c, len(rows), len(prompt))
		}
		if err := logits(hd, rd.NVocab, hidden, rows[first:], func(i int, lg []float32) error {
			lgs[i] = append(lgs[i][:0], lg...)
			return nil
		}); err != nil {
			return err
		}
		if c == 0 { // the head copy against the model's own head, at the chunk's last position
			own, err := m.PromptLogitsMany(ctx, [][]int{prompt})
			if err != nil {
				return fmt.Errorf("head check: %w", err)
			}
			if len(own) != 1 || len(own[0]) < rd.NVocab {
				return fmt.Errorf("head check: the model gave %d logit rows", len(own))
			}
			d := relL2(lgs[len(lgs)-1], own[0][:rd.NVocab])
			fmt.Fprintf(stderr, "goinfer-kl: head check: this copy's logits within %.2g of the model's own (allowed %.2g)\n", d, headCheckTol)
			if d > headCheckTol {
				return fmt.Errorf("head check: logits %.3g from the model's own (relative L2), over %.3g: this family's head applies something (a softcap, a logit scale) the copy does not, so its scores would be wrong", d, headCheckTol)
			}
		}
		toks := rd.ChunkTokens(c)
		if _, err := rd.Chunk(func(i int, row kld.Row) error {
			st.Add(lgs[i], row, int(toks[first+i+1]))
			return nil
		}); err != nil {
			return err
		}
		fmt.Fprintf(stderr, "goinfer-kl: chunk %d/%d, %d positions, %s\n", c+1, n, st.Count(), time.Since(t0).Round(time.Second))
	}
	return st.Report().Write(stdout)
}
