// Package klapp is goinfer-kl (#31): it scores a model's next-token distributions against a llama.cpp KL-divergence
// base file (`llama-perplexity --kl-divergence-base`, usually written from the BF16 model) and prints what
// `llama-perplexity --kl-divergence` prints, so goinfer's loads and llama.cpp's quantizations are measured on one scale.
//
//	goinfer-kl -model MODEL.gguf -base BASE.bin [-backend cuda] [-quant int4] [-kv-precision ...] [-bos ID] [-chunks N]
//
// The load mirrors a server's: -backend, -quant and -kv-precision become the decoder.Options of the same names, and every
// GOINFER_* variable in the environment is passed as a knob (GOINFER_CUDA_SPLIT and the rest), so a model is scored as
// it is served. Each chunk of the base file runs once through decoder.Model.Score; positions n_ctx/2 .. n_ctx-2 are
// scored, as llama.cpp scores them. With -bos, each chunk's first token is replaced by that id while it runs, as
// llama.cpp does for a vocabulary that adds BOS; the default replaces nothing (Qwen-family models add none).
package klapp

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/signal"
	"strings"
	"time"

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

// Scorer is the part of decoder.Model goinfer-kl uses, so the scoring loop can be tested without a model.
type Scorer interface {
	Score(ctx context.Context, prompt []int, from int, fn func(pos int, logits []float32) error) error
}

func score(ctx context.Context, m Scorer, rd *kld.Reader, bos, maxChunks int, stdout, stderr io.Writer) error {
	n := rd.NChunk
	if maxChunks > 0 {
		n = min(n, maxChunks)
	}
	var st kld.Stats
	ids := make([]int, rd.NCtx)
	logits := make([][]float32, rd.Scored())
	t0 := time.Now()
	for c := range n {
		for i, t := range rd.ChunkTokens(c) {
			ids[i] = int(t)
		}
		if bos >= 0 {
			ids[0] = bos
		}
		first := rd.First()
		// Score the chunk first (the logits for positions first .. n_ctx-2), then read its base rows and pair them.
		err := m.Score(ctx, ids[:rd.NCtx-1], first, func(pos int, lg []float32) error {
			if len(lg) < rd.NVocab {
				return fmt.Errorf("chunk %d pos %d: %d logits, the base's vocabulary is %d", c, pos, len(lg), rd.NVocab)
			}
			i := pos - first
			logits[i] = append(logits[i][:0], lg[:rd.NVocab]...)
			return nil
		})
		if err != nil {
			return fmt.Errorf("chunk %d: %w", c, err)
		}
		toks := rd.ChunkTokens(c)
		if _, err := rd.Chunk(func(i int, row kld.Row) error {
			st.Add(logits[i], row, int(toks[first+i+1]))
			return nil
		}); err != nil {
			return err
		}
		fmt.Fprintf(stderr, "goinfer-kl: chunk %d/%d, %d positions, %s\n", c+1, n, st.Count(), time.Since(t0).Round(time.Second))
	}
	return st.Report().Write(stdout)
}
