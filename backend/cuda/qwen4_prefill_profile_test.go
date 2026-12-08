//go:build cuda && goinfer_testhooks && linux

package cuda

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/townsendmerino/aikit/v2/mmap"
	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/tokenizer"
)

// TestQwen4PrefillProfile times a Qwen4-MoE model's batched prefill the way serve runs it: the whole model on one device, or the
// layer split GOINFER_CUDA_SPLIT asks for, its ranges pipelined. Each length runs in each arm three times: cold (the n-gram table's
// pages dropped from the page cache first), warm (the same prompt again) and profiled (each range's parts, with a stream sync
// between parts). It prints one line a cell and, with GOINFER_QWEN4_PROFILE_OUT, writes them as JSON lines.
//
//   - GOINFER_QWEN4_PROFILE_MODEL: the checkpoint (required; the test skips without it).
//   - GOINFER_QWEN4_PROFILE_LENS: prompt lengths, default 2048,10240,30720.
//   - GOINFER_QWEN4_PROFILE_ARMS: arms, default "before,after": before gathers the n-gram rows serially with no read-ahead and
//     pipelines a split at the per-pass cost a dense model has; after is the build's own. A suffix @W runs the arm's passes at W
//     rows (the pass-cost fit on one device).
//   - GOINFER_QWEN4_PROFILE_TEXT: a text file whose tokens (the checkpoint's tokenizer) make the prompt, repeated as needed;
//     without it the ids are a fixed pseudo-random walk over the vocabulary.
//   - GOINFER_QWEN4_PROFILE_CTX: the resident context, default the longest length plus 64.
//   - GOINFER_QWEN4_PROFILE_DEADLINE: a Unix time after which no further cell starts.
func TestQwen4PrefillProfile(t *testing.T) {
	path := os.Getenv("GOINFER_QWEN4_PROFILE_MODEL")
	if path == "" {
		t.Skip("GOINFER_QWEN4_PROFILE_MODEL is not set")
	}
	requireCUDADevice(t)
	lens := q4ProfileInts(t, "GOINFER_QWEN4_PROFILE_LENS", []int{2048, 10240, 30720})
	arms := strings.Split(cmpOr(os.Getenv("GOINFER_QWEN4_PROFILE_ARMS"), "before,after"), ",")
	deadline := time.Time{}
	if s := os.Getenv("GOINFER_QWEN4_PROFILE_DEADLINE"); s != "" {
		u, err := strconv.ParseInt(s, 10, 64)
		if err != nil {
			t.Fatal(err)
		}
		deadline = time.Unix(u, 0)
	}
	var out *os.File
	if p := os.Getenv("GOINFER_QWEN4_PROFILE_OUT"); p != "" {
		f, err := os.Create(p)
		if err != nil {
			t.Fatal(err)
		}
		defer f.Close()
		out = f
	}

	t0 := time.Now()
	ctxN := q4ProfileInts(t, "GOINFER_QWEN4_PROFILE_CTX", []int{slices.Max(lens) + 64})[0]
	m, err := decoder.Load(path, decoder.Options{Backend: "cuda", Quant: "int4", ResidentContext: ctxN})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	t.Logf("loaded in %v", time.Since(t0).Round(time.Second))
	var parts []*cudaResident
	var split *splitResident
	switch r := m.ResidentForwardForTest().(type) {
	case *cudaResident:
		parts = []*cudaResident{r}
	case *splitResident:
		split, parts = r, r.parts
	default:
		t.Fatalf("the model did not build a CUDA resident (got %T)", r)
	}
	for i, p := range parts {
		if p.q4 == nil {
			t.Fatalf("range %d is not a Qwen4-MoE resident", i)
		}
		t.Logf("range %d: layers %d-%d, pass width %d rows", i, p.part.lo, max(p.part.hi, len(p.layers))-1, p.prefillPassRows())
	}
	prefill := func(embs [][]float32) error {
		var err error
		if split != nil {
			_, err = split.PrefillLast(context.Background(), embs, 0)
		} else {
			_, err = parts[0].PrefillLast(context.Background(), embs, 0)
		}
		return err
	}
	reset := func() {
		if split != nil {
			split.Reset()
		} else {
			parts[0].Reset()
		}
	}

	_, _, _, _, _, _, vocab := m.Dims()
	ids := q4ProfileIDs(t, path, vocab, slices.Max(lens))
	t1 := time.Now()
	embs := make([][]float32, len(ids))
	for i, id := range ids {
		embs[i] = m.EmbedResidentForTest(id)
	}
	t.Logf("%d prompt rows embedded on the host in %v", len(ids), time.Since(t1).Round(time.Millisecond))

	widths := make([]int, len(parts))
	for i, p := range parts {
		widths[i] = p.prefillWidth
	}
	for _, n := range lens {
		for _, arm := range arms {
			name, w, _ := strings.Cut(arm, "@")
			for i, p := range parts {
				p.q4.ngram.serial = name == "before"
				p.prefillWidth = widths[i]
				if w != "" {
					if p.prefillWidth, err = strconv.Atoi(w); err != nil {
						t.Fatal(err)
					}
				}
			}
			if split != nil {
				split.passRowsDense = name == "before"
			}
			for _, phase := range []string{"cold", "warm", "profiled"} {
				if !deadline.IsZero() && time.Now().After(deadline) {
					t.Logf("n=%d %s %s: skipped, past the deadline", n, arm, phase)
					continue
				}
				if phase == "cold" {
					q4ProfileEvict(t, path, parts)
				}
				reset()
				fast0 := make([]int, len(parts))
				for i, p := range parts {
					fast0[i] = p.fastGemmLaunches
					if phase == "profiled" {
						p.prof = &prefillProf{}
					}
				}
				var piped0 int64
				if split != nil {
					piped0 = split.pipelinedPrefills.Load()
				}
				ts := time.Now()
				err := prefill(embs[:n])
				d := time.Since(ts)
				if err != nil {
					t.Fatalf("n=%d %s %s: %v", n, arm, phase, err)
				}
				cell := q4ProfileCell{N: n, Arm: arm, Phase: phase, Seconds: d.Seconds(), TokS: float64(n) / d.Seconds()}
				if split != nil {
					cell.Pipelined = split.pipelinedPrefills.Load() > piped0
				}
				line := fmt.Sprintf("n=%d %-12s %-8s %8.0f tok/s (%.2f s)", n, arm, phase, cell.TokS, d.Seconds())
				for i, p := range parts {
					rp := q4ProfileRange{FastGemmLaunches: p.fastGemmLaunches - fast0[i]}
					if pf := p.prof; pf != nil {
						ms := func(d time.Duration) float64 { return float64(d.Microseconds()) / 1e3 }
						rp.ProjMS, rp.RecMS, rp.AttnMS, rp.GlueMS, rp.NgramMS, rp.ExpertsMS =
							ms(pf.gemv), ms(pf.rec), ms(pf.attn), ms(pf.glue), ms(pf.ngram), ms(pf.moe)
						line += fmt.Sprintf("\n    range %d: projections %.0f ms, recurrence %.0f, indexer+attention %.0f, glue %.0f (n-gram gather %.0f), experts %.0f",
							i, rp.ProjMS, rp.RecMS, rp.AttnMS, rp.GlueMS, rp.NgramMS, rp.ExpertsMS)
						p.prof = nil
					}
					cell.Ranges = append(cell.Ranges, rp)
				}
				t.Log(line)
				if out != nil {
					b, _ := json.Marshal(cell)
					fmt.Fprintf(out, "%s\n", b)
				}
			}
		}
	}
	for i, p := range parts {
		p.q4.ngram.serial, p.prefillWidth = false, widths[i]
	}
	if split != nil {
		split.passRowsDense = false
	}
}

// q4ProfileCell is one timed prefill of TestQwen4PrefillProfile.
type q4ProfileCell struct {
	N         int              `json:"n"`
	Arm       string           `json:"arm"`
	Phase     string           `json:"phase"`
	Seconds   float64          `json:"seconds"`
	TokS      float64          `json:"tok_s"`
	Pipelined bool             `json:"pipelined"`
	Ranges    []q4ProfileRange `json:"ranges"`
}

// q4ProfileRange is one range's share of a cell: the fast GEMM launches it made (0 on an exact-class prefill) and, profiled, its parts.
type q4ProfileRange struct {
	FastGemmLaunches int     `json:"fast_gemm_launches"`
	ProjMS           float64 `json:"proj_ms,omitempty"`
	RecMS            float64 `json:"rec_ms,omitempty"`
	AttnMS           float64 `json:"attn_ms,omitempty"`
	GlueMS           float64 `json:"glue_ms,omitempty"`
	NgramMS          float64 `json:"ngram_ms,omitempty"`
	ExpertsMS        float64 `json:"experts_ms,omitempty"`
}

func cmpOr(a, b string) string {
	if a != "" {
		return a
	}
	return b
}

func q4ProfileInts(t *testing.T, name string, def []int) []int {
	s := os.Getenv(name)
	if s == "" {
		return def
	}
	var out []int
	for f := range strings.SplitSeq(s, ",") {
		n, err := strconv.Atoi(strings.TrimSpace(f))
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		out = append(out, n)
	}
	return out
}

// q4ProfileIDs is the profile's prompt: n ids of GOINFER_QWEN4_PROFILE_TEXT tokenized (repeated to length, each id below vocab),
// or a pseudo-random walk over the vocabulary.
func q4ProfileIDs(t *testing.T, path string, vocab, n int) []int {
	ids := make([]int, 0, n)
	if f := os.Getenv("GOINFER_QWEN4_PROFILE_TEXT"); f != "" {
		text, err := os.ReadFile(f)
		if err != nil {
			t.Fatal(err)
		}
		tok, err := tokenizer.Load(path)
		if err != nil {
			t.Fatal(err)
		}
		enc, err := tok.Encode(string(text), false)
		if err != nil || len(enc) == 0 {
			t.Fatalf("tokenizing %s: %v (%d ids)", f, err, len(enc))
		}
		for len(ids) < n {
			for _, id := range enc[:min(len(enc), n-len(ids))] {
				ids = append(ids, id%vocab)
			}
		}
		return ids
	}
	for i := range n {
		ids = append(ids, (i*7919+13)%vocab)
	}
	return ids
}

// q4ProfileEvict drops the n-gram tables' pages from this process's mappings and from the page cache, so the next prefill reads its
// rows from the disk as a cold server does.
func q4ProfileEvict(t *testing.T, path string, parts []*cudaResident) {
	for _, p := range parts {
		for l := range p.layers {
			ql := p.layers[l].q4
			if ql == nil || ql.ple == nil {
				continue
			}
			for _, b := range qwen4ShardBytes(ql.ple.w) {
				if e := mmap.Advise(mmap.PageAlignedInterior(b), false); e != nil {
					t.Logf("evict: madvise: %v", e)
				}
			}
		}
	}
	files, _ := filepath.Glob(filepath.Join(path, "*.safetensors"))
	for _, name := range files {
		f, err := os.Open(name)
		if err != nil {
			t.Fatal(err)
		}
		var hl uint64
		if err := binary.Read(f, binary.LittleEndian, &hl); err != nil || hl > 1<<28 {
			f.Close()
			continue
		}
		hdr := make([]byte, hl)
		if _, err := f.ReadAt(hdr, 8); err != nil {
			f.Close()
			continue
		}
		var h map[string]json.RawMessage
		_ = json.Unmarshal(hdr, &h)
		for k, v := range h {
			if !strings.Contains(k, "ngram_embedding") {
				continue
			}
			var e struct {
				Offsets [2]int64 `json:"data_offsets"`
			}
			if json.Unmarshal(v, &e) == nil && e.Offsets[1] > e.Offsets[0] {
				_ = mmap.DropFileCache(f, 8+int64(hl)+e.Offsets[0], e.Offsets[1]-e.Offsets[0])
			}
		}
		f.Close()
	}
}
