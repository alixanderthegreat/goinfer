//go:build cuda && goinfer_testhooks

package cuda

// TestPrefillProfile is a diagnostic, not a gate (GOINFER_PP_MODEL=path): a long prompt's prefill on the loaded target, timed
// whole and then profiled by kernel category per range, at each length in GOINFER_PP_LENS (default 2048,8192,22528). The
// pass width is the resident's own (GOINFER_PREFILL_CHUNK as production sets it). GOINFER_PP_KV=i8 loads the KV as serve's
// --kv=i8 does; GOINFER_MTP_TEST_SPLIT / _QUANT / _CTX as TestMTPRoundCost.

import (
	"context"
	"os"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/internal/runtime/cpuengine"
)

func TestPrefillProfile(t *testing.T) {
	path := os.Getenv("GOINFER_PP_MODEL")
	if path == "" {
		t.Skip("GOINFER_PP_MODEL is not set")
	}
	knobs := decoder.Knobs{}
	if sp := os.Getenv("GOINFER_MTP_TEST_SPLIT"); sp != "" {
		knobs["GOINFER_CUDA_SPLIT"] = sp
	}
	tgt, err := decoder.Load(path, decoder.Options{Backend: "cuda", RequireBackend: true, DirectLoad: true, Knobs: &knobs,
		Quant: os.Getenv("GOINFER_MTP_TEST_QUANT"), KVPrecision: os.Getenv("GOINFER_PP_KV"), ResidentContext: mtpTestCtx(t)})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	defer tgt.Close()
	logDevicesFree(t)
	type prefiller interface {
		PrefillLast(ctx context.Context, embeddings [][]float32, startPos int) ([]float32, error)
		Reset()
	}
	var rt prefiller
	var parts []*cudaResident
	switch r := tgt.ResidentForwardForTest().(type) {
	case *cudaResident:
		rt, parts = r, []*cudaResident{r}
	case *splitResident:
		rt, parts = r, r.parts
	default:
		t.Fatalf("the target isn't CUDA-resident: %s", tgt.ResidentDecline())
	}
	be, err := decoder.NewBackend("cpu")
	if err != nil {
		t.Fatal(err)
	}
	eng := cpuengine.Engine{W: tgt.Weights(), Be: be}
	lens := []int{2048, 8192, 22528}
	if v := os.Getenv("GOINFER_PP_LENS"); v != "" {
		lens = nil
		for _, f := range strings.Split(v, ",") {
			n, _ := strconv.Atoi(f)
			lens = append(lens, n)
		}
	}
	maxL := 0
	for _, L := range lens {
		maxL = max(maxL, L)
	}
	prompt := make([][]float32, maxL)
	for i := range prompt {
		prompt[i] = eng.EmbedN([]int{(i*131 + 7) % 100000})
	}
	t.Logf("pass width %d rows (range 0)", parts[0].prefillBaseRows())
	for _, L := range lens {
		rt.Reset()
		t0 := time.Now()
		if _, err := rt.PrefillLast(t.Context(), prompt[:L], 0); err != nil {
			t.Fatalf("prefill %d: %v", L, err)
		}
		d := time.Since(t0)
		t.Logf("prefill %5d tokens: %.2f s, %.0f tok/s", L, d.Seconds(), float64(L)/d.Seconds())
		rt.Reset()
		for _, p := range parts {
			p.prof = &prefillProf{}
		}
		t0 = time.Now()
		if _, err := rt.PrefillLast(t.Context(), prompt[:L], 0); err != nil {
			t.Fatalf("profiled prefill %d: %v", L, err)
		}
		pd := time.Since(t0)
		for i, p := range parts {
			sum := p.prof.gemv + p.prof.attn + p.prof.rec + p.prof.glue + p.prof.moe
			t.Logf("  %5d profiled (%.2f s), range %d: gemv %.2f s, attention %.2f s, DeltaNet %.2f s, glue %.2f s, moe %.2f s (sum %.2f s)",
				L, pd.Seconds(), i, p.prof.gemv.Seconds(), p.prof.attn.Seconds(), p.prof.rec.Seconds(), p.prof.glue.Seconds(), p.prof.moe.Seconds(), sum.Seconds())
			p.prof = nil
		}
	}
}
