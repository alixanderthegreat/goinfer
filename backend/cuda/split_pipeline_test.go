//go:build cuda && goinfer_testhooks

package cuda

import (
	"context"
	"os"
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/decoder"
	dresident "github.com/townsendmerino/goinfer/decoder/resident"
)

// TestSplitResident_pipelinedMatchesWhole holds the pipelined split prefill to the whole model on one device: the last row's logits,
// and the logits of the decode step after it (which read every range's K/V and recurrent state), bit for bit. The prompts cover
// several chunks, a final chunk the tail cut shortens the one before (645 = 5*128 + 5, and 130 = 128 + 2), and one chunk, which does
// not pipeline. Needs a recurrent (Gated DeltaNet) model that fits on device 0 alone, and two devices:
//
//	GOINFER_SPLIT_TEST_MODEL=qwen35.gguf [GOINFER_SPLIT_TEST_QUANT=int4] go test -tags 'cuda goinfer_testhooks' -run SplitResident_pipe .
func TestSplitResident_pipelinedMatchesWhole(t *testing.T) {
	path := os.Getenv("GOINFER_SPLIT_TEST_MODEL")
	if path == "" {
		t.Skip("GOINFER_SPLIT_TEST_MODEL is not set")
	}
	if n, err := DeviceCount(); err != nil || n < 2 {
		t.Skipf("a split needs two CUDA devices: %d visible (%v)", n, err)
	}
	load := func(knobs decoder.Knobs) *decoder.Model {
		t.Helper()
		m, err := decoder.Load(path, decoder.Options{Backend: "cuda", Quant: os.Getenv("GOINFER_SPLIT_TEST_QUANT"), RequireBackend: true,
			DirectLoad: true, Knobs: &knobs})
		if err != nil {
			t.Fatalf("load: %v", err)
		}
		t.Cleanup(func() { m.Close() })
		return m
	}
	wm := load(decoder.Knobs{"GOINFER_PREFILL_CHUNK": "128"})
	whole, ok := wm.ResidentForwardForTest().(*cudaResident)
	if !ok {
		t.Fatalf("the whole model isn't CUDA-resident: %s", wm.ResidentDecline())
	}
	sm := load(decoder.Knobs{"GOINFER_CUDA_SPLIT": "even", "GOINFER_PREFILL_CHUNK": "128"})
	split, ok := sm.ResidentForwardForTest().(*splitResident)
	if !ok {
		t.Fatalf("GOINFER_CUDA_SPLIT=even didn't build a split resident: %s", sm.ResidentDecline())
	}
	if !split.recurrent() {
		t.Skip("the model has no recurrent layer: its split does not pipeline")
	}
	if w := split.pipelineWidth(); w != 128 {
		t.Fatalf("pipeline width %d, want the 128-row pass", w)
	}

	_, _, _, _, _, _, vocab := wm.Dims()
	emb := make([][]float32, 700)
	for i := range emb {
		emb[i] = slices.Clone(wm.EmbedResidentForTest((i*37 + 5) % vocab))
	}
	type resident interface {
		Reset()
		PrefillLast(context.Context, [][]float32, int) ([]float32, error)
		Forward([]float32, int) ([]float32, error)
	}
	run := func(r resident, n int) (last, next []float32) {
		t.Helper()
		r.Reset()
		last, err := r.PrefillLast(t.Context(), emb[:n], 0)
		if err != nil {
			t.Fatalf("prefill %d: %v", n, err)
		}
		if next, err = r.Forward(emb[n], n); err != nil {
			t.Fatalf("decode at %d: %v", n, err)
		}
		return last, next
	}
	for _, n := range []int{600, 645, 130, 100} {
		before := split.pipelinedPrefills.Load()
		wl, wn := run(whole, n)
		sl, sn := run(split, n)
		piped := split.pipelinedPrefills.Load() - before
		if want := int64(0); n > 128 {
			want = 1
			if piped != want {
				t.Errorf("n=%d: %d pipelined prefills, want %d", n, piped, want)
			}
		} else if piped != 0 {
			t.Errorf("n=%d: a one-chunk prompt pipelined", n)
		}
		if !slices.Equal(sl, wl) {
			t.Errorf("n=%d: the pipelined split's prefill logits differ from the whole model's", n)
		}
		if !slices.Equal(sn, wn) {
			t.Errorf("n=%d: the decode step after the pipelined prefill differs from the whole model's", n)
		}
		t.Logf("n=%d: chunks %v, pipelined %d: prefill and next-step logits identical to one device", n, pipelineBounds(n, 128), piped)
	}

	// With an MTP head's taps armed (the input rows and the last layer's), the pipelined prefill captures every row of the prompt, in
	// order, as the whole model does.
	taps := []int{dresident.TapInput, whole.nLayers - 1}
	if err := whole.SetBatchedCapture(taps); err != nil {
		t.Fatal(err)
	}
	if err := split.SetBatchedCapture(taps); err != nil {
		t.Fatal(err)
	}
	for _, n := range []int{645, 130} {
		before := split.pipelinedPrefills.Load()
		wl, _ := run(whole, n)
		wc := slices.Clone(whole.BatchedCapture())
		sl, _ := run(split, n)
		sc := split.BatchedCapture()
		if split.pipelinedPrefills.Load() == before {
			t.Errorf("n=%d: a capturing prefill did not pipeline", n)
		}
		if !slices.Equal(sl, wl) {
			t.Errorf("n=%d with capture: the logits differ from the whole model's", n)
		}
		for k := range taps {
			// the decode step after the prefill captures nothing batched, so these are the prefill's rows
			if len(sc[k]) != len(wc[k]) || !slices.Equal(sc[k], wc[k]) {
				t.Errorf("n=%d tap %d: the split captured %d floats, the whole model %d, or they differ", n, taps[k], len(sc[k]), len(wc[k]))
			}
		}
		t.Logf("n=%d with the MTP taps armed: pipelined, logits and %d captured rows per tap identical to one device", n, len(wc[0])/whole.hidden)

		// The block-spec seed an MTP head takes: PrefillSeedArgmax, pipelined, with the same capture.
		whole.Reset()
		wid, err := whole.PrefillSeedArgmax(emb[:n], 0)
		if err != nil {
			t.Fatal(err)
		}
		split.Reset()
		before = split.pipelinedPrefills.Load()
		sid, err := split.PrefillSeedArgmax(emb[:n], 0)
		if err != nil {
			t.Fatal(err)
		}
		if split.pipelinedPrefills.Load() == before {
			t.Errorf("n=%d: the seed did not pipeline", n)
		}
		if sid != wid || !slices.Equal(split.BatchedCapture()[1], whole.BatchedCapture()[1]) {
			t.Errorf("n=%d: the seed's argmax (%d vs %d) or capture differs from the whole model's", n, sid, wid)
		}
	}
}

// TestPipelineBounds holds the pipeline's chunks to prefillChunkedRows' passes: widths of w, and a prompt that would end in a pass
// under attnFusedMinRows rows takes the rows from the pass before.
func TestPipelineBounds(t *testing.T) {
	for _, tc := range []struct {
		m, w int
		want []int
	}{
		{600, 128, []int{0, 128, 256, 384, 512, 600}},
		{512, 128, []int{0, 128, 256, 384, 512}},
		{100, 128, []int{0, 100}},
	} {
		if got := pipelineBounds(tc.m, tc.w); !slices.Equal(got, tc.want) {
			t.Errorf("pipelineBounds(%d, %d) = %v, want %v", tc.m, tc.w, got, tc.want)
		}
	}
	// A short tail: the last chunk has at least attnFusedMinRows rows, every chunk at most w, and they cover the prompt in order.
	for _, m := range []int{129, 130, 143, 645, 2049} {
		b := pipelineBounds(m, 128)
		if b[0] != 0 || b[len(b)-1] != m {
			t.Fatalf("pipelineBounds(%d) = %v: does not cover the prompt", m, b)
		}
		for k := 1; k < len(b); k++ {
			if n := b[k] - b[k-1]; n <= 0 || n > 128 {
				t.Errorf("pipelineBounds(%d) = %v: chunk %d has %d rows", m, b, k-1, n)
			}
		}
		if last := b[len(b)-1] - b[len(b)-2]; last < attnFusedMinRows {
			t.Errorf("pipelineBounds(%d) = %v: last chunk of %d rows", m, b, last)
		}
	}
}
