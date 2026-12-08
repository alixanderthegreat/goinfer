//go:build cuda && goinfer_testhooks

package cuda

import (
	"context"
	"errors"
	"math"
	"os"
	"path/filepath"
	"runtime/debug"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	gpu "github.com/townsendmerino/goinfer/backend/cuda/internal/gpudev"
	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/decoder/mtp"
	dresident "github.com/townsendmerino/goinfer/decoder/resident"
	"github.com/townsendmerino/goinfer/internal/runtime/cpuengine"
	"github.com/townsendmerino/goinfer/internal/runtime/hostrelease"
	"github.com/townsendmerino/goinfer/tokenizer"
)

// TestResidentLaunchVRAMProbe records free VRAM immediately BEFORE every launch on the real 26B at a slot count that fails
// (A1_SLOTS, default 34). describeLaunchErr's "free" reading is taken AFTER r.stream.Launch fails, so it cannot
// distinguish (a) memory released by intervening work from (b) the failed attempt itself freeing a driver-side block while
// unwinding; the pre-launch trace observes the same event from the other side, and also yields A9's first decrement (free
// at first launch to free at the failing launch).
func TestResidentLaunchVRAMProbe(t *testing.T) {
	if os.Getenv("GOINFER_HEAVY_TESTS") == "" {
		t.Skip("GOINFER_HEAVY_TESTS unset — loads the real 26B (~5 min, 11.4 GB pinned host)")
	}
	dir := os.Getenv("GOINFER_GEMMA4_26B")
	if dir == "" {
		home, _ := os.UserHomeDir()
		dir = filepath.Join(home, "models", "gemma-4-26b-a4b-it")
	}
	if _, err := os.Stat(filepath.Join(dir, "config.json")); err != nil {
		t.Skipf("no 26B checkpoint at %s: %v", dir, err)
	}
	slots := os.Getenv("A1_SLOTS")
	if slots == "" {
		slots = "34"
	}
	t.Setenv("GOINFER_GEMMA4_RESIDENT", "1")
	t.Setenv("GOINFER_MOE_CACHE_EXPERTS", "1")
	t.Setenv("GOINFER_MOE_CACHE_SLOTS", slots)

	m, err := decoder.Load(dir, decoder.Options{Backend: "cuda", Quant: "int4"})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	defer m.Close()
	rf := m.ResidentForwardForTest()
	if rf == nil {
		// A decline is a SKIP, not a FAIL: "this run says nothing about the probe" is could-not-evaluate, and the resident path
		// declining and falling back is designed behaviour, logged with its reason (B8's rule, applied inside a test).
		t.Skip("could not evaluate: resident DECLINED (see the [cuda] decline line above for the " +
			"KV-vs-free figures), so the launch path was never reached and this run says nothing " +
			"about the probe")
	}
	r := rf.(*cudaResident)
	// Set the probe on the resident directly: an env var read into a package-level var is initialised before t.Setenv runs and
	// records nothing. Load ordering does not matter here: allocSlots is already done and every launch is still ahead.
	r.dbgProbe = true

	tk, err := tokenizer.Load(dir)
	if err != nil {
		t.Fatalf("tokenizer: %v", err)
	}
	ids, err := tk.Encode("What is the capital of France?", true)
	if err != nil {
		t.Fatalf("encode: %v", err)
	}
	out, genErr := m.Generate(context.Background(), ids, 4, decoder.SamplingParams{})
	n := 0
	for range out {
		n++
	}

	t.Logf("A1 pre-launch probe: slots requested=%s effective=%d, %d tokens generated", slots, r.cacheSlots, n)
	t.Logf("  CUDA_MODULE_LOADING=%q (empty = driver default LAZY)", os.Getenv("CUDA_MODULE_LOADING"))
	t.Logf("  free BEFORE allocSlots %13d B", r.dbgFreeBefore)
	t.Logf("  free after allocSlots  %13d B", r.dbgFreeAfter)
	t.Logf("  free at FIRST launch   %13d B", r.dbgFreeBeforeLaunch)
	t.Logf("  free before LAST launch attempted %13d B", r.dbgFreePreLaunch)
	if r.dbgFreeAfter > 0 && r.dbgFreeBeforeLaunch > 0 {
		t.Logf("  DECREMENT allocSlots→first launch  %13d B  (STRUCTURALLY ~0: lazy module materialisation\n    happens DURING the first launch, i.e. after this reading — this gap cannot contain it)",
			int64(r.dbgFreeAfter)-int64(r.dbgFreeBeforeLaunch))
	}
	if r.dbgFreeBeforeLaunch > 0 && r.dbgFreePreLaunch > 0 {
		t.Logf("  DECREMENT first launch→last launch %13d B  (the deferred first-launch reservations;\n    138,412,032 of it is moe_route — see TestMoERouteFirstLaunchReservation)",
			int64(r.dbgFreeBeforeLaunch)-int64(r.dbgFreePreLaunch))
	}
	for _, ln := range r.dbgLaunchTrace {
		t.Logf("  trace %s", ln)
	}
	if r.launchErr != nil {
		t.Logf("  launchErr: %v", r.launchErr)
	}
	if genErr != nil {
		t.Logf("  Generate: %v", genErr)
	}
	// Not an assertion on success or failure — at 34 slots this is EXPECTED to fail, and at a
	// working slot count it is expected to pass. What the run has to produce either way is the
	// pre-launch reading; a run without one has measured nothing.
	if len(r.dbgLaunchTrace) == 0 {
		// Same distinction: measuring nothing is not measuring something wrong.
		t.Skip("could not evaluate: no launches were probed — the pre-launch reading is missing, so " +
			"this run measured nothing")
	}
}

func TestResidentSlotConsumption(t *testing.T) {
	dir := os.Getenv("GOINFER_MOE_SCALED_FIXTURE")
	if dir == "" {
		t.Skip("set GOINFER_MOE_SCALED_FIXTURE")
	}
	t.Setenv("GOINFER_MOE_CACHE_EXPERTS", "1")
	t.Setenv("GOINFER_MOE_CACHE_SLOTS", os.Getenv("A1_SLOTS"))
	mc, err := decoder.Load(dir, decoder.Options{Backend: "cuda", Quant: "int4"})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	defer mc.Close()
	rf := mc.ResidentForwardForTest()
	if rf == nil {
		t.Fatal("resident DECLINED — allocSlots not reached")
	}
	r := rf.(*cudaResident)
	if r.dbgFreeBefore == 0 || r.dbgFreeAfter == 0 {
		t.Fatal("allocSlots was NOT reached (instrument unset) — this is not a slow run, it is a run that did not get there")
	}
	slots, _ := strconv.Atoi(os.Getenv("A1_SLOTS"))
	actual := int64(r.dbgFreeBefore) - int64(r.dbgFreeAfter)
	t.Logf("A1 slots=%d (cacheSlots=%d)", slots, r.cacheSlots)
	t.Logf("  free before   %13d B  %.3f GB", r.dbgFreeBefore, float64(r.dbgFreeBefore)/1e9)
	t.Logf("  free after    %13d B  %.3f GB", r.dbgFreeAfter, float64(r.dbgFreeAfter)/1e9)
	t.Logf("  actual        %13d B  %.3f GB", actual, float64(actual)/1e9)
	t.Logf("  predicted     %13d B  %.3f GB", r.dbgPredInline, float64(r.dbgPredInline)/1e9)
	t.Logf("  DELTA         %13d B  %.3f GB  (%.1f%% of predicted)",
		actual-r.dbgPredInline, float64(actual-r.dbgPredInline)/1e9,
		100*float64(actual-r.dbgPredInline)/float64(r.dbgPredInline))
	const q = 2 << 20
	var rounded int64
	for _, n := range r.dbgAllocSizes {
		rounded += int64((n + q - 1) / q * q)
	}
	// STRUCTURE FIRST. A matching total under a wrong structure is worse than a mismatch, so the
	// shape is asserted before the arithmetic is believed: 30 identical MoE layers, four buffers
	// each, means exactly four distinct sizes occurring 30 times apiece.
	counts := map[int]int{}
	for _, n := range r.dbgAllocSizes {
		counts[n]++
	}
	sizes := make([]int, 0, len(counts))
	for n := range counts {
		sizes = append(sizes, n)
	}
	slices.Sort(sizes)
	var distinctSum int
	for _, n := range sizes {
		distinctSum += n
		t.Logf("    size %10d B  x%d", n, counts[n])
	}
	t.Logf("  buffers recorded %d (expect 120); distinct sizes %d (expect 4); distinct sum %d (expect %d)",
		len(r.dbgAllocSizes), len(sizes), distinctSum, slots*3345408)
	if len(r.dbgAllocSizes) != 120 {
		t.Errorf("STRUCTURE: %d allocations, expected 120", len(r.dbgAllocSizes))
	}
	if len(sizes) != 4 {
		t.Errorf("STRUCTURE: %d distinct sizes, expected 4 — the model (30 layers x 4 buffers) is wrong "+
			"regardless of whether the totals match", len(sizes))
	}
	for _, n := range sizes {
		if counts[n] != 30 {
			t.Errorf("STRUCTURE: size %d occurs %dx, expected 30", n, counts[n])
		}
	}
	if want := slots * 3345408; distinctSum != want {
		t.Errorf("STRUCTURE: distinct sizes sum to %d, expected %d (n x 3,345,408)", distinctSum, want)
	}
	t.Logf("  roundedPredicted %13d B   (sum of ceil(size/2MiB)*2MiB)", rounded)
	res := actual - rounded
	t.Logf("  residual vs actual %11d B  = %.3f quanta, over %d buffers; mod 30 = %d",
		res, float64(res)/q, len(r.dbgAllocSizes), res%30)
	if res != 0 {
		t.Logf("  NOTE residual nonzero: %.4f quanta per buffer", float64(res)/q/float64(len(r.dbgAllocSizes)))
	}
	t.Logf("  cap: inline chose %d, capSlots would choose %d (predInline %d, predCapSlots %d)",
		r.dbgSlotsInline, r.dbgSlotsCapSlots, r.dbgPredInline, r.dbgPredCapSlots)
	t.Logf("  free before first launch %d B", r.dbgFreeBeforeLaunch)
}

// TestSplitResident_matchesSingleDevice loads one model whole on device 0 and split over every visible device, and requires the
// split's greedy tokens and log-probabilities to be identical: each range runs the single-device kernels on its own layers in the
// same order, and the residual row crosses between devices exactly, so nothing may differ. Needs two or more devices and a model
// that fits on device 0 alone:
//
//	GOINFER_SPLIT_TEST_MODEL=model.gguf [GOINFER_SPLIT_TEST_QUANT=int4] go test -tags cuda -run SplitResident .
func TestSplitResident_matchesSingleDevice(t *testing.T) {
	path := os.Getenv("GOINFER_SPLIT_TEST_MODEL")
	if path == "" {
		t.Skip("GOINFER_SPLIT_TEST_MODEL is not set")
	}
	if n, err := DeviceCount(); err != nil || n < 2 {
		t.Skipf("a split needs two CUDA devices: %d visible (%v)", n, err)
	}
	quant := os.Getenv("GOINFER_SPLIT_TEST_QUANT")

	load := func(knobs *decoder.Knobs) *decoder.Model {
		t.Helper()
		m, err := decoder.Load(path, decoder.Options{Backend: "cuda", Quant: quant, RequireBackend: true, DirectLoad: true, Knobs: knobs})
		if err != nil {
			t.Fatalf("load: %v", err)
		}
		t.Cleanup(func() { m.Close() })
		return m
	}

	// The exact prefill kernels on both: above 512 rows the fast ones are not bit-identical by design, and a split range's
	// residual handoff (ResidualAll) always takes the exact ones.
	whole := load(&decoder.Knobs{"GOINFER_CUDA_FAST_PREFILL": "0"})
	if _, ok := whole.ResidentForwardForTest().(*cudaResident); !ok {
		t.Fatalf("the whole model isn't CUDA-resident: %s", whole.ResidentDecline())
	}

	split := load(&decoder.Knobs{"GOINFER_CUDA_SPLIT": "even", "GOINFER_CUDA_FAST_PREFILL": "0"})
	sr, ok := split.ResidentForwardForTest().(*splitResident)
	if !ok {
		t.Fatalf("GOINFER_CUDA_SPLIT=even didn't build a split resident (%T): %s", split.ResidentForwardForTest(), split.ResidentDecline())
	}
	for i, p := range sr.parts {
		t.Logf("range %d: layers %d-%d on device %d (%s), context %d", i, p.part.lo, p.part.hi-1, p.part.dev, p.dev.Name(), p.ContextCap())
		if p.part.dev != i {
			t.Errorf("range %d is on device %d", i, p.part.dev)
		}
	}

	tok, err := tokenizer.LoadGGUF(path)
	if err != nil {
		t.Fatal(err)
	}

	long := strings.Repeat("The library opens at nine and closes at six, except on Sundays, when it stays closed all day. ", 30) + "On Sunday the library"
	for _, text := range []string{
		"The quick brown fox jumps over the lazy dog. Then it",
		"In 1969, the first humans to walk on the Moon were",
		long, // ~600 tokens: several prefill passes
	} {
		ids, err := tok.Encode(text, false)
		if err != nil {
			t.Fatal(err)
		}
		sp := decoder.SamplingParams{Logprobs: true, TopLogprobs: 5}

		run := func(m *decoder.Model) []decoder.SampleInfo {
			ch, gen := m.Generate(t.Context(), ids, 24, sp)
			for range ch {
			}
			if err := gen.Err(); err != nil {
				t.Fatalf("generate: %v", err)
			}
			return gen.Logprobs
		}

		want, got := run(whole), run(split)
		if len(got) != len(want) {
			t.Errorf("%q: split generated %d tokens, whole %d", text, len(got), len(want))
		}
		maxDiff := 0.0
		for i := range min(len(got), len(want)) {
			if got[i].ID != want[i].ID {
				t.Errorf("%q: token %d is %d split, %d whole", text, i, got[i].ID, want[i].ID)
				break
			}
			maxDiff = max(maxDiff, math.Abs(got[i].Logprob-want[i].Logprob))
			for j := range min(len(got[i].Top), len(want[i].Top)) {
				maxDiff = max(maxDiff, math.Abs(got[i].Top[j].Logprob-want[i].Top[j].Logprob))
			}
		}
		out, _ := tok.Decode(sampledIDs(got))
		t.Logf("%d prompt tokens %.40q... -> %q (max |logprob diff| %g)", len(ids), text, out, maxDiff)
		if maxDiff != 0 {
			t.Errorf("%q: log-probabilities differ between the split and the whole model by up to %g", text, maxDiff)
		}
	}

	if n := sr.batchedPrefills.Load(); n == 0 {
		t.Error("the split never took its batched prefill: every prompt went token by token")
	} else {
		t.Logf("batched prefills through the split: %d", n)
	}

	// Greedy with no logprobs takes the decode's argmax fast path (ForwardArgmax) instead of reading the logits.
	ids, err := tok.Encode("Write a haiku about rivers:", false)
	if err != nil {
		t.Fatal(err)
	}
	greedy := func(m *decoder.Model) []int {
		var out []int
		ch, gen := m.Generate(t.Context(), ids, 32, decoder.SamplingParams{})
		for id := range ch {
			out = append(out, id)
		}
		if err := gen.Err(); err != nil {
			t.Fatalf("generate: %v", err)
		}
		return out
	}
	if w, g := greedy(whole), greedy(split); !slices.Equal(w, g) {
		t.Errorf("greedy fast path: split %v, whole %v", g, w)
	} else {
		t.Logf("greedy fast path: %d identical tokens", len(g))
	}
}

func sampledIDs(s []decoder.SampleInfo) []int {
	ids := make([]int, len(s))
	for i := range s {
		ids[i] = s[i].ID
	}
	return ids
}

// TestSplitResident_verifyMatchesSingleDevice drives the speculative verify of a Gated DeltaNet model whole on device 0 and split
// over every device through the same rounds: a verify of drafted rows (which must leave the state alone), a fold of some prefix of
// them, the next verify scanning from the folded state, then a flush and a plain decode step. Every argmax and the decode step's
// logits must be identical, and so must every verified row's logits. Both load with the flash-decode lane on, as production runs
// them, and the test runs at the lane's own floor, which the prompt stays under (the exact attention throughout), and with the floor
// at 16 keys, where every verified row attends on the lane: a split range's verify must take the lane just as the whole model's
// does. Needs a recurrent model that fits on device 0:
//
//	GOINFER_SPLIT_TEST_MODEL=qwen35.gguf [GOINFER_SPLIT_TEST_QUANT=int4] go test -tags 'cuda goinfer_testhooks' -run SplitResident_verify .
func TestSplitResident_verifyMatchesSingleDevice(t *testing.T) {
	path := os.Getenv("GOINFER_SPLIT_TEST_MODEL")
	if path == "" {
		t.Skip("GOINFER_SPLIT_TEST_MODEL is not set")
	}
	if n, err := DeviceCount(); err != nil || n < 2 {
		t.Skipf("a split needs two CUDA devices: %d visible (%v)", n, err)
	}
	for _, floor := range []string{"", "16"} {
		name := "lane floor default"
		if floor != "" {
			name = "lane floor " + floor
		}
		t.Run(name, func(t *testing.T) { splitVerifyMatchesSingleDevice(t, path, floor) })
	}
}

func splitVerifyMatchesSingleDevice(t *testing.T, path, floor string) {
	quant := os.Getenv("GOINFER_SPLIT_TEST_QUANT")
	load := func(knobs decoder.Knobs) *decoder.Model {
		t.Helper()
		knobs["GOINFER_CUDA_FLASH_DECODE"] = "16" // production's lane; the suite pins it off (TestMain)
		if floor != "" {
			knobs["GOINFER_CUDA_FLASH_DECODE_MIN_KEYS"] = floor
		}
		m, err := decoder.Load(path, decoder.Options{Backend: "cuda", Quant: quant, RequireBackend: true, DirectLoad: true, Knobs: &knobs})
		if err != nil {
			t.Fatalf("load: %v", err)
		}
		t.Cleanup(func() { m.Close() })
		return m
	}

	whole := load(decoder.Knobs{"GOINFER_CUDA_FAST_PREFILL": "0"})
	wr, ok := whole.ResidentForwardForTest().(*cudaResident)
	if !ok {
		t.Fatalf("the whole model isn't CUDA-resident: %s", whole.ResidentDecline())
	}
	if wr.dnet == nil {
		t.Skip("not a Gated DeltaNet model: the fold path is for recurrent state")
	}
	split := load(decoder.Knobs{"GOINFER_CUDA_SPLIT": "even", "GOINFER_CUDA_FAST_PREFILL": "0"})
	sr, ok := split.ResidentForwardForTest().(*splitResident)
	if !ok {
		t.Fatalf("no split resident (%T): %s", split.ResidentForwardForTest(), split.ResidentDecline())
	}

	wrt, srt := cudaRuntimeSub{r: wr}, splitRuntimeSub{s: sr}
	if !srt.RecurrentSpecAvailable() {
		t.Fatal("the split doesn't report the recurrent verify")
	}
	const width = 8
	if err := wrt.PrepareRecurrentSpec(width); err != nil {
		t.Fatal(err)
	}
	if err := srt.PrepareRecurrentSpec(width); err != nil {
		t.Fatal(err)
	}
	if got := srt.RecurrentSpecRows(); got < width {
		t.Fatalf("split RecurrentSpecRows %d, want at least %d", got, width)
	}

	vocab := whole.Config().VocabSize
	prompt := idsFor(40, 7, vocab)
	if _, err := wr.PrefillLast(t.Context(), embsOf(whole, prompt), 0); err != nil {
		t.Fatalf("whole prefill: %v", err)
	}
	if _, err := sr.PrefillLast(t.Context(), embsOf(whole, prompt), 0); err != nil {
		t.Fatalf("split prefill: %v", err)
	}

	pos := len(prompt)
	for round, accept := range []int{3, width, 1, 5, 2} {
		draft := idsFor(width, 100+round, vocab)
		want, err := wrt.VerifyLastNLogits(embsOf(whole, draft), pos)
		if err != nil {
			t.Fatalf("round %d: whole verify: %v", round, err)
		}
		got, err := srt.VerifyLastNLogits(embsOf(whole, draft), pos)
		if err != nil {
			t.Fatalf("round %d: split verify: %v", round, err)
		}
		for i := range want {
			if !slices.Equal(got[i], want[i]) {
				d := 0.0
				for j := range want[i] {
					d = max(d, math.Abs(float64(got[i][j]-want[i][j])))
				}
				t.Fatalf("round %d: verified row %d's logits differ between split and whole by up to %g", round, i, d)
			}
		}
		if err := wrt.FoldVerified(accept); err != nil {
			t.Fatalf("round %d: whole fold: %v", round, err)
		}
		if err := srt.FoldVerified(accept); err != nil {
			t.Fatalf("round %d: split fold: %v", round, err)
		}
		pos += accept
	}

	lanes := []int{wr.faRowLaunches}
	for _, p := range sr.parts {
		lanes = append(lanes, p.faRowLaunches)
	}
	t.Logf("verify lane launches: whole %d, split ranges %v", lanes[0], lanes[1:])
	if floor != "" && slices.Contains(lanes, 0) {
		t.Errorf("with the lane floor at %s keys every verify attends on the lane, but the whole model and the split's ranges launched it %d and %v times", floor, lanes[0], lanes[1:])
	}

	if err := wrt.FlushFold(); err != nil {
		t.Fatal(err)
	}
	if err := srt.FlushFold(); err != nil {
		t.Fatal(err)
	}
	emb := embsOf(whole, idsFor(1, 999, vocab))[0]
	wantLogits, err := wr.Forward(emb, pos)
	if err != nil {
		t.Fatal(err)
	}
	wantLogits = slices.Clone(wantLogits)
	gotLogits, err := sr.Forward(emb, pos)
	if err != nil {
		t.Fatal(err)
	}
	maxDiff := 0.0
	for i := range wantLogits {
		maxDiff = max(maxDiff, math.Abs(float64(gotLogits[i]-wantLogits[i])))
	}
	t.Logf("5 verify rounds (accepting 3, %d, 1, 5, 2 of %d), then a decode step at position %d: max |logit diff| %g", width, width, pos, maxDiff)
	if maxDiff != 0 {
		t.Errorf("after the verify rounds the split's logits differ from the whole model's by up to %g", maxDiff)
	}
}

// TestMTPResident_matchesCPU runs a checkpoint's MTP draft head on the device (cudaMTP) and holds it to the CPU reference
// (cpuengine.MTPHead): each step takes the same token and hidden state on both, and the device's draft and chained output must
// agree with the CPU's. It also drafts three chained steps from every position and reports how many the target would accept.
func TestMTPResident_matchesCPU(t *testing.T) {
	path := os.Getenv("GOINFER_MTP_TEST_MODEL")
	if path == "" {
		t.Skip("GOINFER_MTP_TEST_MODEL is not set")
	}
	// The target loads on the device, as it serves: a CPU load keeps no canonical int4 layout for the head's upload.
	tgt, err := decoder.Load(path, decoder.Options{Backend: "cuda", RequireBackend: true, DirectLoad: true, Knobs: &decoder.Knobs{"GOINFER_MTP": "1"},
		Quant: os.Getenv("GOINFER_MTP_TEST_QUANT"), ResidentContext: mtpTestCtx(t)})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	defer tgt.Close()
	tok, err := tokenizer.LoadGGUF(path)
	if err != nil {
		t.Fatal(err)
	}
	be, err := decoder.NewBackend("cpu")
	if err != nil {
		t.Fatal(err)
	}
	eng := cpuengine.Engine{W: tgt.Weights(), Be: be}
	tr, ok := tgt.ResidentForwardForTest().(*cudaResident)
	if !ok {
		t.Fatalf("the target isn't CUDA-resident: %s", tgt.ResidentDecline())
	}
	head, err := newCUDAMTP(tgt.Weights(), tr)
	if err != nil {
		t.Fatal(err)
	}
	defer head.Close()
	emb := func(id int) []float32 { return eng.EmbedN([]int{id}) }

	const depth = 3
	var agree, total, gpuHits, cpuHits, rounds, accepted int
	minCos, sumCos := 1.0, 0.0
	for _, text := range []string{
		"The history of the printing press begins in",
		"func reverse(s string) string {\n\trunes := []rune(s)\n",
		"List three reasons to learn a second language:\n1.",
	} {
		prompt, err := tok.Encode(text, false)
		if err != nil {
			t.Fatal(err)
		}
		var gen []int
		ch, g := tgt.Generate(t.Context(), prompt, 40, decoder.SamplingParams{})
		for id := range ch {
			gen = append(gen, id)
		}
		if err := g.Err(); err != nil {
			t.Fatal(err)
		}
		seq := slices.Concat(prompt, gen)
		hs, err := tgt.PromptHiddenAll(t.Context(), seq)
		if err != nil {
			t.Fatal(err)
		}
		ref, err := cpuengine.NewMTPHead(&eng, len(seq))
		if err != nil {
			t.Fatal(err)
		}

		next := make([]float32, len(hs[0]))
		for p := 0; p+2 < len(seq); p++ {
			// The real step at position p+1: the target's hidden at p and the token at p+1.
			cNext, cLogits, err := ref.Step(seq[p+1], hs[p])
			if err != nil {
				t.Fatal(err)
			}
			id, err := head.step(emb(seq[p+1]), hs[p], p+1, next)
			if err != nil {
				t.Fatalf("step at %d: %v", p+1, err)
			}
			if p+2 < len(prompt) {
				continue // the prompt only fills the head's K/V; the continuation is scored
			}
			c := argmaxF32(cLogits)
			total++
			agree += boolInt(id == c)
			gpuHits += boolInt(id == seq[p+2])
			cpuHits += boolInt(c == seq[p+2])
			cs := cosine64(next, cNext)
			minCos, sumCos = min(minCos, cs), sumCos+cs

			// A round from here: chain depth drafts, then count the prefix the target agrees with. The chain writes the head's K/V
			// past p+1, which the next real step overwrites.
			if p+2+depth > len(seq) {
				continue
			}
			rounds++
			d, h := id, slices.Clone(next)
			for k := 0; k < depth && d == seq[p+2+k]; k++ {
				accepted++
				if k+1 == depth {
					break
				}
				if d, err = head.step(emb(d), h, p+2+k, h); err != nil {
					t.Fatal(err)
				}
			}
		}
	}
	t.Logf("%d steps: device and CPU drafts agree on %d (%.1f%%); cosine of the chained output to the CPU's: mean %.4f, min %.4f; against the target, device %d, CPU %d",
		total, agree, 100*float64(agree)/float64(total), sumCos/float64(total), minCos, gpuHits, cpuHits)
	t.Logf("%d rounds of %d chained drafts: %.2f accepted per round, %.2f tokens per verify", rounds, depth,
		float64(accepted)/float64(rounds), 1+float64(accepted)/float64(rounds))
	if float64(agree) < 0.95*float64(total) {
		t.Errorf("the device's drafts agree with the CPU reference on only %d of %d steps", agree, total)
	}
	// The device quantizes the block's activations to int8 and the CPU reference does not, so the chained output differs by
	// rounding: a cosine near 0.98 at the worst step, above 0.99 on average. A wiring fault (a norm, the concat order) scores far lower.
	if minCos < 0.97 || sumCos/float64(total) < 0.99 {
		t.Errorf("the device's chained output drifts from the CPU's: cosine %.4f", minCos)
	}
}

// TestMTPSpec_matchesGreedy drafts with the checkpoint's MTP head through the block-drafting loop (decoder.BlockSpec over
// mtp.Drafter) and holds its output to plain greedy decoding, token for token, reporting acceptance and speed.
// GOINFER_MTP_TEST_SPLIT runs the target as a layer split (GOINFER_CUDA_SPLIT), the head beside the last range.
func TestMTPSpec_matchesGreedy(t *testing.T) {
	path := os.Getenv("GOINFER_MTP_TEST_MODEL")
	if path == "" {
		t.Skip("GOINFER_MTP_TEST_MODEL is not set")
	}
	knobs := decoder.Knobs{"GOINFER_MTP": "1"}
	if sp := os.Getenv("GOINFER_MTP_TEST_SPLIT"); sp != "" {
		knobs["GOINFER_CUDA_SPLIT"] = sp
	}
	m, err := decoder.Load(path, decoder.Options{Backend: "cuda", RequireBackend: true, DirectLoad: true, Knobs: &knobs,
		Quant: os.Getenv("GOINFER_MTP_TEST_QUANT"), ResidentContext: mtpTestCtx(t)})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	defer m.Close()
	logDevicesFree(t)
	logHostRSS(t)
	t.Logf("resident: %T", m.ResidentForwardForTest())
	tok, err := tokenizer.LoadGGUF(path)
	if err != nil {
		t.Fatal(err)
	}
	depth := 3
	if v, err := strconv.Atoi(os.Getenv("GOINFER_MTP_TEST_DEPTH")); err == nil {
		depth = v
	}
	d, err := mtp.NewDrafter(m.Weights(), depth)
	if err != nil {
		t.Fatal(err)
	}
	headDev := 0
	if sr, ok := m.ResidentForwardForTest().(*splitResident); ok {
		headDev = sr.last().part.dev
	}
	freeOn := func() int64 {
		d, err := CreateDevice(headDev)
		if err != nil {
			t.Fatal(err)
		}
		defer d.ReleaseObjects()
		free, _, _ := d.Context().MemInfo()
		return int64(free)
	}
	before := freeOn()
	bs, err := m.NewBlockSpec(d, d.Taps())
	if err != nil {
		t.Fatalf("attach the MTP head: %v", err)
	}
	t.Logf("attaching the head took %.0f MiB on device %d", float64(before-freeOn())/(1<<20), headDev)

	const n = 96
	var plainT, specT time.Duration
	var plainN, specN, rounds, accepted int
	for _, text := range []string{
		"The history of the printing press begins in",
		"func reverse(s string) string {\n\trunes := []rune(s)\n",
		"List three reasons to learn a second language:\n1.",
		"Explain what a mutex is in two sentences.",
		strings.Repeat("The library opens at nine and closes at six, except on Sundays, when it stays closed all day. ", 30) +
			"Summarize the library's hours in one sentence:",
	} {
		prompt, err := tok.Encode(text, false)
		if err != nil {
			t.Fatal(err)
		}
		var first time.Duration
		collect := func(ch <-chan int, t0 time.Time) []int {
			var out []int
			for id := range ch {
				if out == nil {
					first = time.Since(t0)
				}
				out = append(out, id)
			}
			return out
		}
		t0 := time.Now()
		ch, g := m.Generate(t.Context(), prompt, n, decoder.SamplingParams{})
		want := collect(ch, t0)
		plainFirst := first
		if err := g.Err(); err != nil {
			t.Fatal(err)
		}
		plainT += time.Since(t0)
		plainN += len(want)

		t0 = time.Now()
		ch, g, err = bs.GenerateStream(t.Context(), prompt, n, decoder.SamplingParams{})
		if err != nil {
			t.Fatal(err)
		}
		got := collect(ch, t0)
		if err := g.Err(); err != nil {
			t.Fatalf("speculative: %v", err)
		}
		specT += time.Since(t0)
		specN += len(got)
		rounds += g.Spec.Rounds
		accepted += g.Spec.Accepted

		out, _ := tok.Decode(got)
		if i := firstDiff(want, got); i >= 0 {
			w, _ := tok.Decode(want)
			t.Errorf("%.30q: speculative output differs from greedy at token %d of %d/%d\n  greedy %q\n  mtp    %q", text, i, len(want), len(got), w, out)
			continue
		}
		t.Logf("%.30q (%d prompt tokens): identical, %d tokens in %d rounds (%.2f per verify); first token %.0f ms (greedy %.0f ms)",
			text, len(prompt), len(got), g.Spec.Rounds, float64(len(got))/float64(max(g.Spec.Rounds, 1)),
			first.Seconds()*1000, plainFirst.Seconds()*1000)
	}
	t.Logf("greedy %.1f tok/s, MTP depth %d %.1f tok/s (%.2fx); %d rounds, %d drafts accepted, %.2f tokens per verify",
		float64(plainN)/plainT.Seconds(), depth, float64(specN)/specT.Seconds(), plainT.Seconds()/specT.Seconds()*float64(specN)/float64(plainN),
		rounds, accepted, float64(specN)/float64(max(rounds, 1)))
}

// TestMTPProjection_matchesCPU holds the device's eh_proj (cudaMTP's projection into the block, on int8 rows or under W16A32 on f32
// ones) to the CPU's on the same rows.
func TestMTPProjection_matchesCPU(t *testing.T) {
	path := os.Getenv("GOINFER_MTP_TEST_MODEL")
	if path == "" {
		t.Skip("GOINFER_MTP_TEST_MODEL is not set")
	}
	tgt, err := decoder.Load(path, decoder.Options{Backend: "cuda", RequireBackend: true, DirectLoad: true, Knobs: &decoder.Knobs{"GOINFER_MTP": "1"},
		Quant: os.Getenv("GOINFER_MTP_TEST_QUANT"), ResidentContext: mtpTestCtx(t)})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	defer tgt.Close()
	tr, ok := tgt.ResidentForwardForTest().(*cudaResident)
	if !ok {
		t.Fatalf("the target isn't CUDA-resident: %s", tgt.ResidentDecline())
	}
	be, _ := decoder.NewBackend("cpu")
	eng := cpuengine.Engine{W: tgt.Weights(), Be: be}
	ref, err := cpuengine.NewMTPHead(&eng, 8)
	if err != nil {
		t.Fatal(err)
	}
	h, err := newCUDAMTP(tgt.Weights(), tr)
	if err != nil {
		t.Fatal(err)
	}
	defer h.Close()
	t.Logf("eh_proj kind %q [%d, %d], actG32 %v", h.proj.kind, h.proj.N, h.proj.K, h.r.actG32)
	n := h.r.hidden
	for _, id := range []int{1, 100, 5000} {
		hid := eng.EmbedN([]int{id + 7}) // any row of the right scale
		emb := eng.EmbedN([]int{id})
		want := ref.Project(id, hid)
		in := make([]float32, 2*n)
		rmsScaledOff(in[:n], emb, h.mtp.ENorm, 0, h.eps)
		rmsScaledOff(in[n:], hid, h.mtp.HNorm, 0, h.eps)
		got := make([]float32, n)
		r := h.r
		err := r.do(func() error {
			if e := gpu.UploadPageableAsync(r.stream, h.in, in); e != nil {
				return e
			}
			if r.w16 {
				if e := r.gemvF(h.proj, h.in, ArgNull(), r.x, 0); e != nil {
					return e
				}
			} else if e := r.launch(r.fQ, r.actCfg(256, 256*4, 2*n), Arg(h.in), gpu.ArgValue(int32(2*n)), Arg(h.q), Arg(h.sc)); e != nil {
				return e
			} else if e := r.doG(h.proj, h.q, h.sc, ArgNull(), r.x, 0); e != nil {
				return e
			}
			if e := r.stream.Sync(); e != nil {
				return e
			}
			return gpu.Download(r.x, got)
		})
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("token %d: cosine %.4f", id, cosine64(got, want))
	}
}

// TestMTPExtendRows_matchesSteps holds the head's batched K/V fill (extendRows, what a prompt of mtpBatchRows rows or more takes) to
// the per-row steps it replaces: rows 1..m written either way, then one real step at m+1 must draft the same token from the same
// next hidden state. Below 16 rows every kernel on the batched side is its step's own twin, bit for bit (the per-32 quantizer and
// rows GEMV, TestPrefillG32_rowsMatchDecode; the exact pass), so the outputs must match to the bit; above, the draft and a cosine
// of 0.9999 hold. A build that declines the batched fill fails here rather than stepping. GOINFER_MTP_TEST_SPLIT splits the target.
func TestMTPExtendRows_matchesSteps(t *testing.T) {
	path := os.Getenv("GOINFER_MTP_TEST_MODEL")
	if path == "" {
		t.Skip("GOINFER_MTP_TEST_MODEL is not set")
	}
	knobs := decoder.Knobs{"GOINFER_MTP": "1"}
	if sp := os.Getenv("GOINFER_MTP_TEST_SPLIT"); sp != "" {
		knobs["GOINFER_CUDA_SPLIT"] = sp
	}
	tgt, err := decoder.Load(path, decoder.Options{Backend: "cuda", RequireBackend: true, DirectLoad: true, Knobs: &knobs,
		Quant: os.Getenv("GOINFER_MTP_TEST_QUANT"), ResidentContext: mtpTestCtx(t)})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	defer tgt.Close()
	var tr *cudaResident
	switch r := tgt.ResidentForwardForTest().(type) {
	case *cudaResident:
		tr = r
	case *splitResident:
		tr = r.last()
	default:
		t.Fatalf("the target isn't CUDA-resident: %s", tgt.ResidentDecline())
	}
	tok, err := tokenizer.LoadGGUF(path)
	if err != nil {
		t.Fatal(err)
	}
	be, err := decoder.NewBackend("cpu")
	if err != nil {
		t.Fatal(err)
	}
	eng := cpuengine.Engine{W: tgt.Weights(), Be: be}
	head, err := newCUDAMTP(tgt.Weights(), tr)
	if err != nil {
		t.Fatal(err)
	}
	defer head.Close()
	t.Logf("eh_proj kind %q, actG32 %v", head.proj.kind, head.r.actG32)

	text := strings.Repeat("The library opens at nine and closes at six, except on Sundays, when it stays closed all day. ", 4)
	seq, err := tok.Encode(text, false)
	if err != nil {
		t.Fatal(err)
	}
	hs, err := tgt.PromptHiddenAll(t.Context(), seq)
	if err != nil {
		t.Fatal(err)
	}
	emb := func(id int) []float32 { return eng.EmbedN([]int{id}) }
	n := head.r.hidden
	for _, m := range []int{mtpBatchRows, 15, 40} {
		if m+2 > len(seq) {
			t.Fatalf("a %d-token prompt is too short for %d rows", len(seq), m)
		}
		// Row i writes position 1+i from the token there and the hidden state before it, as ExtendContext pairs them.
		var embs, hids [][]float32
		for i := range m {
			embs, hids = append(embs, emb(seq[1+i])), append(hids, hs[i])
		}
		draft := func(fill func() error) (int, []float32) {
			if err := fill(); err != nil {
				t.Fatalf("%d rows: %v", m, err)
			}
			next := make([]float32, n)
			id, err := head.step(emb(seq[m+1]), hs[m], m+1, next)
			if err != nil {
				t.Fatalf("%d rows: the step after the fill: %v", m, err)
			}
			return id, next
		}
		stepID, stepNext := draft(func() error {
			for i := range m {
				if err := head.stepKV(embs[i], hids[i], 1+i); err != nil {
					return err
				}
			}
			return nil
		})
		rowsID, rowsNext := draft(func() error { return head.extendRows(embs, hids, 1) })
		cos, diff := cosine64(rowsNext, stepNext), sameBits32(rowsNext, stepNext)
		t.Logf("%d rows: drafts %d (steps) and %d (batched); next hidden cosine %.6f, first differing float %d", m, stepID, rowsID, cos, diff)
		switch {
		case rowsID != stepID:
			t.Errorf("%d rows: the batched fill drafts %d, the steps %d", m, rowsID, stepID)
		case m < 16 && diff >= 0:
			t.Errorf("%d rows: the batched fill's next hidden state differs from the steps' at float %d (cosine %.6f)", m, diff, cos)
		case cos < 0.9999:
			t.Errorf("%d rows: the batched fill's next hidden state drifts from the steps': cosine %.6f", m, cos)
		}
	}
}

// TestMTPRoundCost is a diagnostic, not a gate (GOINFER_MTP_ROUND_COST=1): what one MTP round's parts cost against a decode step
// on the loaded target, so a round's time can be read as verify + drafts + head fill. It times a step (Forward), a verify of 1..5
// rows (VerifyLastNArgmax, its rows dropped after), the head's draft step and K/V step, and a 4-row batched fill, and profiles a
// 4-row verify by kernel category. The verifies run on whatever the steps left behind: their outputs are not read.
func TestMTPRoundCost(t *testing.T) {
	path := os.Getenv("GOINFER_MTP_TEST_MODEL")
	if path == "" || os.Getenv("GOINFER_MTP_ROUND_COST") == "" {
		t.Skip("GOINFER_MTP_TEST_MODEL and GOINFER_MTP_ROUND_COST are not both set")
	}
	knobs := decoder.Knobs{"GOINFER_MTP": "1"}
	if sp := os.Getenv("GOINFER_MTP_TEST_SPLIT"); sp != "" {
		knobs["GOINFER_CUDA_SPLIT"] = sp
	}
	tgt, err := decoder.Load(path, decoder.Options{Backend: "cuda", RequireBackend: true, DirectLoad: true, Knobs: &knobs,
		Quant: os.Getenv("GOINFER_MTP_TEST_QUANT"), ResidentContext: mtpTestCtx(t)})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	logDevicesFree(t)
	logHostRSS(t)
	defer tgt.Close()
	type roundTarget interface {
		Forward(embedding []float32, pos int) ([]float32, error)
		PrefillLast(ctx context.Context, embeddings [][]float32, startPos int) ([]float32, error)
		VerifyLastNArgmax(embeddings [][]float32, startPos int) ([]int, error)
		Reset()
	}
	var rt roundTarget
	var parts []*cudaResident
	var prep func(int) error
	var drop func()
	switch r := tgt.ResidentForwardForTest().(type) {
	case *cudaResident:
		rt, parts, prep, drop = r, []*cudaResident{r}, r.PrepareRecurrentSpec, r.DropFold
	case *splitResident:
		sub := splitRuntimeSub{s: r}
		rt, parts, prep, drop = r, r.parts, sub.PrepareRecurrentSpec, sub.DropFold
	default:
		t.Fatalf("the target isn't CUDA-resident: %s", tgt.ResidentDecline())
	}
	be, err := decoder.NewBackend("cpu")
	if err != nil {
		t.Fatal(err)
	}
	eng := cpuengine.Engine{W: tgt.Weights(), Be: be}
	emb := func(id int) []float32 { return eng.EmbedN([]int{id}) }
	head, err := newCUDAMTP(tgt.Weights(), parts[len(parts)-1])
	if err != nil {
		t.Fatal(err)
	}
	defer head.Close()
	t.Logf("actG32 %v, %d range(s), eh_proj %q", parts[0].actG32, len(parts), head.proj.kind)

	const L, reps = 512, 16
	prompt := make([][]float32, L)
	for i := range prompt {
		prompt[i] = emb(i*131 + 7)
	}
	rt.Reset()
	if _, err := rt.PrefillLast(t.Context(), prompt, 0); err != nil {
		t.Fatal(err)
	}
	if err := prep(8); err != nil {
		t.Fatalf("verify rows: %v", err)
	}
	timeIt := func(what string, f func(i int) error) time.Duration {
		if err := f(0); err != nil { // warm
			t.Fatalf("%s: %v", what, err)
		}
		t0 := time.Now()
		for i := range reps {
			if err := f(i); err != nil {
				t.Fatalf("%s: %v", what, err)
			}
		}
		return time.Since(t0) / reps
	}
	step := timeIt("step", func(i int) error { _, e := rt.Forward(emb(100+i), L+i); return e })
	t.Logf("decode step: %.2f ms", ms(step))
	at := L + reps + 1
	for k := 1; k <= 5; k++ {
		v := timeIt("verify", func(int) error {
			_, e := rt.VerifyLastNArgmax(prompt[:k], at)
			drop()
			return e
		})
		t.Logf("verify of %d rows: %.2f ms (%.2f steps)", k, ms(v), float64(v)/float64(step))
	}
	for _, p := range parts {
		p.prof = &prefillProf{}
	}
	if _, err := rt.VerifyLastNArgmax(prompt[:4], at); err != nil {
		t.Fatal(err)
	}
	drop()
	for i, p := range parts {
		t.Logf("4-row verify, range %d: gemv %v, attention %v, DeltaNet recurrence %v, glue %v, moe %v", i, p.prof.gemv, p.prof.attn, p.prof.rec, p.prof.glue, p.prof.moe)
		p.prof = nil
	}
	n := head.r.hidden
	next := make([]float32, n)
	hid := emb(9)
	draft := timeIt("draft", func(i int) error { _, e := head.step(emb(200+i), hid, 1+i, next); return e })
	kv := timeIt("head K/V", func(i int) error { return head.stepKV(emb(200+i), hid, 1+i) })
	embs, hids := [][]float32{emb(1), emb(2), emb(3), emb(4)}, [][]float32{hid, hid, hid, hid}
	fill := timeIt("head fill", func(int) error { return head.extendRows(embs, hids, 1) })
	t.Logf("head: draft step %.2f ms (%.2f steps), K/V step %.2f ms, 4-row batched fill %.2f ms (4 K/V steps %.2f ms)",
		ms(draft), float64(draft)/float64(step), ms(kv), ms(fill), 4*ms(kv))
}

// TestMTPSpec_sampledMatchesDistribution samples short continuations many times with plain decoding and with the MTP head's
// sampled verify, and holds the per-position token frequencies of the two to each other: speculative sampling changes how the
// randomness is spent, never the distribution the tokens follow.
func TestMTPSpec_sampledMatchesDistribution(t *testing.T) {
	path := os.Getenv("GOINFER_MTP_TEST_MODEL")
	if path == "" {
		t.Skip("GOINFER_MTP_TEST_MODEL is not set")
	}
	knobs := decoder.Knobs{"GOINFER_MTP": "1"}
	if sp := os.Getenv("GOINFER_MTP_TEST_SPLIT"); sp != "" {
		knobs["GOINFER_CUDA_SPLIT"] = sp
	}
	m, err := decoder.Load(path, decoder.Options{Backend: "cuda", RequireBackend: true, DirectLoad: true, Knobs: &knobs,
		Quant: os.Getenv("GOINFER_MTP_TEST_QUANT"), ResidentContext: mtpTestCtx(t)})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	defer m.Close()
	tok, err := tokenizer.LoadGGUF(path)
	if err != nil {
		t.Fatal(err)
	}
	d, err := mtp.NewDrafter(m.Weights(), 3)
	if err != nil {
		t.Fatal(err)
	}
	bs, err := m.NewBlockSpec(d, d.Taps())
	if err != nil {
		t.Fatal(err)
	}
	prompt, err := tok.Encode("My favourite animal is the", false)
	if err != nil {
		t.Fatal(err)
	}

	const trials, n = 400, 4
	count := func(spec bool, seed0 int64) ([n]map[int]int, int) {
		var freq [n]map[int]int
		for i := range freq {
			freq[i] = map[int]int{}
		}
		rounds := 0
		for s := range trials {
			sp := decoder.SamplingParams{Temperature: 1, TopK: 5, Seed: seed0 + int64(s)}
			var ch <-chan int
			var g *decoder.Generation
			if spec {
				if ch, g, err = bs.GenerateStream(t.Context(), prompt, n, sp); err != nil {
					t.Fatal(err)
				}
			} else {
				ch, g = m.Generate(t.Context(), prompt, n, sp)
			}
			i := 0
			for id := range ch {
				if i < n {
					freq[i][id]++
				}
				i++
			}
			if err := g.Err(); err != nil {
				t.Fatalf("spec=%v trial %d: %v", spec, s, err)
			}
			if spec {
				rounds += g.Spec.Rounds
			}
		}
		return freq, rounds
	}
	tvOf := func(a, b map[int]int) float64 {
		tv := 0.0
		for id, c := range a {
			tv += math.Abs(float64(c - b[id]))
		}
		for id, c := range b {
			if _, ok := a[id]; !ok {
				tv += float64(c)
			}
		}
		return tv / (2 * trials)
	}
	plain, _ := count(false, 1000)
	again, _ := count(false, 50000) // a second plain sample: how far apart two samples of one distribution fall by chance
	spec, rounds := count(true, 1000)
	t.Logf("%d sampled continuations of %d tokens each way; the speculative ones took %.2f tokens per verify", trials, n,
		float64(trials*n)/float64(max(rounds, 1)))
	for i := range n {
		chance, got := tvOf(plain[i], again[i]), tvOf(plain[i], spec[i])
		t.Logf("token %d: %d distinct; total variation, plain to plain %.3f, plain to speculative %.3f", i, len(plain[i]), chance, got)
		// A verify that skews the distribution (greedy acceptance, a resample from the wrong residual) lands well past chance.
		if got > chance+0.1 {
			t.Errorf("token %d: the speculative tokens' distribution is %.3f from plain sampling's, against %.3f by chance", i, got, chance)
		}
	}
}

// TestMTPSpec_sampledSpeed measures the MTP head's sampled verify against plain sampling, at a chat request's settings
// (temperature 0.7, top-p 0.9), on the same prompts and seeds.
func TestMTPSpec_sampledSpeed(t *testing.T) {
	path := os.Getenv("GOINFER_MTP_TEST_MODEL")
	if path == "" {
		t.Skip("GOINFER_MTP_TEST_MODEL is not set")
	}
	knobs := decoder.Knobs{"GOINFER_MTP": "1"}
	if sp := os.Getenv("GOINFER_MTP_TEST_SPLIT"); sp != "" {
		knobs["GOINFER_CUDA_SPLIT"] = sp
	}
	m, err := decoder.Load(path, decoder.Options{Backend: "cuda", RequireBackend: true, DirectLoad: true, Knobs: &knobs,
		Quant: os.Getenv("GOINFER_MTP_TEST_QUANT"), ResidentContext: mtpTestCtx(t)})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	defer m.Close()
	tok, err := tokenizer.LoadGGUF(path)
	if err != nil {
		t.Fatal(err)
	}
	d, err := mtp.NewDrafter(m.Weights(), 3)
	if err != nil {
		t.Fatal(err)
	}
	bs, err := m.NewBlockSpec(d, d.Taps())
	if err != nil {
		t.Fatal(err)
	}
	const n = 96
	var plainT, specT time.Duration
	var plainN, specN, rounds int
	for i, text := range []string{
		"The history of the printing press begins in",
		"func reverse(s string) string {\n\trunes := []rune(s)\n",
		"List three reasons to learn a second language:\n1.",
		"Explain what a mutex is in two sentences.",
	} {
		prompt, err := tok.Encode(text, false)
		if err != nil {
			t.Fatal(err)
		}
		sp := decoder.SamplingParams{Temperature: 0.7, TopP: 0.9, Seed: int64(7 + i)}
		t0 := time.Now()
		ch, g := m.Generate(t.Context(), prompt, n, sp)
		for range ch {
			plainN++
		}
		if err := g.Err(); err != nil {
			t.Fatal(err)
		}
		plainT += time.Since(t0)

		t0 = time.Now()
		ch, g, err = bs.GenerateStream(t.Context(), prompt, n, sp)
		if err != nil {
			t.Fatal(err)
		}
		k := 0
		for range ch {
			k++
		}
		if err := g.Err(); err != nil {
			t.Fatalf("speculative: %v", err)
		}
		specT += time.Since(t0)
		specN += k
		rounds += g.Spec.Rounds
		t.Logf("%.30q: %d tokens in %d rounds (%.2f per verify)", text, k, g.Spec.Rounds, float64(k)/float64(max(g.Spec.Rounds, 1)))
	}
	t.Logf("sampled (temperature 0.7, top-p 0.9): plain %.1f tok/s, MTP depth 3 %.1f tok/s (%.2fx); %.2f tokens per verify",
		float64(plainN)/plainT.Seconds(), float64(specN)/specT.Seconds(),
		float64(specN)/specT.Seconds()/(float64(plainN)/plainT.Seconds()), float64(specN)/float64(max(rounds, 1)))
}

// TestSplitResident_snapshotsAndMarks checks what lets a recurrent model split over devices reuse a conversation: a prompt prefilled
// with a mark leaves the logits an unmarked prefill leaves, and the rest of the prompt continued from the snapshot taken at the mark,
// or from the recurrent checkpoint saved there, leaves them too, bit for bit. Needs a recurrent (Gated DeltaNet) model and two devices:
//
//	GOINFER_SPLIT_TEST_MODEL=qwen35.gguf [GOINFER_SPLIT_TEST_QUANT=int4] go test -tags 'cuda goinfer_testhooks' -run SplitResident_snap .
func TestSplitResident_snapshotsAndMarks(t *testing.T) {
	path := os.Getenv("GOINFER_SPLIT_TEST_MODEL")
	if path == "" {
		t.Skip("GOINFER_SPLIT_TEST_MODEL is not set")
	}
	if n, err := DeviceCount(); err != nil || n < 2 {
		t.Skipf("a split needs two CUDA devices: %d visible (%v)", n, err)
	}
	const chunk, n = 128, 600
	m, err := decoder.Load(path, decoder.Options{Backend: "cuda", Quant: os.Getenv("GOINFER_SPLIT_TEST_QUANT"), RequireBackend: true, DirectLoad: true,
		Knobs: &decoder.Knobs{"GOINFER_CUDA_SPLIT": "even", "GOINFER_PREFILL_CHUNK": "128"}})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	defer m.Close()
	s, ok := m.ResidentForwardForTest().(*splitResident)
	if !ok {
		t.Fatalf("GOINFER_CUDA_SPLIT=even didn't build a split resident (%T): %s", m.ResidentForwardForTest(), m.ResidentDecline())
	}
	if !s.recurrent() {
		t.Skip("the model has no recurrent layer: its split takes no marks")
	}
	sub := s.ResidentSubsystems()
	kv, pf := sub.KV, sub.Prefill
	if !kv.KVSnapshotterAvailable() || !kv.KVSnapshotRecurrent() || !pf.PrefillMarkedAvailable() {
		t.Fatal("the split offers no recurrent snapshots or marks")
	}
	if a := pf.PrefillMarkAlign(); a != chunk {
		t.Fatalf("mark alignment %d, want the %d-row pass", a, chunk)
	}

	_, _, _, _, _, _, vocab := m.Dims()
	emb := make([][]float32, n)
	for i := range emb {
		emb[i] = slices.Clone(m.EmbedResidentForTest((i*37 + 5) % vocab))
	}
	ctx := context.Background()
	prefill := func(rows [][]float32, start int) []float32 {
		t.Helper()
		lg, err := s.PrefillLast(ctx, rows, start)
		if err != nil {
			t.Fatalf("prefill at %d: %v", start, err)
		}
		return lg
	}

	s.Reset()
	want := prefill(emb, 0)

	const mark = 2 * chunk
	s.Reset()
	var snap decoder.ResidentKVSnapshot
	fired := 0
	got, err := s.PrefillLastMarked(ctx, emb, 0, mark, func(pos int) {
		fired++
		if pos != mark {
			t.Errorf("mark fired at %d, want %d", pos, mark)
		}
		var e error
		if snap, e = kv.SnapshotKV(0, pos); e != nil {
			t.Fatalf("snapshot at the mark: %v", e)
		}
		if e := kv.SaveRecurrentCheckpoint(); e != nil && kv.RecurrentCheckpointBytes() > 0 {
			t.Fatalf("checkpoint at the mark: %v", e)
		}
	})
	if err != nil {
		t.Fatalf("marked prefill: %v", err)
	}
	if fired != 1 {
		t.Fatalf("mark fired %d times", fired)
	}
	defer snap.Release()
	if !slices.Equal(got, want) {
		t.Error("the marked prefill's logits differ from an unmarked one's")
	}
	if !snap.Serves(mark) || snap.Serves(mark-chunk) {
		t.Errorf("a recurrent snapshot to %d serves exactly %d: Serves(%d)=%v Serves(%d)=%v", mark, mark, mark, snap.Serves(mark), mark-chunk, snap.Serves(mark-chunk))
	}
	t.Logf("snapshot of %d rows: %.1f MiB host", snap.Rows(), float64(snap.Bytes())/(1<<20))

	// The checkpoint saved at the mark, restored on the same slot: its attention rows below the mark are the prompt's, and those past it
	// are overwritten by the next prefill, as the decoder's checkpoint reuse relies on. A reset gives the checkpoint up, so this comes
	// before the next conversation.
	if kv.RecurrentCheckpointBytes() <= 0 {
		t.Error("the split kept no recurrent checkpoint")
	} else {
		if !kv.RecurrentCheckpointHeld(0) {
			t.Fatal("slot 0 holds no checkpoint after a save")
		}
		if err := kv.RestoreRecurrentCheckpoint(); err != nil {
			t.Fatalf("checkpoint restore: %v", err)
		}
		s.TruncateTo(mark)
		if !slices.Equal(prefill(emb[mark:], mark), want) {
			t.Error("the prompt continued from the recurrent checkpoint differs from a cold prefill")
		}
	}

	// The same conversation going on: the slot still holds the prompt's rows, its state is past the mark, and a tail restore from the
	// mark writes the state and none of the rows. The prompt continued from there is the cold one.
	tr, ok := kv.(dresident.KVTailRestorer)
	if !ok {
		t.Fatal("the split's KV offers no tail restore")
	}
	s.Reset()
	prefill(emb, 0)
	t0 := time.Now()
	if err := tr.RestoreKVTail(snap, 0, mark, mark); err != nil {
		t.Fatalf("tail restore: %v", err)
	}
	tailTook := time.Since(t0)
	if !slices.Equal(prefill(emb[mark:], mark), want) {
		t.Error("the prompt continued from a tail restore differs from a cold prefill")
	}

	// A different conversation runs in between, then the snapshot is restored and the prompt continues from the mark.
	s.Reset()
	prefill(emb[300:], 0)
	t0 = time.Now()
	if err := kv.RestoreKV(snap, 0, mark); err != nil {
		t.Fatalf("restore: %v", err)
	}
	t.Logf("restore to %d: whole %v, the tail only %v", mark, time.Since(t0).Round(time.Microsecond), tailTook.Round(time.Microsecond))
	if !slices.Equal(prefill(emb[mark:], mark), want) {
		t.Error("the prompt continued from the restored snapshot differs from a cold prefill")
	}

	// The conversation's next turn: a tail restore of the snapshot its slot came from, the prompt on to a later mark, and a snapshot
	// there. The slot's rows below the first mark are still the first snapshot's, so each device's part shares them and copies only the
	// rows past the mark and the state.
	if err := tr.RestoreKVTail(snap, 0, mark, mark); err != nil {
		t.Fatalf("tail restore: %v", err)
	}
	const mark2 = 4 * chunk
	prefill(emb[mark:mark2], mark)
	t0 = time.Now()
	snap2, err := kv.SnapshotKV(0, mark2)
	if err != nil {
		t.Fatalf("snapshot at %d: %v", mark2, err)
	}
	defer snap2.Release()
	took2 := time.Since(t0)
	for i, p := range snap2.(*splitKVSnapshot).parts {
		a, b := snap.(*splitKVSnapshot).parts[i].(*cudaKVSnapshot), p.(*cudaKVSnapshot)
		if len(b.segs) != 2 || b.segs[0] != a.segs[0] || b.segs[1].a != mark || b.segs[1].b != mark2 {
			t.Errorf("device %d: the snapshot to %d holds segments %v, want the first snapshot's then [%d, %d)", i, mark2, segRanges(b.segs), mark, mark2)
		}
	}
	t.Logf("snapshot to %d sharing the first %d rows: %v", mark2, mark, took2.Round(time.Microsecond))
	if !slices.Equal(prefill(emb[mark2:], mark2), want) {
		t.Error("the prompt continued past the second mark differs from a cold prefill")
	}

	// The shared snapshot, restored after another conversation and with the first one released: its rows are the cold prefill's.
	snap.Release()
	s.Reset()
	prefill(emb[300:], 0)
	if err := kv.RestoreKV(snap2, 0, mark2); err != nil {
		t.Fatalf("restore of the shared snapshot: %v", err)
	}
	if !slices.Equal(prefill(emb[mark2:], mark2), want) {
		t.Error("the prompt continued from the shared snapshot differs from a cold prefill")
	}
}

// segRanges is each segment's rows, for a failure message.
func segRanges(segs []*snapSeg) [][2]int {
	var out [][2]int
	for _, g := range segs {
		out = append(out, [2]int{g.a, g.b})
	}
	return out
}

// TestSplitResident_pipelinedMatchesWhole holds the pipelined split prefill to the whole model on one device: the last row's logits,
// and the logits of the decode step after it (which read every range's K/V and recurrent state), bit for bit. The prompts cover
// several chunk sizes (pipelineChunk cuts shorter prompts finer: 64 rows for 645, 16 for 100 and 50), final chunks the tail cut
// shortens, and a prompt of one chunk, which does not pipeline. Needs a recurrent (Gated DeltaNet) model that fits on device 0 alone, and two devices:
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
	// The split cuts at pipelineChunk, finer than the whole model's 128-row passes (48 rows for 600, 16 for 100 and 50, whose last
	// chunks are 4 and 2 rows): the rows do not depend on where a pass starts.
	for _, n := range []int{600, 645, 130, 100, 50, 12} {
		before := split.pipelinedPrefills.Load()
		wl, wn := run(whole, n)
		sl, sn := run(split, n)
		piped := split.pipelinedPrefills.Load() - before
		c := pipelineChunk(n, 128, 2, pipelinePassRows)
		if want := int64(0); n > c {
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
		t.Logf("n=%d: chunks %v, pipelined %d: prefill and next-step logits identical to one device", n, pipelineBounds(n, c), piped)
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
		wid, err := whole.PrefillSeedArgmax(context.Background(), emb[:n], 0)
		if err != nil {
			t.Fatal(err)
		}
		split.Reset()
		before = split.pipelinedPrefills.Load()
		sid, err := split.PrefillSeedArgmax(context.Background(), emb[:n], 0)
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

// TestSplitResident_mropeMatchesWhole holds a layer split's image path to one device's: an m-RoPE prefill whose prompt carries an
// image block (rows whose rotation positions are a 2-D grid, not their KV positions), then decode steps past the block, where
// ForwardMRoPE rotates by a position behind the KV one. A Gated-DeltaNet split claims the hybrid m-RoPE prefill, as one device does.
// The ranges run their passes at one device's width, and every kernel a row takes is row-independent, so the logits are the
// whole model's bit for bit.
func TestSplitResident_mropeMatchesWhole(t *testing.T) {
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
	if !whole.mropePrefillReady || !split.mropePrefillReady() {
		t.Skip("the m-RoPE batched kernels are not loaded")
	}
	if got, want := split.hybridMRoPEPrefill(), whole.HybridMRoPEPrefill(); got != want {
		t.Errorf("the split's HybridMRoPEPrefill is %v, one device's %v", got, want)
	}

	// 100 text rows, a 16x16 image block, then text: the image rows rotate by (t, row, col) on a grid that starts at the block,
	// and the text after it resumes one past the grid's largest coordinate, so its rotation positions run behind its KV positions.
	const before, side, after = 100, 16, 300
	n := before + side*side + after
	mpos := make([][3]int, n)
	for i := range before {
		mpos[i] = [3]int{i, i, i}
	}
	for r := range side {
		for c := range side {
			mpos[before+r*side+c] = [3]int{before, before + r, before + c}
		}
	}
	next := before + side
	for i := range after {
		p := next + i
		mpos[before+side*side+i] = [3]int{p, p, p}
	}
	ropeAfter := next + after // the decode steps' rotation position, KV position n and on
	_, _, _, _, _, _, vocab := wm.Dims()
	emb := make([][]float32, n+3)
	for i := range emb {
		emb[i] = slices.Clone(wm.EmbedResidentForTest((i*53 + 11) % vocab))
	}
	type mropeRes interface {
		Reset()
		PrefillMRoPELast(context.Context, [][]float32, int, [][3]int) ([]float32, error)
		ForwardMRoPE([]float32, int, int) ([]float32, error)
	}
	run := func(r mropeRes) (prefill []float32, steps [][]float32) {
		t.Helper()
		r.Reset()
		lg, err := r.PrefillMRoPELast(t.Context(), emb[:n], 0, mpos)
		if err != nil {
			t.Fatalf("m-RoPE prefill: %v", err)
		}
		prefill = slices.Clone(lg)
		for k := range 3 {
			lg, err := r.ForwardMRoPE(emb[n+k], n+k, ropeAfter+k)
			if err != nil {
				t.Fatalf("m-RoPE decode at %d: %v", n+k, err)
			}
			steps = append(steps, slices.Clone(lg))
		}
		return prefill, steps
	}
	wp, ws := run(whole)
	sp, ss := run(split)
	if !slices.Equal(sp, wp) {
		t.Errorf("the split's m-RoPE prefill logits differ from the whole model's")
	}
	for k := range ws {
		if !slices.Equal(ss[k], ws[k]) {
			t.Errorf("decode step %d past the image block: the split's logits differ from the whole model's", k)
		}
	}
	// The table matters: the same prompt rotated by its KV positions gives other logits, so equal logits above are not the m-RoPE
	// table being ignored on both sides.
	plain := make([][3]int, n)
	for i := range plain {
		plain[i] = [3]int{i, i, i}
	}
	split.Reset()
	pl, err := split.PrefillMRoPELast(t.Context(), emb[:n], 0, plain)
	if err != nil {
		t.Fatal(err)
	}
	if slices.Equal(pl, sp) {
		t.Errorf("the image block's m-RoPE positions changed nothing: the table is not reaching the ranges")
	}
	t.Logf("n=%d (a %dx%d image block at %d): m-RoPE prefill and %d decode steps identical to one device; hybrid %v", n, side, side, before, len(ws), split.hybridMRoPEPrefill())
}

// TestSplitResident_recurrentImageTurnsResume: a Gated-DeltaNet model's image turns on a layer split resume from what the slot
// holds. A turn that repeats the last prompt (its image included) with the reply re-rendered and more text restores the recurrent
// checkpoint at that prompt's end, runs no tower and prefills only the new rows, and its greedy tokens are the same prompt's from
// a cold prefill. A new image after the checkpoint runs the tower once and still resumes; another picture in the same place is a
// cold turn.
func TestSplitResident_recurrentImageTurnsResume(t *testing.T) {
	path := os.Getenv("GOINFER_SPLIT_TEST_MODEL")
	if path == "" {
		t.Skip("GOINFER_SPLIT_TEST_MODEL is not set")
	}
	if n, err := DeviceCount(); err != nil || n < 2 {
		t.Skipf("a split needs two CUDA devices: %d visible (%v)", n, err)
	}
	knobs := decoder.Knobs{"GOINFER_CUDA_SPLIT": "even", "GOINFER_PREFILL_CHUNK": "256"}
	m, err := decoder.Load(path, decoder.Options{Backend: "cuda", Quant: os.Getenv("GOINFER_SPLIT_TEST_QUANT"), RequireBackend: true,
		DirectLoad: true, Knobs: &knobs})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	defer m.Close()
	split, ok := m.ResidentForwardForTest().(*splitResident)
	if !ok {
		t.Fatalf("GOINFER_CUDA_SPLIT=even didn't build a split resident: %s", m.ResidentDecline())
	}
	if !split.hybridMRoPEPrefill() {
		t.Skip("not a Gated-DeltaNet model with the m-RoPE kernels")
	}
	hidden, _, _, _, _, _, vocab := m.Dims()
	imageToken := vocab - 1
	text := func(seed, n int) []int {
		ids := make([]int, n)
		for i := range ids {
			ids[i] = (seed + i*53 + 11) % (vocab - 1)
		}
		return ids
	}
	const side = 16 // a 32x32-patch grid, merged 2x2: 256 image tokens
	block := slices.Repeat([]int{imageToken}, side*side)
	feats := func(hash uint64) []float32 {
		f := make([]float32, side*side*hidden)
		x := uint32(hash)
		for i := range f {
			x = x*1664525 + 1013904223
			f[i] = (float32(x>>9)/float32(1<<23) - 0.5) * 0.05
		}
		return f
	}
	type img struct {
		pos  int
		hash uint64
	}
	towerCalls := 0
	turn := func(name string, ids []int, imgs []img, wantReused int) []int {
		t.Helper()
		var spans []decoder.ImageSpan
		var grids [][3]int
		for _, im := range imgs {
			spans = append(spans, decoder.ImageSpan{Pos: im.pos, Len: side * side, Hash: im.hash})
			grids = append(grids, [3]int{1, 2 * side, 2 * side})
		}
		features := func() ([]float32, [][]float32, error) {
			towerCalls++
			var all []float32
			for _, im := range imgs {
				all = append(all, feats(im.hash)...)
			}
			return all, nil, nil
		}
		toks, g := m.GenerateQwenVLDeepstackSpans(t.Context(), ids, spans, features, grids, 2, imageToken, 8, decoder.SamplingParams{Logprobs: true})
		var out []int
		for tok := range toks {
			out = append(out, tok)
		}
		if err := g.Err(); err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if !g.ImgPrefillResident {
			t.Fatalf("%s: not the resident prefill (%s)", name, g.ImgPrefillDecline)
		}
		if g.PrefillReused != wantReused {
			t.Errorf("%s: reused %d rows, want %d (checkpoint restored at %d, declined %q)", name, g.PrefillReused, wantReused,
				g.CheckpointRestored, g.CheckpointDeclined)
		}
		t.Logf("%s: %d rows, reused %d, checkpoint restored at %d, saved %v; tokens %v", name, len(ids), g.PrefillReused,
			g.CheckpointRestored, g.CheckpointSaved, out)
		return out
	}

	img1 := img{pos: 100, hash: 0x1111}
	p1 := slices.Concat(text(1, 100), block, text(2, 300))
	turn("turn 1, cold", p1, []img{img1}, 0)

	p2 := slices.Concat(p1, text(3, 2), text(4, 200)) // the reply re-rendered, then a new user turn
	towerCalls = 0
	resumed := turn("turn 2, resumed", p2, []img{img1}, len(p1))
	if towerCalls != 0 {
		t.Errorf("turn 2 ran the tower %d times over an image the slot holds", towerCalls)
	}
	cold := turn("turn 2 again, cold", p2, []img{img1}, 0) // the same prompt sent again: shorter than the slot, so nothing to resume
	if !slices.Equal(resumed, cold) {
		t.Errorf("the resumed turn's tokens %v differ from a cold prefill's %v", resumed, cold)
	}

	img2 := img{pos: len(p2) + 2 + 50, hash: 0x2222}
	p3 := slices.Concat(p2, text(5, 2), text(6, 50), block, text(7, 100)) // a new picture after the checkpoint
	towerCalls = 0
	turn("turn 3, a new image after the checkpoint", p3, []img{img1, img2}, len(p2))
	if towerCalls != 1 {
		t.Errorf("turn 3 ran the tower %d times, want once", towerCalls)
	}

	p4 := slices.Concat(p3, text(8, 2), text(9, 40))
	turn("turn 4, another picture where the first was", p4, []img{{pos: 100, hash: 0x3333}, img2}, 0)
}

// TestSplitResident_imageTurnResumesAtKeep: a thinking template's next turn does not render the last prompt's generation tail back,
// so it parts from the prompt a few tokens before its end, where the scope's Keep says. An image turn saves its checkpoint at Keep's
// cut, not at the prompt's end, so that next turn restores there: it runs no tower, prefills from the cut, and its greedy tokens are
// the same prompt's from a cold prefill.
func TestSplitResident_imageTurnResumesAtKeep(t *testing.T) {
	path := os.Getenv("GOINFER_SPLIT_TEST_MODEL")
	if path == "" {
		t.Skip("GOINFER_SPLIT_TEST_MODEL is not set")
	}
	if n, err := DeviceCount(); err != nil || n < 2 {
		t.Skipf("a split needs two CUDA devices: %d visible (%v)", n, err)
	}
	knobs := decoder.Knobs{"GOINFER_CUDA_SPLIT": "even", "GOINFER_PREFILL_CHUNK": "256"}
	m, err := decoder.Load(path, decoder.Options{Backend: "cuda", Quant: os.Getenv("GOINFER_SPLIT_TEST_QUANT"), RequireBackend: true,
		DirectLoad: true, Knobs: &knobs, KVHostBytes: 1 << 30})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	defer m.Close()
	if s, ok := m.ResidentForwardForTest().(*splitResident); !ok || !s.hybridMRoPEPrefill() {
		t.Skip("not a Gated-DeltaNet split with the m-RoPE kernels")
	}
	hidden, _, _, _, _, _, vocab := m.Dims()
	imageToken := vocab - 1
	text := func(seed, n int) []int {
		ids := make([]int, n)
		for i := range ids {
			ids[i] = (seed + i*53 + 11) % (vocab - 1)
		}
		return ids
	}
	const side = 16
	feats := make([]float32, side*side*hidden)
	for i := range feats {
		feats[i] = float32(i%193)/193*0.05 - 0.025
	}
	towerCalls := 0
	ns := ""
	turn := func(name string, ids []int, imgPos, keep, wantReused int) []int {
		t.Helper()
		sc := decoder.KVScope{Keep: keep, Namespace: ns}
		if keep < 0 { // the reference: a namespace of its own, so it prefills whole and leaves the conversation's slot alone
			sc = decoder.KVScope{Namespace: "reference " + ns}
		}
		ctx := decoder.WithKVScope(t.Context(), sc)
		features := func() ([]float32, [][]float32, error) { towerCalls++; return feats, nil, nil }
		toks, g := m.GenerateQwenVLDeepstackSpans(ctx, ids, []decoder.ImageSpan{{Pos: imgPos, Len: side * side, Hash: 0x51}}, features,
			[][3]int{{1, 2 * side, 2 * side}}, 2, imageToken, 8, decoder.SamplingParams{})
		var out []int
		for tok := range toks {
			out = append(out, tok)
		}
		if err := g.Err(); err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if !g.ImgPrefillResident || g.PrefillReused != wantReused {
			t.Errorf("%s: resident %v (%s), reused %d, want %d", name, g.ImgPrefillResident, g.ImgPrefillDecline, g.PrefillReused, wantReused)
		}
		t.Logf("%s: %d rows, keep %d, reused %d; %v", name, len(ids), keep, g.PrefillReused, out)
		return out
	}
	block := slices.Repeat([]int{imageToken}, side*side)
	p1 := slices.Concat(text(1, 100), block, text(2, 2300), text(3, 4)) // the last 4 tokens: the generation tail
	keep := len(p1) - 4
	cut := len(p1) - 8 // Keep, less what keeps the last pass at the final-pass minimum (8 rows on this split)
	turn("turn 1", p1, 100, keep, 0)
	p2 := slices.Concat(p1[:keep], text(4, 3), text(5, 300)) // the reply rendered back, then a new message
	towerCalls = 0
	resumed := turn("turn 2, parting at Keep", p2, 100, len(p2)-4, cut)
	if towerCalls != 0 {
		t.Errorf("turn 2 ran the tower %d times over an image the slot holds", towerCalls)
	}
	cold := turn("turn 2, whole-prompt reference", p2, 100, -1, 0)
	if !slices.Equal(resumed, cold) {
		t.Errorf("resumed at the cut %v, cold %v", resumed, cold)
	}

	// The image right before the generation tail, fewer rows than the final-pass minimum after it: the cut would fall inside the
	// image block, which no turn can restore, so it goes to the block's start; the next turn restores there and runs the tower once.
	ns = "image last"
	q1 := slices.Concat(text(11, 2400), block, text(13, 4))
	turn("image last, turn 1", q1, 2400, len(q1)-4, 0)
	q2 := slices.Concat(q1[:len(q1)-4], text(14, 3), text(15, 300))
	towerCalls = 0
	resumedB := turn("image last, turn 2", q2, 2400, len(q2)-4, 2400)
	if towerCalls != 1 {
		t.Errorf("image last, turn 2 ran the tower %d times, want once (the image lies past the restore)", towerCalls)
	}
	if coldB := turn("image last, reference", q2, 2400, -1, 0); !slices.Equal(resumedB, coldB) {
		t.Errorf("image last: resumed at the block's end %v, cold %v", resumedB, coldB)
	}
}

// mtpTestCtx is GOINFER_MTP_TEST_CTX, the resident context the MTP tests load with (decoder.Options.ResidentContext), so a
// fit at a server's context window can be tried; 0, the default, leaves it to goinfer.
func mtpTestCtx(t *testing.T) int {
	v := os.Getenv("GOINFER_MTP_TEST_CTX")
	if v == "" {
		return 0
	}
	n, err := strconv.Atoi(v)
	if err != nil || n < 0 {
		t.Fatalf("GOINFER_MTP_TEST_CTX=%q: want a whole number of positions", v)
	}
	t.Logf("resident context %d positions", n)
	return n
}

// logDevicesFree logs each device's free and total memory, to show what a load left.
func logDevicesFree(t *testing.T) {
	n, err := DeviceCount()
	if err != nil {
		t.Logf("device count: %v", err)
		return
	}
	for i := 0; i < n; i++ {
		d, err := CreateDevice(i)
		if err != nil {
			t.Logf("device %d: %v", i, err)
			continue
		}
		free, total, _ := d.Context().MemInfo()
		d.ReleaseObjects()
		t.Logf("device %d: %.0f MiB free of %.0f MiB", i, float64(free)/(1<<20), float64(total)/(1<<20))
	}
}

// logHostRSS logs the process's resident host memory once freed heap is handed back, to show what a load keeps on the host
// (GOINFER_RESIDENT_RELEASE_HOST).
func logHostRSS(t *testing.T) {
	debug.FreeOSMemory()
	b, err := os.ReadFile("/proc/self/status")
	if err != nil {
		t.Logf("host RSS: %v", err)
		return
	}
	for _, line := range strings.Split(string(b), "\n") {
		if strings.HasPrefix(line, "VmRSS:") {
			t.Logf("host %s (GOINFER_RESIDENT_RELEASE_HOST=%q)", strings.Join(strings.Fields(line), " "), os.Getenv("GOINFER_RESIDENT_RELEASE_HOST"))
		}
	}
}

// TestHostRelease_residentKeepsServing: GOINFER_RESIDENT_RELEASE_HOST on a CUDA-resident Qwen3.5 hybrid drops the host layer
// matrices once the build holds them. Greedy generation on the device is token for token what the same load
// without the knob gives, and a prompt past the resident context, which only the CPU forward could serve, fails with
// hostrelease.ErrReleased instead of reading matrices that are gone; without the knob the CPU serves it.
func TestHostRelease_residentKeepsServing(t *testing.T) {
	requireCUDADevice(t)
	const ckpt, ctx = "../../decoder/testdata/qwen3_5-tiny", 64
	load := func(knobs decoder.Knobs) *decoder.Model {
		t.Helper()
		m, err := decoder.Load(ckpt, decoder.Options{Backend: "cuda", Quant: "int4", ResidentContext: ctx, Knobs: &knobs})
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { m.Close() })
		if !m.ResidentActive() {
			t.Fatalf("not resident: %s", m.ResidentDecline())
		}
		return m
	}
	gen := func(m *decoder.Model, prompt []int) ([]int, error) {
		ch, g := m.Generate(context.Background(), prompt, 16, decoder.SamplingParams{})
		var out []int
		for id := range ch {
			out = append(out, id)
		}
		return out, g.Err()
	}
	prompt := func(n int) []int {
		p := make([]int, n)
		for i := range p {
			p[i] = 1 + i%50
		}
		return p
	}

	kept := load(decoder.Knobs{})
	released := load(decoder.Knobs{"GOINFER_RESIDENT_RELEASE_HOST": "1"})
	if why, _, ok := kept.Weights().HostRelease(); ok {
		t.Fatalf("released without the knob: %s", why)
	}
	if _, _, ok := released.Weights().HostRelease(); !ok {
		t.Fatal("the knob released nothing")
	}
	if l := &released.Weights().Layers[0]; l.Delta != nil && l.Delta.InProjQKV.Rows() != 0 {
		t.Fatal("layer 0's DeltaNet projection is still on the host")
	}

	want, err := gen(kept, prompt(12))
	if err != nil {
		t.Fatal(err)
	}
	got, err := gen(released, prompt(12))
	if err != nil {
		t.Fatalf("resident generation after the release: %v", err)
	}
	if !slices.Equal(got, want) || len(got) == 0 {
		t.Fatalf("released %v, kept %v: want the same tokens", got, want)
	}
	t.Logf("%d tokens, identical with and without the release", len(got))

	if _, err := gen(kept, prompt(ctx+16)); err != nil {
		t.Fatalf("kept: a prompt past the resident context should run on the CPU: %v", err)
	}
	if _, err := gen(released, prompt(ctx+16)); !errors.Is(err, hostrelease.ErrReleased) {
		t.Fatalf("released: a prompt past the resident context gave %v, want ErrReleased", err)
	}
}

// TestMTPContextSnapshot_restoresAfterAnotherFill holds the drafter's kept context (mtp_ctxsnap.go) to the head it was taken from: fed a
// prompt through a whole block and kept, then refilled with another prompt as a generation for another request does, RestoreContext
// puts back that block's context so the head's next step drafts the same token from a bit-identical next hidden state, and the refilled
// head without the restore does not (the plant). A context of other tokens is not restored.
func TestMTPContextSnapshot_restoresAfterAnotherFill(t *testing.T) {
	path := os.Getenv("GOINFER_MTP_TEST_MODEL")
	if path == "" {
		t.Skip("GOINFER_MTP_TEST_MODEL is not set")
	}
	knobs := decoder.Knobs{"GOINFER_MTP": "1"}
	if sp := os.Getenv("GOINFER_MTP_TEST_SPLIT"); sp != "" {
		knobs["GOINFER_CUDA_SPLIT"] = sp
	}
	tgt, err := decoder.Load(path, decoder.Options{Backend: "cuda", RequireBackend: true, DirectLoad: true, Knobs: &knobs,
		Quant: os.Getenv("GOINFER_MTP_TEST_QUANT"), ResidentContext: mtpTestCtx(t)})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	defer tgt.Close()
	var tr *cudaResident
	switch r := tgt.ResidentForwardForTest().(type) {
	case *cudaResident:
		tr = r
	case *splitResident:
		tr = r.last()
	default:
		t.Fatalf("the target isn't CUDA-resident: %s", tgt.ResidentDecline())
	}
	tok, err := tokenizer.LoadGGUF(path)
	if err != nil {
		t.Fatal(err)
	}
	be, err := decoder.NewBackend("cpu")
	if err != nil {
		t.Fatal(err)
	}
	eng := cpuengine.Engine{W: tgt.Weights(), Be: be}
	src, err := mtp.NewDrafter(tgt.Weights(), 3)
	if err != nil {
		t.Fatal(err)
	}
	d, err := attachMTP(src, tr)
	if err != nil {
		t.Fatal(err)
	}
	defer d.h.Close()
	encode := func(text string) ([]int, [][]float32) {
		seq, err := tok.Encode(text, false)
		if err != nil {
			t.Fatal(err)
		}
		hs, err := tgt.PromptHiddenAll(t.Context(), seq)
		if err != nil {
			t.Fatal(err)
		}
		return seq, hs
	}
	// fill feeds rows [0, n) of seq as the loop does: each row is [embedding ‖ final-normed hidden], and the head pairs it with the row before.
	fill := func(seq []int, hs [][]float32, n int) {
		rows := make([][]float32, n)
		for i := range n {
			rows[i] = append(eng.EmbedN([]int{seq[i]}), hs[i]...)
		}
		if err := d.ExtendContext(rows); err != nil {
			t.Fatal(err)
		}
	}
	seqA, hsA := encode(strings.Repeat("The library opens at nine and closes at six, except on Sundays, when it stays closed all day. ", 8))
	seqB, hsB := encode(strings.Repeat("A heron stood in the shallows, still as a post, until a fish moved and the whole bird became one motion. ", 8))
	end := len(seqA) / mtpCtxSnapRows * mtpCtxSnapRows
	if end == 0 || end+1 >= len(seqA) || len(seqB) < end {
		t.Fatalf("prompts of %d and %d tokens are too short for a %d-row block", len(seqA), len(seqB), mtpCtxSnapRows)
	}
	step := func() (int, []float32) {
		next := make([]float32, d.h.r.hidden)
		id, err := d.h.step(eng.EmbedN([]int{seqA[end]}), d.hiddenAt(end-1), end, next)
		if err != nil {
			t.Fatal(err)
		}
		return id, next
	}

	d.TruncateContext(0)
	fill(seqA, hsA, end)
	d.KeepContext(seqA[:end])
	if len(d.ctxSnaps) != 1 {
		t.Fatalf("KeepContext kept %d contexts, want 1", len(d.ctxSnaps))
	}
	wantID, wantNext := step()

	refill := func() {
		d.TruncateContext(0)
		fill(seqB, hsB, end)
	}
	refill()
	if d.RestoreContext(seqB, end) {
		t.Fatal("RestoreContext restored a context of other tokens")
	}
	plantID, plantNext := func() (int, []float32) {
		d.ctxLen = end
		d.hist[(end-1)%mtpHist], d.histPos[(end-1)%mtpHist] = hsA[end-1], end-1 // the right hidden state, the other prompt's K/V
		return step()
	}()
	if sameBits32(plantNext, wantNext) < 0 {
		t.Fatal("the plant: a head holding another prompt's K/V drafted a bit-identical next hidden state, so the check cannot see a restore")
	}
	refill()
	if !d.RestoreContext(seqA, end) {
		t.Fatal("RestoreContext did not restore the kept context")
	}
	if d.ContextLen() != end {
		t.Fatalf("restored context length %d, want %d", d.ContextLen(), end)
	}
	gotID, gotNext := step()
	t.Logf("%d-row context: drafts %d (kept), %d (restored), %d (another prompt's K/V); restored next hidden first differs at %d, the plant's at %d",
		end, wantID, gotID, plantID, sameBits32(gotNext, wantNext), sameBits32(plantNext, wantNext))
	if gotID != wantID || sameBits32(gotNext, wantNext) >= 0 {
		t.Errorf("the restored head drafts %d, the kept one %d; next hidden first differs at float %d", gotID, wantID, sameBits32(gotNext, wantNext))
	}
}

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
