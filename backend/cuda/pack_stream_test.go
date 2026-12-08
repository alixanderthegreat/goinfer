//go:build cuda && goinfer_testhooks

package cuda

import (
	"bytes"
	"errors"
	"runtime"
	"slices"
	"strings"
	"testing"

	"github.com/townsendmerino/aikit/v2/linalg"
	gpu "github.com/townsendmerino/goinfer/backend/cuda/internal/gpudev"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"

	"github.com/townsendmerino/goinfer/decoder"
)

// The streaming pack's gates (docs/measurements/cuda-stream-pack-2026-10-18/README.md): G-S1 device bytes identical to packWeight+upW, G-S2a host bytes
// allocated per tensor are the staging block, G-S2b nothing is packed while planning, G-S3 a decline allocates nothing.
//
//	go test -count=1 -timeout 10m -tags 'cuda goinfer_testhooks' -run '^TestPackStream_' -v ./cuda/

func streamRig(t *testing.T) *cudaResident {
	t.Helper()
	dev, err := CreateSystemDefaultDevice()
	if err != nil {
		t.Skipf("no cuda device: %v", err)
	}
	t.Cleanup(dev.ReleaseObjects)
	return &cudaResident{dev: dev, line: mem.LineTest} // the rig drives the build's helpers outside a build
}

func withStage(t *testing.T, words int) {
	t.Helper()
	old := stagePackWords
	stagePackWords = words
	t.Cleanup(func() { stagePackWords = old })
}

// streamWeights returns one weight of each kind packWeight takes, with shapes that are not a whole number of rows per staging block.
func streamWeights() map[string]linalg.WeightMat {
	fill := func(n int, seed uint32) []float32 {
		f := make([]float32, n)
		s := seed
		for i := range f {
			s = s*1664525 + 1013904223
			f[i] = float32(int32(s>>8)%2000-1000) / 700
		}
		return f
	}
	const N, K = 70, 512
	q4k := make([]byte, N*K/256*144)
	s := uint32(99)
	for i := range q4k {
		s = s*1664525 + 1013904223
		q4k[i] = byte(s >> 13)
	}
	k4, err := linalg.WrapQ4K(q4k, N, K)
	if err != nil {
		panic(err)
	}
	return map[string]linalg.WeightMat{
		"int4":      linalg.QuantizeInt4(fill(N*K, 1), N, K, 32),
		"int8":      linalg.QuantizeInt8(fill(N*K, 2), N, K, true),
		"q4k":       k4,
		"f32->int8": linalg.WrapF32(fill(N*K, 3), N, K),
		// a bf16 weight, a block drafter's (AttachDrafter streams it): widened row by row and quantized to int8
		"bf16->int8": linalg.QuantizeBF16(fill(N*K, 4), N, K),
	}
}

// deviceBytes reads a device buffer back as bytes.
func deviceBytes(t *testing.T, b gpu.Buffer, bytesLen int) []byte {
	t.Helper()
	out := make([]byte, bytesLen)
	if err := gpu.Download(b, out); err != nil {
		t.Fatalf("download: %v", err)
	}
	return out
}

func devBytes(t *testing.T, w cudaWQ, h hostW) map[string][]byte {
	t.Helper()
	m := map[string][]byte{"W": deviceBytes(t, w.W, h.nWpk*4)}
	switch h.kind {
	case "int4":
		m["ws16"] = deviceBytes(t, w.ws16, h.nWs16*2)
	case "int8":
		m["ws"] = deviceBytes(t, w.ws, h.nWs*4)
	}
	return m
}

// G-S1: the streamed upload's device bytes are packWeight+upW's, at one block and at several.
func TestPackStream_deviceBytesIdenticalToPackWeight(t *testing.T) {
	r := streamRig(t)
	for name, wm := range streamWeights() {
		plan, err := planWeight(&wm)
		if err != nil {
			t.Fatalf("%s: planWeight: %v", name, err)
		}
		eager, err := packWeight(&wm)
		if err != nil {
			t.Fatalf("%s: packWeight: %v", name, err)
		}
		if plan.kind != eager.kind || plan.nWpk != len(eager.wpk) || plan.nWs != len(eager.ws) || plan.nWs16 != len(eager.ws16) {
			t.Fatalf("%s: the plan names kind %s buffers %d/%d/%d, the packed weight is kind %s buffers %d/%d/%d", name,
				plan.kind, plan.nWpk, plan.nWs, plan.nWs16, eager.kind, len(eager.wpk), len(eager.ws), len(eager.ws16))
		}
		ref := r.upW(eager)
		want := devBytes(t, ref, plan)
		for _, words := range []int{1 << 20, 700, 64, 1} { // one block, then several; 1 forces one row per block
			withStage(t, words)
			r.pk = nil
			got := devBytes(t, r.upW(plan), plan)
			for k, b := range want {
				if !bytes.Equal(got[k], b) {
					i := 0
					for i < len(b) && i < len(got[k]) && b[i] == got[k][i] {
						i++
					}
					t.Errorf("%s, staging %d words: device buffer %s differs from packWeight's (first byte %d of %d)", name, words, k, i, len(b))
				}
			}
		}
	}
	if r.setupErr != nil {
		t.Fatalf("upload error: %v", r.setupErr)
	}
}

// G-S2a: the host bytes a streamed upload allocates are the staging block and a few headers, however large the tensors; the eager path allocates the packed copy.
func TestPackStream_hostBytesAreTheStagingBlockNotTheTensor(t *testing.T) {
	r := streamRig(t)
	const N, K, tensors = 2048, 2048, 6 // each int4 tensor packs to 2 MiB of words + 0.25 MiB of scales
	f := make([]float32, N*K)
	for i := range f {
		f[i] = float32(i%97-48) / 50
	}
	wm := linalg.QuantizeInt4(f, N, K, 32)
	plan, _ := planWeight(&wm)
	withStage(t, 1<<17) // 512 KiB: smaller than a tensor, so a per-tensor allocation shows
	alloc := func(fn func()) uint64 {
		var a, b runtime.MemStats
		runtime.GC()
		runtime.ReadMemStats(&a)
		fn()
		runtime.ReadMemStats(&b)
		return b.TotalAlloc - a.TotalAlloc
	}
	r.pk = nil
	streamed := alloc(func() {
		for range tensors {
			_ = r.upW(plan)
		}
	})
	eagerBytes := alloc(func() {
		for range tensors {
			h, _ := packWeight(&wm)
			_ = r.upW(h)
		}
	})
	packed := uint64(tensors) * uint64(N*K/2+N*K/32*2)
	bound := uint64(stageCount())*uint64(stagePackWords)*4*2 + uint64(tensors)*64<<10 // the staging blocks (words, scales and their widening), plus headers
	if eagerBytes < packed {
		t.Fatalf("VOID: the eager path allocated %d host bytes for %d packed: the fixture is too small to see the difference", eagerBytes, packed)
	}
	if streamed > bound {
		t.Errorf("streaming %d tensors of %d packed bytes allocated %d host bytes; the bound is the staging block, %d (the eager path: %d)", tensors, packed/tensors, streamed, bound, eagerBytes)
	}
}

// G-S2b: planning packs nothing, and the allocation slack priced from planned layers is the slack of the same layers packed.
func TestPackStream_planningPacksNothing(t *testing.T) {
	for name, wm := range streamWeights() {
		plan, _ := planWeight(&wm)
		if len(plan.wpk) != 0 || len(plan.ws) != 0 || len(plan.ws16) != 0 || plan.src == nil {
			t.Errorf("%s: a planned weight holds packed data (%d/%d/%d words) or no source", name, len(plan.wpk), len(plan.ws), len(plan.ws16))
		}
		eager, _ := packWeight(&wm)
		if a, b := packedAllocSlack([]any{[]hostW{plan, plan}}), packedAllocSlack([]any{[]hostW{eager, eager}}); a != b {
			t.Errorf("%s: the allocation slack priced from planned weights is %d, from packed ones %d", name, a, b)
		}
	}
}

// G-S3: a plan declines exactly as packWeight does, before anything is allocated; a model whose last layer declines uploads nothing from the earlier ones.
func TestPackStream_aDeclineAllocatesNothing(t *testing.T) {
	r := streamRig(t)
	good := streamWeights()
	badK := linalg.QuantizeInt4(make([]float32, 8*36), 8, 36, 12)    // K = 36: a multiple of 4, not of 32
	badQ4K, _ := linalg.WrapQ4K(make([]byte, 3*512/256*144), 4, 512) // 3 rows of bytes for 4 rows
	odd := linalg.QuantizeInt8(make([]float32, 8*30), 8, 30, true)   // K = 30: not a multiple of 4
	cases := map[string]linalg.WeightMat{"int4 K%32": badK, "q4k size": badQ4K, "K%4": odd}
	allocs := 0
	allocSeenForTest = func(int) { allocs++ }
	defer func() { allocSeenForTest = nil }()
	for name, wm := range cases {
		_, perr := planWeight(&wm)
		_, kerr := packWeight(&wm)
		if perr == nil || kerr == nil || perr.Error() != kerr.Error() {
			t.Errorf("%s: planWeight %v, packWeight %v: they must decline with the same error", name, perr, kerr)
		}
	}
	// A model of three layers, the last of which declines: the build plans all three before it uploads any.
	layers := []linalg.WeightMat{good["int4"], good["int8"], badK}
	var plans []hostW
	var declined error
	for i := range layers {
		p, err := planWeight(&layers[i])
		if err != nil {
			declined = err
			break
		}
		plans = append(plans, p)
	}
	if declined == nil || len(plans) != 2 {
		t.Fatalf("expected the third layer to decline after two plans, got %v after %d", declined, len(plans))
	}
	if allocs != 0 || r.setupErr != nil {
		t.Errorf("planning and declining allocated %d device buffers (error %v)", allocs, r.setupErr)
	}
}

// G-S3, through the real build: BuildResident accepts every layer before it takes a byte of device memory, so a model that declines at its last layer has
// uploaded nothing from the earlier ones. Read for every build the load makes.
func TestPackStream_buildAllocatesNothingBeforeEveryLayerIsAccepted(t *testing.T) {
	const dir = "../../testdata/llama-attnfa-tiny"
	requireDeviceAndFixture(t, dir)
	var allocs, started, builds int
	allocSeenForTest = func(int) { allocs++ }
	planStartForTest = func() { started = allocs }
	planCompleteForTest = func() {
		builds++
		if d := allocs - started; d != 0 {
			t.Errorf("build %d allocated %d device buffers while it was still accepting layers", builds, d)
		}
	}
	defer func() { allocSeenForTest, planStartForTest, planCompleteForTest = nil, nil, nil }()
	g := kv2Load(t, dir, decoder.Options{ResidentKVSlots: 1, ResidentContext: 256})
	_ = g
	if builds == 0 {
		t.Fatal("VOID: the build never reached the end of planning (the resident was not built)")
	}
	if allocs == 0 {
		t.Error("VOID: the build allocated no device buffers at all")
	}
}

// A row source (planRows, a streamed drafter's matrices) uploads packWeight's device bytes for the same values, at one staging
// block and at several, and a reader that fails is an upload error rather than a weight of garbage.
func TestPackStream_rowSourceBytesIdenticalToPackWeight(t *testing.T) {
	r := streamRig(t)
	kinds := map[string]bool{}
	for name, wm := range streamWeights() {
		if k := wm.Kind(); k != "f32" && k != "bf16" {
			continue
		}
		kinds[wm.Kind().String()] = true
		wm := wm
		N, K := wm.Rows(), wm.Cols()
		eager, err := packWeight(&wm)
		if err != nil {
			t.Fatalf("%s: packWeight: %v", name, err)
		}
		plan, err := planRows(decoder.DrafterRows{Rows: N, Cols: K, Read: func(r0, n int, dst []float32) error {
			for i := range n {
				wm.Row(r0+i, dst[i*K:(i+1)*K])
			}
			return nil
		}})
		if err != nil {
			t.Fatalf("%s: planRows: %v", name, err)
		}
		want := devBytes(t, r.upW(eager), plan)
		for _, words := range []int{1 << 20, 700, 1} {
			withStage(t, words)
			r.pk = nil
			got := devBytes(t, r.upW(plan), plan)
			for k, b := range want {
				if !bytes.Equal(got[k], b) {
					t.Errorf("%s, staging %d words: device buffer %s differs from packWeight's", name, words, k)
				}
			}
		}
	}
	if !kinds["f32"] || !kinds["bf16"] {
		t.Fatalf("streamWeights gave the row-source check kinds %v, want both f32 and bf16", kinds)
	}
	if r.setupErr != nil {
		t.Fatalf("upload error: %v", r.setupErr)
	}
	// a reader that fails only on a later block: one block of all 8 rows, then blocks of 2 rows (an 8-word stage, 4 words a row)
	failing, err := planRows(decoder.DrafterRows{Rows: 8, Cols: 16, Read: func(r0, n int, _ []float32) error {
		if r0+n > 4 {
			return errors.New("read failed")
		}
		return nil
	}})
	if err != nil {
		t.Fatal(err)
	}
	for _, words := range []int{1 << 20, 8} {
		withStage(t, words)
		r.pk = nil
		r.upW(failing)
		if r.setupErr == nil || !strings.Contains(r.setupErr.Error(), "read failed") {
			t.Errorf("staging %d words, a reader failing from row 4: setupErr %v, want the reader's error", words, r.setupErr)
		}
		r.setupErr = nil
	}
}

// TestPlanHeldKQuant_onlyThroughPlanProj: a weight the load holds as Q5_K or Q6_K (a cuda .giw carries them) is planned natively only
// as a projection or the head (buildState.planProj), from its own blocks and only under per-32 activations; planWeight, which the
// drafter, the Mamba projections and the expert stacks call, refuses it by name rather than plan it without that check. No device.
func TestPlanHeldKQuant_onlyThroughPlanProj(t *testing.T) {
	const rows, cols = 3, 512
	for _, c := range []struct {
		kind string
		wrap func([]byte, int, int) (linalg.WeightMat, error)
		rb   int
	}{{"q5k", linalg.WrapQ5K, linalg.Q5KRowBytes(cols)}, {"q6k", linalg.WrapQ6K, linalg.Q6KRowBytes(cols)}} {
		raw := make([]byte, rows*c.rb)
		for i := range raw {
			raw[i] = byte(i * 7)
		}
		wm, err := c.wrap(raw, rows, cols)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := planWeight(&wm); err == nil || !strings.Contains(err.Error(), c.kind) {
			t.Errorf("%s: planWeight planned a held native weight (err %v); only planProj may, under per-32 activations", c.kind, err)
		}
		s := &buildState{actG32: false}
		if _, err := s.planProj(&wm); err == nil {
			t.Errorf("%s: planProj without per-32 activations succeeded, want a decline", c.kind)
		} else if _, ok := errors.AsType[buildDecline](err); !ok {
			t.Errorf("%s: planProj without per-32 activations: err %v, want a decline", c.kind, err)
		}
		s.actG32 = true
		h, err := s.planProj(&wm)
		if err != nil {
			t.Fatalf("%s: planProj: %v", c.kind, err)
		}
		if h.kind != c.kind || h.N != rows || h.K != cols || h.nBytes != len(raw) {
			t.Errorf("%s: planned kind %q %dx%d, %d bytes; want %q %dx%d, %d", c.kind, h.kind, h.N, h.K, h.nBytes, c.kind, rows, cols, len(raw))
		}
		for r := range rows {
			if !bytes.Equal(h.row(r), raw[r*c.rb:(r+1)*c.rb]) {
				t.Errorf("%s: row %d is not the weight's own row %d blocks", c.kind, r, r)
			}
		}
	}
}

// A Qwen4-MoE range's plan holds its routed experts as planned stacks (their members, no packed words), whichever range of a
// split it is.
func TestQwen4Plan_routedExpertsArePlannedNotPacked(t *testing.T) {
	m, err := decoder.Load("../../decoder/testdata/qwen4-moe-tiny", decoder.Options{Backend: "cpu", Quant: "int4"})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	n := m.BackendView().Dims().Layers
	for _, p := range []layerPart{{}, {lo: 0, hi: n / 2, dev: 0}, {lo: n / 2, hi: n, dev: 1, head: true}} {
		s := &buildState{m: m, part: p}
		if err := s.admit(); err != nil {
			t.Fatalf("range %d-%d: admit: %v", p.lo, p.hi, err)
		}
		if err := s.planLayers(); err != nil {
			t.Fatalf("range %d-%d: plan: %v", p.lo, p.hi, err)
		}
		_ = s.kq.Close()
		if len(s.hls) == 0 {
			t.Fatalf("range %d-%d planned no layers", p.lo, p.hi)
		}
		for l, h := range s.hls {
			for name, st := range map[string]hostW{"gate/up": h.expGU, "down": h.expDown} {
				if len(st.wpk) != 0 || len(st.ws16) != 0 || len(st.srcs) == 0 || st.nWpk == 0 {
					t.Errorf("range %d-%d layer %d: the %s stack holds %d packed words and %d members; want none and its members",
						p.lo, p.hi, l, name, len(st.wpk), len(st.srcs))
				}
			}
		}
	}
}

// stackMembers is an int4 expert stack's members: n weights of rows x k, each with its own values.
func stackMembers(n, rows, k int) []*linalg.WeightMat {
	ws := make([]*linalg.WeightMat, n)
	s := uint32(7)
	for i := range ws {
		f := make([]float32, rows*k)
		for j := range f {
			s = s*1664525 + 1013904223
			f[j] = float32(int32(s>>8)%2000-1000) / 700
		}
		m := linalg.QuantizeInt4(f, rows, k, 32)
		ws[i] = &m
	}
	return ws
}

// packStackRun, over every run length streamStack's blocks can take, rebuilds packWeightStack's words and scales exactly;
// a member of the wrong width is refused.
func TestPackStream_stackRunMatchesPackWeightStack(t *testing.T) {
	const n, rows, k = 6, 5, 64
	ws := stackMembers(n, rows, k)
	eager, err := packWeightStack(ws...)
	if err != nil {
		t.Fatal(err)
	}
	plan, err := planInk2ExpertStack(ws, true, n)
	if err != nil {
		t.Fatal(err)
	}
	if len(plan.wpk) != 0 || len(plan.ws16) != 0 || !slices.Equal(plan.srcs, ws) {
		t.Fatalf("the planned stack holds %d/%d packed words or not its members", len(plan.wpk), len(plan.ws16))
	}
	if plan.kind != eager.kind || plan.N != eager.N || plan.nWpk != len(eager.wpk) || plan.nWs16 != len(eager.ws16) {
		t.Fatalf("the plan names %s %d rows, %d/%d words; the packed stack is %s %d rows, %d/%d", plan.kind, plan.N, plan.nWpk,
			plan.nWs16, eager.kind, eager.N, len(eager.wpk), len(eager.ws16))
	}
	rowOff := make([]int, n+1)
	for i, w := range ws {
		rowOff[i+1] = rowOff[i] + w.Rows()
	}
	wpr, gpr := k/8, k/32
	for _, per := range []int{1, 2, 4, n} {
		words, halves := make([]uint32, plan.nWpk), make([]uint16, plan.nWs16)
		for m0 := 0; m0 < n; m0 += per {
			c := min(per, n-m0)
			if err := packStackRun(ws, rowOff, k, m0, c, words[rowOff[m0]*wpr:rowOff[m0+c]*wpr], halves[rowOff[m0]*gpr:rowOff[m0+c]*gpr]); err != nil {
				t.Fatalf("%d members a block: %v", per, err)
			}
		}
		if !slices.Equal(words, eager.wpk) || !slices.Equal(halves, eager.ws16) {
			t.Errorf("%d members a block: the streamed stack's bytes differ from packWeightStack's", per)
		}
	}
	narrow := append(slices.Clone(ws[:1]), stackMembers(1, rows, k/2)...)
	off := []int{0, rows, 2 * rows}
	err = packStackRun(narrow, off, k, 0, 2, make([]uint32, 2*rows*wpr), make([]uint16, 2*rows*gpr))
	if err == nil || !strings.Contains(err.Error(), "member 1") {
		t.Errorf("a member of half the width: error %v, want one naming member 1", err)
	}
}

// Through upExperts on a device: the streamed stack's device bytes are those of the packed stack uploaded whole, at one block
// and at several.
func TestPackStream_stackDeviceBytesIdenticalToPackWeightStack(t *testing.T) {
	r := streamRig(t)
	ws := stackMembers(6, 40, 512)
	eager, err := packWeightStack(ws...)
	if err != nil {
		t.Fatal(err)
	}
	plan, err := planInk2ExpertStack(ws, true, len(ws))
	if err != nil {
		t.Fatal(err)
	}
	want := devBytes(t, r.upExperts(eager), plan)
	for _, words := range []int{1 << 20, 40 * 64 * 2, 1} { // one block; two members a block; one member a block
		withStage(t, words)
		r.pk = nil
		got := devBytes(t, r.upExperts(plan), plan)
		for k, b := range want {
			if !bytes.Equal(got[k], b) {
				t.Errorf("staging %d words: device buffer %s differs from the packed stack's", words, k)
			}
		}
	}
	if r.setupErr != nil {
		t.Fatalf("upload error: %v", r.setupErr)
	}
}
