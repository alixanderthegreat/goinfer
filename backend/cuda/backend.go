//go:build cuda

package cuda

import (
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strconv"

	"github.com/townsendmerino/aikit/v2/linalg"
	gpu "github.com/townsendmerino/goinfer/backend/cuda/internal/gpudev"
	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/decoder/resident"
	"github.com/townsendmerino/goinfer/internal/runtime/hostrelease"
	"github.com/townsendmerino/goinfer/internal/runtime/logs"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
	"github.com/townsendmerino/goinfer/internal/runtime/program"
)

// freeVRAM is the CUDA memory probe: the driver's free VRAM, in bytes. A live query, unlike Metal's registered probe: CUDA
// VRAM is a separate pool from host RAM, so the driver's free figure is reliable. It creates a throwaway device with no
// kernels loaded and releases it right after the query (the bare create-query-release shape of cuda/alloc_floor_test.go),
// not the persistent executor cudaResident needs.
func freeVRAM() (int64, bool) {
	dev, err := CreateSystemDefaultDevice()
	if err != nil {
		return 0, false
	}
	defer dev.ReleaseObjects()
	free, _, err := dev.Context().MemInfo()
	if err != nil {
		return 0, false
	}
	return int64(free), true
}

// Compile-time seam checks: cudaBackend must satisfy the decoder's backend +
// residency interfaces (catches signature drift against decoder/residency.go).
var (
	_ decoder.Backend          = (*cudaBackend)(nil)
	_ decoder.ResidencyBackend = (*cudaBackend)(nil)
	_ resident.Forward         = (*cudaResident)(nil)
)

// cudaBackend implements decoder.Backend + decoder.ResidencyBackend.
type cudaBackend struct {
	resident *cudaResident // set by BuildResident; shut down in Close
	// planExpertsPad (tests only) is added to a memory plan's resident experts (memPlanRun.expertsPad), so a tiny fixture can stand
	// for a MoE whose experts outweigh the expert cache's own reserve. A build never reads it.
	planExpertsPad int64
}

func (b *cudaBackend) Name() string { return "cuda" }

// MatmulBT is the CPU fallback (the shared SIMD linalg kernels): CUDA has no partial GPU path, so a model the resident
// runner does not admit, or a box with no driver, runs entirely on the CPU, and DecodePath says so.
func (b *cudaBackend) MatmulBT(a, bmat, dst []float32, M, K, N int) {
	linalg.MatmulBT(a, bmat, dst, M, K, N)
}

// layerFusable reports whether one layer permits the fused super-kernels. fQKV always reads Q/K/V, so those must be
// int4. fGU also reads gate/up/down as int4+f16-scales but runs only on dense-FFN layers: MoE layers take moeMLP and
// leave g/u/d unpacked, so they are exempt (requiring g/u/d there would strip fQKV from every MoE model), while skipping
// the check on a dense int8 gate/up layer would pass fGU a nil ws16 and crash the executor.
func layerFusable(qkvInt4, moe, guInt4 bool) bool {
	return qkvInt4 && (moe || guInt4)
}

// kquantKeepInt8ForTest makes BuildResident upload every native Q5_K / Q6_K weight's int8 copy beside it (cudaResident.kquantAlt),
// so one resident can run both arms of KS-O1's A/B. Set only by a test, before the load.
var kquantKeepInt8ForTest bool

// hlayer is one layer's host plan in BuildResident: its packed weights and side tables, and the layer kind.
type hlayer struct {
	q, k, v, o, g, u, d       hostW
	pleGate, pleProj          hostW     // Gemma 4 E-model per-layer embedding branch; zero unless pleP > 0
	postPLENorm               []float32 // the PLE branch's post-norm weight [hidden]
	qb, kb, vb                []float32
	ob                        []float32 // attention output-projection bias (GPT-2 / gpt-oss)
	ub, db                    []float32 // non-gated MLP up/down biases (GPT-2 / StarCoder2 / GPTBigCode)
	preNorm, postNorm         []float32
	preNormBias, postNormBias []float32 // LayerNorm biases (nil when bias-free)
	qNorm, kNorm              []float32
	postAttnNorm, postMLPNorm []float32 // Gemma sandwich (nil unless the arch declares it)
	invFreq                   []float32 // per-layer RoPE table
	window                    int32
	hasBias                   bool
	hasOBias                  bool

	// MoE, per layer: GLM/DeepSeek run dense for the first FirstKDense layers and route
	// after, so this is keyed off the layer's own Experts (as decoder/mlp.go does), not
	// off the arch.
	isMoE            bool
	expGU, expDown   hostW
	router, routerBs []float32
	hasShared        bool
	shGU, shDown     hostW
	shGate           hostW // [1, hidden] sigmoid gate (Qwen-MoE); empty ⇒ ungated (GLM/DeepSeek)

	// Gemma-4 enable_moe_block (parallel dense‖MoE). g4moe routes the upload to gemma4MoeMLP's
	// fields: the dense branch reuses g/u/d (packed from mlpGate/up/down), the router reuses
	// router (RouterProjScaled, f32) + routerBs (zeros), the experts reuse expGU/expDown.
	g4moe                                               bool
	g4preFFN, g4postFFN1, g4preFFN2, g4postFFN2, g4post []float32
	perExpertScale                                      []float32
	layerScalar                                         float32

	// mixer and ffn are this layer's operations from the program (cudaMixerOf): its sequence mixer, then a feed-forward block when ffn.
	// Nothing else decides which kind of layer this is.
	mixer decoder.ResidentMixer
	ffn   bool
	// steps is the layer's fusion-table steps (cudaStepsOf); its sublayers are checked against the loaded blocks at build.
	steps []cudaStep

	// Gated-DeltaNet (qwen3_5_moe / qwen3_next / qwen3_5). MixerDeltaNet layers carry NO
	// q/k/v/o and no KV cache — the recurrence's fixed-size state is the whole history.
	// qGate marks the family's SOFTMAX layers, whose q_proj is double width.
	qGate                                 bool
	attnGate                              hostW // separate attention output gate projection (OpOutGate: Olmicro)
	dnQKV, dnZ, dnOut, dnB, dnA           hostW
	dnConvW, dnDtBias, dnNegExpA, dnNormW []float32
	dnBetaScale, dnONormEps               float32 // deltaNetGateSettings

	// MLA (DeepSeek / Kimi, FeatMLA)
	mlaQA, mlaQB, mlaQ, mlaKVA hostW
	mlaQANorm, mlaKVANorm      []float32
	mlaWUK, mlaWUV             []float32

	// Mamba-2 (Nemotron-H): the packed projections and small tables of a MixerMamba layer.
	mamba hostMamba
	// LFM2/LFM3 gated short-convolution layer (shortconv.go).
	sconv hostShortConv

	// Inkling 2: non-nil only on the first visit of each physical layer.
	ink *hostInkling2Phys
	// Qwen4-MoE: the layer's hyper-connection, indexer and n-gram weights (qwen4.go); nil on every other model.
	q4 *hostQwen4Layer
}

// BuildResident builds a resident CUDA decoder from a loaded Model: host-packs the int4/int8/f32 projections, spawns a
// LockOSThread-pinned CUDA executor, and uploads weights and KV scratch once, returning a *cudaResident. It declines
// (ok=false, no crash) when the driver is absent or a projection shape is not residency-compatible; the decoder then
// uses the staged/CPU path. A MoE is built as residentModelFor chooses: with the expert cache on when every expert resident does
// not fit and nothing asked against the cache, and declined before any upload when its routed experts do not fit resident.
//
// With GOINFER_RESIDENT_RELEASE_HOST set, a build that succeeds then drops the host copy of the layer matrices it uploaded
// (hostrelease.Release; decoder's load returns the freed heap to the OS right after), and the CPU forward refuses from then on.
func (b *cudaBackend) BuildResident(m *decoder.Model) (rf resident.Forward, ok bool, err error) {
	rm, line, err := b.residentModelFor(m)
	if err != nil {
		return nil, false, err
	}
	if line != "" {
		logs.InfoText(line)
	}
	rf, ok, err = b.buildResident(rm, false)
	if v, _ := m.Knob(hostReleaseKnob); ok && err == nil && v != "" {
		logs.Infof("[cuda] %s", hostrelease.Line(hostrelease.Release(m.Weights(), hostReleaseKnob+" is set")))
	}
	return rf, ok, err
}

// hostReleaseKnob opts a model into dropping its host layer matrices once resident.
const hostReleaseKnob = "GOINFER_RESIDENT_RELEASE_HOST"

// moeActG32DeclineOffForTest lets a MoE model with per-32 activations past its decline (the planted defect of
// TestBackendAdmissionCensus_cuda_plant).
var moeActG32DeclineOffForTest bool

// planOnlySlack is buildResident's answer in plan-only mode: the allocation rounding over the buffers the build would hold for
// its weights, computed by the build's own planning before any allocation.
type planOnlySlack int64

func (planOnlySlack) Error() string { return "cuda: plan only" }

// buildResident is BuildResident; with planOnly it plans the weights, validating every expert instead of packing it, and returns
// planOnlySlack before it allocates anything.
func (b *cudaBackend) buildResident(m residentModel, planOnly bool) (rf resident.Forward, ok bool, err error) {
	return b.buildResidentMode(m, planOnly, nil)
}

// buildResidentMode is buildResident, or with mp non-nil the memory plan (cudaBackend.planMemory): the build's planning past
// plan-only's stop, its memory decisions taken over mp's readings and written to mp, and a return before any device is opened.
func (b *cudaBackend) buildResidentMode(m residentModel, planOnly bool, mp *memPlanRun) (rf resident.Forward, ok bool, err error) {
	plans := planOnly || mp != nil
	// Never crash the process on a missing/broken driver: recover → decline → fallback.
	defer func() {
		if p := recover(); p != nil {
			mem.RepanicBug(p)
			rf, ok, err = nil, false, fmt.Errorf("cuda: BuildResident recovered from panic: %v", p)
		}
	}()

	// The decline reason is printed unconditionally, not behind a debug flag: declining moves the whole forward to CPU, and
	// the runtime must name why it is off the fast path. It travels as a typed decline (decoder.DeclineResident): decoder's
	// load path prints it once and records it as the model's ResidentDecline, which DecodePath and `serve check` report.
	declined := func(e error) (resident.Forward, bool, error) {
		// The reason names the cause and what to try; a recovered panic's stack goes to stderr beside it.
		reason, detail := declineAdvice(e.Error(), m.MoECacheExperts())
		if detail != "" {
			logs.Infof("[cuda] resident build failure, detail:\n%s", detail)
		}
		return nil, false, decoder.DeclineResident("cuda: %s", reason)
	}

	// stopped turns a build phase's error into the build's return: a decline goes through declined, anything else is returned as it is.
	stopped := func(err error) (resident.Forward, bool, error) {
		if d, ok := errors.AsType[buildDecline](err); ok {
			return declined(d.error)
		}
		return nil, false, err
	}

	// finish maps a build's error to the build's return.
	finish := func(err error) (decoder.ResidentForward, bool, error) {
		if setupErr, ok := errors.AsType[setupFailure](err); ok {
			// A silent decline suits a shape this backend does not implement (the staged path serves it, slower). It is wrong when
			// the operator explicitly asked for a resident context that does not fit: degrading quietly turns that into a latency
			// mystery under load, so errKVWontFit is a hard startup error naming the GB. Everything else keeps the decline.
			if errors.Is(setupErr.error, errKVWontFit) {
				return nil, false, decoder.PinnedContextRefusal(setupErr.error) // decoder.Load stops the load on it
			}
			if errors.Is(setupErr.error, decoder.ErrLoadAborted) {
				return nil, false, setupErr.error // the tripwire stopping the load is the load's error, not a decline that carries on on the CPU
			}
			return declined(setupErr.error)
		}
		return stopped(err)
	}

	// A layer split (GOINFER_CUDA_SPLIT, split.go) builds one runner per range. Planning a split's memory is not implemented, so
	// the plan-only and memory-plan modes price the whole model as before.
	if !plans {
		spec, _ := m.Knob("GOINFER_CUDA_SPLIT")
		parts, err := splitPlan(spec, m.BackendView().Dims().Layers)
		if err != nil {
			return declined(err)
		}
		if parts != nil {
			sr := &splitResident{}
			for _, p := range parts {
				s := &buildState{m: m, part: p}
				r, err := s.build(false, nil)
				_ = s.kq.Close()
				if err != nil {
					_ = sr.Close()
					return finish(fmt.Errorf("layer split: layers %d-%d on device %d: %w", p.lo, p.hi-1, p.dev, err))
				}
				sr.parts = append(sr.parts, r)
				logs.Infof("[cuda] layer split: layers %d-%d resident on device %d (%s), weights priced %.2f GiB", p.lo, p.hi-1, p.dev,
					r.dev.Name(), float64(r.part.priced)/(1<<30))
			}
			return sr, true, nil
		}
	}

	s := &buildState{m: m, plans: plans}
	defer func() { _ = s.kq.Close() }()
	r, err := s.build(planOnly, mp)
	if err != nil {
		return finish(err)
	}
	b.resident = r
	return r, true, nil
}

// setupFailure marks an error from the build's setup job, which buildResidentMode maps differently from a phase's decline.
type setupFailure struct{ error }

func (e setupFailure) Unwrap() error { return e.error }

// build runs the resident build's phases: admit, plan, the resident and its executor, the setup job on the device, and the fusion
// choice. A phase's decline comes back as buildDecline, a setup job's error as setupFailure.
func (s *buildState) build(planOnly bool, mp *memPlanRun) (*cudaResident, error) {
	if err := s.admit(); err != nil {
		return nil, err
	}
	if err := s.planLayers(); err != nil {
		return nil, err
	}
	// ---- resident + pinned executor ----
	r, err := s.newResident(planOnly, mp)
	if err != nil {
		return nil, err
	}
	if !s.plans {
		defer r.openGIWReads(s.m)()
	}

	// setup job: create the context on the pinned thread, JIT kernels, upload everything.
	setupErr := r.do(func() error {
		defer r.onLine(mem.LineScratch)()
		var e error
		if e = s.bindKernels(r); e != nil {
			return e
		}
		r.bindPrefillG32()
		if !r.openedForPlan {
			r.stream = r.dev.NewCommandQueue()
		}

		if e = s.bindFamilyState(r); e != nil {
			return e
		}
		if e = s.uploadLayers(r); e != nil {
			return e
		}
		if e = s.checkSublayers(r); e != nil {
			return e
		}
		if e = s.sizeAttnScratch(r); e != nil {
			return e
		}
		if e = s.allocKV(r); e != nil {
			return e
		}
		if e = s.allocDecodeScratch(r); e != nil {
			return e
		}
		if e = r.allocQwen4Scratch(); e != nil {
			return e
		}
		if e = s.grantSlots(r); e != nil {
			return e
		}
		r.pk = nil // the packing staging blocks: the garbage the build leaves behind is a few blocks, not a packed copy
		return r.setupErr
	})
	if setupErr != nil {
		r.Close()
		return nil, setupFailure{setupErr}
	}
	if err := s.selectFusion(r); err != nil {
		r.Close()
		return nil, err
	}
	return r, nil
}

// kvPoolsDoneForTest and postPoolDoneForTest, when set (tests only), are called after the KV pools are allocated and before the
// self-sizing grants (the recurrent checkpoint, the expert slots, the windowed grant), so a test can hold postPoolBytes to what the
// build allocates between them (TestKSH6C_marginPriced).
var kvPoolsDoneForTest, postPoolDoneForTest func()

// payRoutePool pays the router's deferred first-launch local-memory reservation before checkKVFits and allocSlots read free VRAM,
// so the context and the expert cache are sized net of it by construction rather than covered by a margin. Of the routers only
// route_gptoss declares per-thread local scratch, which the driver backs for the device's occupancy the first time the kernel
// runs, not at module load; moe_route keeps its scratch in shared memory and reserves nothing, so a build without route_gptoss
// pays nothing here. A gpt-oss build whose context is planned pays it before the plan (openForPlan); every gpt-oss build pays it
// here before the fit check, where, once the pool exists, it costs one launch and no memory. The startup self-test's own pool
// goes with its context, so it does not count.
//
// Forcing route_gptoss covers every other kernel because the backing store is shared and sized by the largest kernel launched,
// and TestKernelLocalMemoryCensus fails, naming this site, if another kernel declares more. The kernels left declare at most a few
// dozen bytes a thread and reserve their pool on their first launch, as they do on a dense build. This holds for sequential
// single-stream launches, which is what goinfer does; concurrent streams would reopen whether the bound is the max or a sum.
func (r *cudaResident) payRoutePool() error {
	defer r.onLine(mem.LineScratch)()
	if r.gptOssRoute == (Pipeline{}) {
		return nil
	}
	// nE=1, k=1 does the least work the kernel can do, on scratch released below: only the allocation side effect is wanted
	// (the logits, also passed as the bias, are read uninitialised; the index and weight outputs are discarded).
	lg, idx, wgt := gpu.NewBufferLenOfOn[float32](r.dev, r.line, 1), gpu.NewBufferLenOfOn[uint32](r.dev, r.line, 1), gpu.NewBufferLenOfOn[float32](r.dev, r.line, 1)
	defer func() { r.dev.ReleaseBuf(lg); r.dev.ReleaseBuf(idx); r.dev.ReleaseBuf(wgt) }()
	if e := r.stream.Launch(r.gptOssRoute, onecfg(1, 0),
		Arg(lg), Arg(lg), Arg(idx), Arg(wgt),
		gpu.ArgValue(int32(1)), gpu.ArgValue(int32(1))); e != nil {
		return fmt.Errorf("pre-sizing warm-up of route_gptoss failed: %w", e)
	}
	// Synchronise: the reservation must be a fact before free VRAM is read, and an async launch would let the fit check read the
	// pre-launch figure.
	if e := r.stream.Sync(); e != nil {
		return fmt.Errorf("pre-sizing warm-up of route_gptoss failed to complete: %w", e)
	}
	return nil
}

// paysRouterPool reports whether m's build pays a router's local-memory pool (payRoutePool): gpt-oss, whose route_gptoss declares
// per-thread scratch. moe_route declares none.
func paysRouterPool(m residentModel) bool {
	_, _, gptOss := m.BackendView().GptOssAct()
	return gptOss
}

// openForPlan is a MoE build's step before its plan, on the executor thread: it creates the build's device and stream and checks
// the weights fit (checkWeightsFit, against the margin set before it). On gpt-oss it also binds route_gptoss from its own module
// and pays its local-memory pool (payRoutePool), so the plan's free reading is net of it; the setup job compiles that module
// again with the rest of its kernels.
func (r *cudaResident) openForPlan(m residentModel) error {
	var e error
	if r.dev, e = r.createDevice(); e != nil {
		return e
	}
	if e := r.dev.BindCurrentThread(); e != nil {
		return e
	}
	r.stream, r.openedForPlan = r.dev.NewCommandQueue(), true
	if e := r.checkWeightsFit(m); e != nil {
		return e
	}
	if !paysRouterPool(m) {
		return nil
	}
	gmod, e := r.dev.CompileLibrary(gptOssActPTX)
	if e != nil {
		return e
	}
	if r.gptOssRoute, e = r.dev.NewComputePipeline(gmod, "route_gptoss"); e != nil {
		return e
	}
	return r.payRoutePool()
}

// cudaKVSlotsRequest is how many resident KV slots a build asks checkKVFits for: the model's request on this backend
// (decoder.Model.ResidentKVSlotsRequestFor), forced to 1 on expert streaming (MoECacheExperts) but for Qwen4-MoE: the cache takes
// whatever VRAM is left, so every extra KV slot is an expert-cache slot lost.
func cudaKVSlotsRequest(m residentModel) int {
	// Under the expert cache only Qwen4-MoE keeps the slots asked for: its cache reads nothing per sequence, and each slot binds its own
	// state (qwen4_slots.go). A split's ranges each keep their layers' half of every slot, bound together (splitKVSub).
	if m.MoECacheExperts() && m.BackendView().Weights().Arch.Qwen4 == nil {
		return 1
	}
	return m.ResidentKVSlotsRequestFor("cuda")
}

// cudaBackend and cudaResident implement Close() error and io.Closer, the same spelling of "free this GPU resource" as
// gpu and metal, so callers can write generic cleanup; a signature drift back to a no-error Close breaks the build here.
var (
	_ io.Closer = (*cudaBackend)(nil)
	_ io.Closer = (*cudaResident)(nil)
)

// Close releases the resident backend's GPU resources. Propagates the resident's Close error (best-
// effort teardown returns nil today, but the contract is honored so a future failing release surfaces).
func (b *cudaBackend) Close() error {
	if r := b.resident; r != nil {
		b.resident = nil
		return r.Close()
	}
	return nil
}

// cudaMixerOf is a layer's mixer and whether an FFN follows, from its operations (program.MixerOf), as the decoder's
// ResidentMixer the build and the layer walk switch on. ok is false for a mixer no resident runs, which the build declines,
// naming it.
func cudaMixerOf(ops []program.Op) (mixer decoder.ResidentMixer, ffn, ok bool) {
	x, ffn := program.MixerOf(ops)
	switch x {
	case program.MixerAttention:
		return decoder.MixerAttention, ffn, true
	case program.MixerDeltaNet:
		return decoder.MixerDeltaNet, ffn, true
	case program.MixerShortConv:
		return decoder.MixerShortConv, ffn, true
	case program.MixerMamba:
		return decoder.MixerMamba, ffn, true
	case program.MixerNone:
		return decoder.MixerNone, ffn, true
	case program.MixerMLA:
		return decoder.MixerMLA, ffn, true
	case program.MixerInkling2:
		return decoder.MixerInkling2, false, true
	case program.MixerQwen4:
		// A Qwen4-MoE layer runs as one step (qwen4.go); its kind is the state it keeps, a linear layer DeltaNet's and a QSA
		// layer attention's, so the recurrent state, the KV pools and the geometry follow those kinds.
		if ops[0].Attn.Window < 0 {
			return decoder.MixerDeltaNet, true, true
		}
		return decoder.MixerAttention, true, true
	}
	return 0, ffn, false
}

// modelDir is where the packed-experts file goes for a model loaded from path: a checkpoint directory itself, a file's directory, or "" when
// the model has no path, so the file is never written to the working directory by default.
func modelDir(path string) string {
	if path == "" {
		return ""
	}
	if fi, err := os.Stat(path); err == nil && fi.IsDir() {
		return path
	}
	return filepath.Dir(path)
}

// ctxExplicitFor reports whether m's resident context is the caller's own -ctx, which the build never trims and whose VRAM miss
// is errKVWontFit. A context the load-time fit guard pinned for an unrequested load is a ceiling (decoder.Model's
// ResidentContextPinned), so the build trims it to what is free, never below cudaCtxCapDefault, as it trims an unpinned one.
func ctxExplicitFor(m residentModel) bool {
	return m.ResidentContextRequest() > 0 && m.ResidentContextPinned()
}

// kvShareKnob=1 reads an explicit context (-ctx) as the most one conversation may use rather than what each KV slot holds: when the
// requested slots (--kv-sessions) do not all fit at it, each slot's guaranteed share is trimmed until they do (fitdecide.KVFitIn.Share),
// and one conversation may borrow free blocks of the shared pool back up to the context (kvRaise). A borrower past its share stops,
// as at the context cap, when another conversation needs a block within its own share (kvReclaim). A value above 1 is the pool's
// positions instead of as many as fit, each slot guaranteed its part (kvShareSlotRequest): a layer split plans no prefill scratch
// beside its KV, so a pool that fills the devices leaves a long prompt's passes no room.
const kvShareKnob = "GOINFER_CUDA_KV_SHARE"

// kvShareOn reports whether m's build shares its KV pool up to an explicit context (kvShareKnob).
func kvShareOn(m residentModel) bool {
	v, _ := m.Knob(kvShareKnob)
	n, err := strconv.Atoi(v)
	return err == nil && n >= 1 && ctxExplicitFor(m)
}

// kvShareSlotRequest is the context each KV slot is planned at: the explicit context, or under kvShareKnob with a pool size (a value
// above 1) that pool's part for each of slots slots, on the 64-row block grid, when it is smaller.
func kvShareSlotRequest(m residentModel, slots int) int {
	r := m.ResidentContextRequest()
	if !kvShareOn(m) || slots < 2 {
		return r
	}
	v, _ := m.Knob(kvShareKnob)
	if pool, err := strconv.Atoi(v); err == nil && pool > 1 {
		if per := pool / slots / kvBlock * kvBlock; per > 0 && per < r {
			return per
		}
	}
	return r
}

// kvRaiseCeiling is the most one conversation's cap may grow to under kvRaise: the model's window, or the explicit context under
// kvShareKnob.
func kvRaiseCeiling(m residentModel) int {
	c := m.Config().MaxPositions
	if kvShareOn(m) {
		if r := m.ResidentContextRequest(); c <= 0 || r < c {
			c = r
		}
	}
	return c
}
