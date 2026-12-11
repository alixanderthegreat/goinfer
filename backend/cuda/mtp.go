//go:build cuda

package cuda

import (
	"context"
	"errors"
	"fmt"
	"math"
	"slices"

	gpu "github.com/townsendmerino/goinfer/backend/cuda/internal/gpudev"
	"github.com/townsendmerino/goinfer/decoder"
	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/decoder/mtp"
	dresident "github.com/townsendmerino/goinfer/decoder/resident"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
)

// cudaMTP is a checkpoint's NextN/MTP draft head (darch.MTPWeights) on a CUDA device. Its block runs as a one-layer resident built
// from darch.Weights.MTPModel, on the device that holds the target's LM head, with its own K/V; eh_proj, the projection into the
// block, runs there too and writes the block's input row straight into that resident's residual stream. The work of hidden width
// (the three RMS norms of a step) stays on the host, where it costs microseconds: only the matrices run on the device. Beside a
// W16A32 target the block runs W16A32 as well (buildState.admit), and eh_proj stays bf16 and reads the step's f32 row.
//
// A step pairs the hidden state at position p with the embedding of the token at p+1 and drafts the token at p+2 (darch.MTPWeights);
// it runs at the head's position p+1, so the head's K/V lines up with the target's.
type cudaMTP struct {
	r   *cudaResident
	mtp *darch.MTPWeights

	eps float64

	proj      cudaWQ // eh_proj: [hidden, 2*hidden]
	in, q, sc Buffer // the step's normed concat, and its int8 rows for the projection (q and sc unused under W16A32)
	x         []float32

	// extendRows' scratch for its batched projection, grown to the most rows seen.
	bIn, bQ, bSc, bOut Buffer
	bCap               int
}

// newCUDAMTP builds w's MTP head beside target, the resident holding the target's LM head: the head's block as a one-layer resident
// on target's device that shares target's LM head, and eh_proj beside it. The head must close before target.
func newCUDAMTP(w *darch.Weights, target *cudaResident) (*cudaMTP, error) {
	dev := target.part.dev
	one := w.MTPModel()
	if one == nil {
		return nil, errors.New("cuda mtp: the model was loaded without an MTP head (GOINFER_MTP)")
	}
	// The head's K/V runs alongside the target's, position for position, so it takes the target's context. It takes the target's
	// activation group too: a per-32 target's head holds the same kinds of weight (a q4k load's Q4_K blocks plan only under
	// per-32), and run and extendRows already serve a per-32 block.
	opts := decoder.Options{Backend: "cpu", ResidentContext: target.ctxCap}
	if target.actG32 {
		opts.ActQuantGroup = 32
	}
	om, err := decoder.NewModelWithOptions(one, opts)
	if err != nil {
		return nil, fmt.Errorf("cuda mtp: %w", err)
	}
	// The one-layer model is built as a split range so it lands on dev: a range opens its own device and takes the requested context.
	s := &buildState{m: om, part: layerPart{lo: 0, hi: 1, dev: dev, head: true}, headOf: target}
	r, err := s.build(false, nil)
	_ = s.kq.Close()
	if err != nil {
		return nil, fmt.Errorf("cuda mtp: the head's block on device %d: %w", dev, err)
	}
	h := &cudaMTP{r: r, mtp: w.MTP, eps: w.Arch.NormEps, x: make([]float32, r.hidden)}

	setupBefore := r.setupErr // r.upW records into r.setupErr rather than returning (AttachDrafter)
	err = r.doOn(mem.LineCompanion, func() error {
		plan := planWeight
		if r.w16 {
			plan = planW16
		}
		pw, e := plan(&w.MTP.EHProj)
		if e != nil {
			return fmt.Errorf("cuda mtp: eh_proj: %w", e)
		}
		if pw.N != r.hidden || pw.K != 2*r.hidden {
			return fmt.Errorf("cuda mtp: eh_proj is [%d, %d], want [%d, %d]", pw.N, pw.K, r.hidden, 2*r.hidden)
		}
		h.proj = r.upW(pw)
		k := 2 * r.hidden
		h.in = r.af(k)
		if !r.w16 {
			h.q, h.sc = r.ai(k/4), r.af(r.actScaleLen(k))
		}
		r.pk = nil
		return r.stream.Sync()
	})
	if err == nil && r.setupErr != nil && r.setupErr != setupBefore {
		err = fmt.Errorf("cuda mtp: eh_proj upload: %w", r.setupErr)
	}
	if err != nil {
		_ = r.Close()
		return nil, err
	}
	h.logDraftHead(w, target)
	return h, nil
}

// Close releases the head's device memory.
func (h *cudaMTP) Close() error { return h.r.Close() }

// step runs one draft step at position pos of the head's K/V. emb is the embedding row of the token at pos, and hid the hidden
// state at pos-1 paired with it: the target's final-normed hidden, or the previous chained step's output. It returns the drafted
// token (the target's token at pos+1, when the draft is right) and, when next is non-nil, writes the step's normed output there:
// the hid of the next chained step.
func (h *cudaMTP) step(emb, hid []float32, pos int, next []float32) (int, error) {
	return h.run(emb, hid, pos, true, next)
}

// stepKV is step for a position whose draft nobody reads: it writes the head's K/V at pos and skips the LM head.
func (h *cudaMTP) stepKV(emb, hid []float32, pos int) error {
	_, err := h.run(emb, hid, pos, false, nil)
	return err
}

func (h *cudaMTP) run(emb, hid []float32, pos int, head bool, next []float32) (int, error) {
	r := h.r
	n := r.hidden
	if len(emb) != n || len(hid) != n {
		return 0, fmt.Errorf("cuda mtp: a step's rows are %d and %d floats, want %d", len(emb), len(hid), n)
	}
	if e := r.checkCap(pos, 1); e != nil {
		return 0, e
	}
	in := make([]float32, 2*n)
	rmsScaledOff(in[:n], emb, h.mtp.ENorm, 0, h.eps)
	rmsScaledOff(in[n:], hid, h.mtp.HNorm, 0, h.eps)

	id := -1
	err := r.do(func() error {
		project := func() error {
			if e := gpu.UploadPageableAsync(r.stream, h.in, in); e != nil {
				return e
			}
			if r.w16 {
				return r.gemvF(h.proj, h.in, ArgNull(), r.x, 0)
			}
			if e := r.launch(r.fQ, r.actCfg(256, 256*4, 2*n), Arg(h.in), gpu.ArgValue(int32(2*n)), Arg(h.q), Arg(h.sc)); e != nil {
				return e
			}
			return r.doG(h.proj, h.q, h.sc, ArgNull(), r.x, 0)
		}
		if e := r.launchRow(project, pos, pos, head); e != nil {
			return e
		}
		if head {
			var e error
			if id, e = r.argmaxPick(r.vocab); e != nil {
				return e
			}
		}
		if e := r.stream.Sync(); e != nil || next == nil {
			return e
		}
		return gpu.Download(r.x, h.x)
	})
	if err != nil {
		return 0, err
	}
	if next != nil {
		rmsScaledOff(next, h.x, h.mtp.HeadNorm, 0, h.eps) // HeadNorm is stored as the factor itself (darch.MTPWeights)
	}
	return id, nil
}

// extendRows writes the head's K/V at positions [pos, pos+len(embs)) in batched passes, as len(embs) KV-only steps would: row i
// pairs embs[i] with hids[i], the hidden state at pos+i-1. The projection runs once over every row, and the block takes the rows as
// a prefill (ResidualAll), so a prompt costs a few passes rather than a step per token. Under per-32 activations the batched
// quantizer and the rows GEMV are prefill_g32.cu's, each bit-identical to the step's per row; a build without them, or a
// projection kind they do not take, declines (errMTPRowsUnbatched) and the caller steps instead. Under W16A32 the projection is
// bGemmF's exact rows kernel over the f32 rows, each row the step's gemvF.
func (h *cudaMTP) extendRows(embs, hids [][]float32, pos int) error {
	r := h.r
	n, m := r.hidden, len(embs)
	if r.actG32 && (!r.prefillG32Ready || !batchableKind(h.proj.kind, true, false)) || r.w16 && !batchableKind(h.proj.kind, false, true) {
		return errMTPRowsUnbatched
	}
	in := make([]float32, m*2*n)
	for i := range m {
		row := in[i*2*n : (i+1)*2*n]
		rmsScaledOff(row[:n], embs[i], h.mtp.ENorm, 0, h.eps)
		rmsScaledOff(row[n:], hids[i], h.mtp.HNorm, 0, h.eps)
	}
	host := make([]float32, m*n)
	err := r.doOn(mem.LineCompanion, func() error {
		if m > h.bCap {
			if h.bCap > 0 { // release before growing, as the block drafter's FuseContext does
				for _, b := range []Buffer{h.bIn, h.bQ, h.bSc, h.bOut} {
					if b != (Buffer{}) {
						r.dev.ReleaseBuf(b)
					}
				}
			}
			h.bIn, h.bOut = r.af(m*2*n), r.af(m*n)
			if !r.w16 {
				h.bQ, h.bSc = r.ai(m*(2*n/4)), r.af(m*r.actScaleLen(2*n))
			}
			h.bCap = m
		}
		if e := gpu.Upload(h.bIn, in); e != nil {
			return e
		}
		if e := h.projectRows(m); e != nil {
			return e
		}
		if e := r.stream.Sync(); e != nil {
			return e
		}
		if e := gpu.Download(h.bOut, host); e != nil {
			return e
		}
		return r.launchErr
	})
	if err != nil {
		return err
	}
	rows := make([][]float32, m)
	for i := range rows {
		rows[i] = host[i*n : (i+1)*n]
	}
	// A prompt's fill (fuseCaptures hands it mtpFastFillRows rows or more) is the head's share of an ordinary prompt prefill: its
	// passes take the class the target's prompt took (splitOrdinary), so the fast levers, when on, serve its attention over the
	// whole prompt instead of the exact row-batched kernels. The head only drafts and the target's verify decides every token, so
	// this moves acceptance at most, never the output. A round's few verified rows stay on the exact class, bit for bit the steps.
	if m >= mtpFastFillRows {
		r.splitOrdinary, r.splitPromptLen = true, pos+m
		defer func() { r.splitOrdinary, r.splitPromptLen = false, 0 }()
	}
	_, err = r.ResidualAll(context.Background(), rows, pos)
	return err
}

// projectRows is extendRows' eh_proj over the m rows in bIn, into bOut: bGemmF's exact rows kernel under W16A32 (outside a pass,
// so the tensor-core GEMM's class is never taken), else the batched quantizer and bGemvB.
func (h *cudaMTP) projectRows(m int) error {
	r, k := h.r, 2*h.r.hidden
	if r.w16 {
		exact := r.forceExactKernels
		r.forceExactKernels = true
		defer func() { r.forceExactKernels = exact }()
		return r.bGemmF(h.proj, h.bIn, ArgNull(), h.bOut, m, 0)
	}
	if e := r.launch(r.bQuant, LaunchConfig{GridX: uint32(m), GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1, SharedMemBytes: 256 * 4},
		Arg(h.bIn), gpu.ArgValue(int32(k)), Arg(h.bQ), Arg(h.bSc), gpu.ArgValue(int32(m))); e != nil {
		return e
	}
	return r.bGemvB(h.proj, h.bQ, h.bSc, ArgNull(), h.bOut, m, 0)
}

// mtpFastFillRows is the fewest rows a head fill takes the ordinary prompt class at: a prompt's, never a round's verified few.
const mtpFastFillRows = 64

// errMTPRowsUnbatched is extendRows declining a build its batched kernels do not serve.
var errMTPRowsUnbatched = errors.New("cuda mtp: the batched kernels do not serve this head's projection: the rows step one at a time")

// =============================================================================
// The MTP head as the block-drafting loop's drafter (decoder/mtp.Drafter).

// mtpHist is how many of the latest positions' hidden states the drafter keeps: how far back a TruncateContext can roll and still
// pair the next row with its predecessor.
const mtpHist = 64

// mtpHead is a checkpoint's MTP head on the device, as mtpDrafter drives it: cudaMTP, or cudaQwen4MTP for a Qwen4-MoE checkpoint. A
// step at pos pairs the embedding of the token there with the hidden state at pos-1, and writes its own, the next chained step's, to
// next when that is not nil. hold and rewind bracket a chain of n steps from pos whose positions the next rows write again.
type mtpHead interface {
	step(emb, hid []float32, pos int, next []float32) (int, error)
	stepKV(emb, hid []float32, pos int) error
	extendRows(embs, hids [][]float32, pos int) error
	hold(pos, n int) error
	rewind() error
	Close() error
}

var _ mtpHead = (*cudaMTP)(nil)

// hold and rewind keep nothing: the head's only state is K/V by position, which the next rows overwrite.
func (h *cudaMTP) hold(int, int) error { return nil }
func (h *cudaMTP) rewind() error       { return nil }

// mtpDrafter drives an mtpHead from the block-drafting loop (specdecode.RunBlockSpec). The loop's capture (mtp.Drafter.Taps)
// hands it every row the target commits as [input embedding ‖ residual after the last layer]: FuseContext applies the target's
// final norm to the residual (a Qwen4-MoE head takes the hc-wide residual as it is), and ExtendContext pairs each row's embedding
// with the previous row's hidden state and runs one step at the row's position, filling the head's K/V as the target's grows. A
// round chains its drafts from the last row's hidden state and the round's first token (DraftBlock); DraftTokens hands them back. A
// chain writes the head's K/V past the committed rows, and the rows the target then commits overwrite those positions.
type mtpDrafter struct {
	h   mtpHead
	r   *cudaResident // the head's block
	src *mtp.Drafter

	hidW       int       // a hidden state's floats: the hidden width, or a Qwen4-MoE head's hc streams of it
	targetNorm []float32 // the target's final norm, as the architecture stores it; nil when the head takes the residual as it is
	addOne     bool
	eps        float64
	// first is the hidden state paired with a row that has no predecessor: a Qwen4-MoE head's zeros. nil: such a row writes nothing.
	first []float32

	ctxLen  int
	hist    [mtpHist][]float32 // the target's hidden state (FuseContext's) at position histPos[i], i = position % mtpHist
	histPos [mtpHist]int
	drafted []int
	// ctxSnaps are the head's kept contexts, newest first (mtp_ctxsnap.go).
	ctxSnaps []mtpCtxSnap
}

var _ decoder.ResidentBlockDrafter = (*mtpDrafter)(nil)

// attachMTP builds src's head beside target, the resident holding the target's LM head.
func attachMTP(src *mtp.Drafter, target *cudaResident) (*mtpDrafter, error) {
	w := src.W
	d := &mtpDrafter{src: src, hidW: w.Arch.HiddenDim, targetNorm: w.FinalNorm, addOne: w.Arch.RMSAddOne, eps: w.Arch.NormEps}
	if w.Arch.Qwen4MTP != nil {
		h, err := newCUDAQwen4MTP(w, target)
		if err != nil {
			return nil, err
		}
		d.h, d.r, d.hidW, d.targetNorm = h, h.r, h.hc*w.Arch.HiddenDim, nil
		d.first = make([]float32, d.hidW)
	} else {
		h, err := newCUDAMTP(w, target)
		if err != nil {
			return nil, err
		}
		d.h, d.r = h, h.r
	}
	for i := range d.histPos {
		d.histPos[i] = -1
	}
	return d, nil
}

// FuseContext turns captured rows, [input embedding ‖ residual], into [input embedding ‖ hidden state].
func (d *mtpDrafter) FuseContext(rows [][]float32) ([][]float32, error) {
	n := d.r.hidden
	off := float32(0)
	if d.addOne {
		off = 1
	}
	out := make([][]float32, len(rows))
	for i, row := range rows {
		if len(row) != n+d.hidW {
			return nil, fmt.Errorf("cuda mtp: a captured row of %d floats, want %d (the input and last-layer taps, mtp.Drafter.Taps)", len(row), n+d.hidW)
		}
		if d.targetNorm == nil {
			out[i] = row
			continue
		}
		f := make([]float32, n+d.hidW)
		copy(f[:n], row[:n])
		rmsScaledOff(f[n:], row[n:], d.targetNorm, off, d.eps)
		out[i] = f
	}
	return out, nil
}

// mtpBatchRows is the fewest rows ExtendContext writes in a batched pass (extendRows): a prompt. A round's few verified rows step.
const mtpBatchRows = 4

// ExtendContext appends fused rows at the context's end: each writes the head's K/V at its position, from its embedding and the
// previous position's hidden state, and keeps its own hidden state for the next. A row whose predecessor the drafter no longer
// holds (the very first) pairs with d.first, or writes nothing when the head has none.
func (d *mtpDrafter) ExtendContext(fused [][]float32) error {
	n := d.r.hidden
	p0 := d.ctxLen
	prev := d.hiddenAt(p0 - 1)
	if prev == nil {
		prev = d.first
	}
	var embs, hids [][]float32
	from := p0 // the first position the rows write
	for i, f := range fused {
		if prev == nil {
			from = p0 + i + 1
		} else {
			embs, hids = append(embs, f[:n]), append(hids, prev)
		}
		prev = f[n:]
	}
	err := errMTPRowsUnbatched
	if len(embs) >= mtpBatchRows {
		err = d.h.extendRows(embs, hids, from)
	}
	if errors.Is(err, errMTPRowsUnbatched) {
		err = nil
		for i := range embs {
			if err = d.h.stepKV(embs[i], hids[i], from+i); err != nil {
				break
			}
		}
	}
	if err != nil {
		return err
	}
	for i, f := range fused {
		p := p0 + i
		d.hist[p%mtpHist], d.histPos[p%mtpHist] = f[n:], p
	}
	d.ctxLen += len(fused)
	return nil
}

// hiddenAt is the target's hidden state at position p, or nil when the drafter no longer holds it.
func (d *mtpDrafter) hiddenAt(p int) []float32 {
	if p < 0 || p >= d.ctxLen || d.histPos[p%mtpHist] != p {
		return nil
	}
	return d.hist[p%mtpHist]
}

func (d *mtpDrafter) ContextLen() int { return d.ctxLen }

func (d *mtpDrafter) TruncateContext(n int) { d.ctxLen = min(d.ctxLen, max(n, 0)) }

// DraftBlock chains len(blockIn)-1 drafts from the round's first token (blockIn[0], at the context's end) and the hidden state
// before it; the block's other rows are the loop's mask rows, which the head does not read. It drafts nothing when it no longer
// holds that hidden state (a rollback past mtpHist), and the round verifies its first token alone.
func (d *mtpDrafter) DraftBlock(blockIn [][]float32) (_ [][]float32, err error) {
	d.drafted = d.drafted[:0]
	n := d.r.hidden
	p := d.ctxLen
	hid := d.hiddenAt(p - 1)
	if hid == nil || len(blockIn) < 2 {
		return make([][]float32, len(blockIn)), nil
	}
	if err := d.h.hold(p, len(blockIn)-1); err != nil {
		return nil, err
	}
	defer func() { err = errors.Join(err, d.h.rewind()) }()
	// A Qwen4-MoE target's row carries its token id after the embedding; the head takes the embedding.
	emb, bufs := blockIn[0][:n], [2][]float32{make([]float32, d.hidW), make([]float32, d.hidW)}
	e := make([]float32, n)
	for k := 0; k < len(blockIn)-1; k++ {
		next := bufs[k%2]
		if k == len(blockIn)-2 {
			next = nil // the last draft's output feeds no further step
		}
		id, err := d.h.step(emb, hid, p+k, next)
		if err != nil {
			return nil, err
		}
		d.drafted = append(d.drafted, id)
		d.src.Embed(id, e)
		emb, hid = e, next
	}
	return make([][]float32, len(blockIn)), nil
}

// BreakEvenTokensPerRound is the acceptance guard's bar for the MTP head (specdecode.BreakEvenDrafter). A round costs one batched
// verify of Depth+1 rows, near one decode on a model whose decode is bound by reading its weights, and Depth one-layer steps, a
// fraction of one: a round that commits 1.5 tokens pays for itself there. DFlash's default (2.5) holds a costlier drafter.
func (d *mtpDrafter) BreakEvenTokensPerRound() float64 { return 1.5 }

// DraftTokens returns the last DraftBlock's drafts, one per trunk row after the first (the loop passes trunk[1:]).
func (d *mtpDrafter) DraftTokens(trunk [][]float32) ([]int, error) {
	return slices.Clone(d.drafted[:min(len(trunk), len(d.drafted))]), nil
}

// attachMTPTo attaches src's head on target's device and ties its lifetime to target.
func attachMTPTo(target *cudaResident, src *mtp.Drafter) (*mtpDrafter, error) {
	d, err := attachMTP(src, target)
	if err != nil {
		return nil, err
	}
	target.companions = append(target.companions, d.h.Close)
	return d, nil
}

// =============================================================================
// A layer split as a drafting host: the MTP head attaches beside the last range, and a capture tap lands in the range that holds
// it (the input tap in the first).

var _ decoder.ResidentDrafterHost = (*splitResident)(nil)

// AttachBlockDrafter attaches an MTP head beside the last range. A block drafter of its own weights (DFlash, DSpark) reads taps
// across ranges and is not split-aware.
func (s *splitResident) AttachBlockDrafter(w decoder.BlockDrafterWeights) (decoder.ResidentBlockDrafter, error) {
	m, ok := w.(*mtp.Drafter)
	if !ok {
		return nil, errors.New("layer split: only a checkpoint's MTP head drafts through a split")
	}
	return attachMTPTo(s.last(), m)
}

// SetBatchedCapture arms each tap in the range that holds its layer, the input tap in the first range.
func (s *splitResident) SetBatchedCapture(taps []int) error {
	per := make([][]int, len(s.parts))
	s.capAt = s.capAt[:0]
	for _, t := range taps {
		i, local := 0, t
		if t != dresident.TapInput {
			i = slices.IndexFunc(s.parts, func(p *cudaResident) bool { return t >= p.part.lo && t < p.part.hi })
			if i < 0 {
				return fmt.Errorf("layer split: no range holds capture tap %d", t)
			}
			local = t - s.parts[i].part.lo
		}
		per[i] = append(per[i], local)
		s.capAt = append(s.capAt, [2]int{i, len(per[i]) - 1})
	}
	for i, p := range s.parts {
		if err := p.SetBatchedCapture(per[i]); err != nil {
			return fmt.Errorf("layer split: range %d: %w", i, err)
		}
	}
	return nil
}

// BatchedCapture gathers the last batched forward's rows from the ranges, in the order the taps were armed.
func (s *splitResident) BatchedCapture() [][]float32 {
	out := make([][]float32, len(s.capAt))
	for k, at := range s.capAt {
		if c := s.parts[at[0]].BatchedCapture(); at[1] < len(c) {
			out[k] = c[at[1]]
		}
	}
	return out
}

func (r splitRuntimeSub) DrafterHostAvailable() bool { return true }
func (r splitRuntimeSub) AttachBlockDrafter(w decoder.BlockDrafterWeights) (decoder.ResidentBlockDrafter, error) {
	return r.s.AttachBlockDrafter(w)
}

// rmsScaledOff writes (w+off)·rms(x) to dst: x divided by its root mean square, times w+off elementwise.
func rmsScaledOff(dst, x, w []float32, off float32, eps float64) {
	var ss float64
	for _, v := range x {
		ss += float64(v) * float64(v)
	}
	inv := float32(1 / math.Sqrt(ss/float64(len(x))+eps))
	for i, v := range x {
		dst[i] = v * inv * (w[i] + off)
	}
}
