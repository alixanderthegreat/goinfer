//go:build cuda

package cuda

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strconv"
	"strings"
	"sync/atomic"

	"github.com/townsendmerino/goinfer/backend/cuda/internal/fitdecide"
	gpu "github.com/townsendmerino/goinfer/backend/cuda/internal/gpudev"
	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/decoder/resident"
)

// A layer split runs a model too large for one device across several, the way llama.cpp's layer split does: each device holds
// a contiguous range of layers, built and run by an ordinary cudaResident restricted to that range, and the residual stream is
// copied from one range's device to the next once per token. Only the last range holds the final norm and the LM head.
//
// Each runner is the single-device code unchanged. It sees its range as layers 0..n-1: its own state (r.layers, the KV, the
// recurrent state) is indexed locally, and only the reads of the model's per-layer data (the weights, the program, the backend
// view) add the range's first layer through ml. With the zero layerPart that offset is 0, so a whole-model build is unaffected.

// layerPart is one runner's share of a layer split: model layers [lo, hi) on device dev. head marks the last range, the one
// whose final norm and LM head produce the logits. Every range uploads the head for now (the build and its graphs assume one);
// only the last runs it. The zero value, lo == hi == 0, is not a split.
type layerPart struct {
	lo, hi int
	dev    int
	head   bool
	priced int64 // the weights the build priced for this range (rangeWeightBytes), set by its fit check
}

func (p layerPart) split() bool { return p.hi > 0 }

// companionBytes is the companion bytes (Model.ExtraResidentBytes) this build's device must keep free: all of them on device 0 and
// for a whole model, and on a split's later devices all but the part that lands on device 0 (a vision tower).
func (p layerPart) companionBytes(m residentModel) int64 {
	if p.dev == 0 {
		return m.ExtraResidentBytes()
	}
	return m.ExtraResidentBytes() - m.ExtraResidentFirstDeviceBytes()
}

// holdsHead reports whether this build uploads the LM head: the whole model, or a split's last range (the one the head runs on:
// splitResident.last). An earlier range only hands its residual rows on.
func (p layerPart) holdsHead(nLayers int) bool { return !p.split() || p.hi == nLayers }

// admit checks that the model can be split at this range: the range lies inside the model, and no feature reaches across a range
// boundary. Gemma 4's per-layer embeddings feed every layer from the embedding row, and its KV-shared layers read another layer's
// cache; both would need state carried between devices, so both decline.
func (p layerPart) admit(m residentModel, nLayers, pleP int) error {
	if p.lo < 0 || p.hi > nLayers || p.lo >= p.hi {
		return fmt.Errorf("layer split: range [%d,%d) is outside the model's %d layers", p.lo, p.hi, nLayers)
	}
	if pleP > 0 {
		return errors.New("layer split: Gemma 4 per-layer embeddings feed every layer from the embedding row")
	}
	bv := m.BackendView()
	for l := range nLayers {
		if bv.Layer(l).KVSrc() != l {
			return fmt.Errorf("layer split: layer %d reads layer %d's KV cache", l, bv.Layer(l).KVSrc())
		}
	}
	if m.MoECacheExperts() {
		return errors.New("layer split: the MoE expert cache is not split-aware")
	}
	return nil
}

// ml is the model's index of this build's local layer l.
func (s *buildState) ml(l int) int { return s.part.lo + l }

// ml is the model's index of this runner's local layer l.
func (r *cudaResident) ml(l int) int { return r.part.lo + l }

// createDevice opens the device this runner's range lives on: device 0 unless the build is part of a split.
func (r *cudaResident) createDevice() (*Device, error) {
	if r.part.split() {
		return CreateDevice(r.part.dev)
	}
	return CreateSystemDefaultDevice()
}

// forwardHidden runs this runner's layers for one token and returns the residual stream after them (hidden floats; a Qwen4-MoE
// model's four streams and the token id, downloadHandoff): what the next range takes as its input row. It writes this position's
// K/V like Forward and skips the head, which a range that is not the last does not hold.
func (r *cudaResident) forwardHidden(input []float32, pos int) ([]float32, error) {
	return r.forwardHiddenAt(input, pos, pos)
}

// forwardHiddenAt is forwardHidden with the rotation position (ropePos) apart from the KV position (pos), as ForwardMRoPE takes
// them: decode past an image block rotates by its m-RoPE position.
func (r *cudaResident) forwardHiddenAt(input []float32, pos, ropePos int) ([]float32, error) {
	if e := r.checkCap(pos, 1); e != nil {
		return nil, e
	}
	if pos == 0 {
		r.Reset() // fresh sequence: re-zero recurrent state, as Forward does
		if r.resetErr != nil {
			return nil, r.resetErr
		}
	}
	n, get := r.hidden, func(out []float32) error { return gpu.Download(r.x, out) }
	if r.q4 != nil {
		n, get = r.q4.handoffFloats(r.hidden), r.downloadHandoff
	}
	out := make([]float32, n)
	err := r.do(func() error {
		if e := r.launchToken(input, pos, ropePos, false); e != nil {
			return e
		}
		if e := r.stream.Sync(); e != nil {
			return e
		}
		return get(out)
	})
	return out, err
}

// rowPut is the put launchRow takes for a token's input row: the embedding row into r.x (uploadEmb), or on a Qwen4-MoE range past
// the first, the four streams and the token id the range before handed on (uploadStreams). pos is the row's position, which a
// learned-position model's first range adds to it.
func (r *cudaResident) rowPut(row []float32, pos int) func() error {
	if r.q4 != nil && r.part.lo > 0 {
		return func() error { return r.uploadStreams(row) }
	}
	return func() error { return r.uploadEmb(row, pos) }
}

// rangeAttnWidths is sizeAttnScratch's widest softmax layer (the attention width, the KV width and the head dim) as this build's
// layers give it, or on a split range that holds only recurrent layers (a zero width), the model's softmax layers' widths, so the
// shared scratch is the whole model's.
func (s *buildState) rangeAttnWidths(maxQDim, maxKVDim, maxHd int) (int, int, int) {
	if maxQDim > 0 || !s.part.split() {
		return maxQDim, maxKVDim, maxHd
	}
	bv := s.m.BackendView()
	for ml := range bv.Dims().Layers {
		if x, _, ok := cudaMixerOf(s.m.Program().Layers[ml]); !ok || x != decoder.MixerAttention {
			continue
		}
		hd := bv.Layer(ml).HeadDim()
		maxQDim, maxKVDim, maxHd = max(maxQDim, s.nH*hd), max(maxKVDim, bv.Layer(ml).KVHeads()*hd), max(maxHd, hd)
	}
	return maxQDim, maxKVDim, maxHd
}

// splitPlan reads GOINFER_CUDA_SPLIT: the number of layers on each device, in device order, comma separated ("33,32"), or
// "even" for an equal share over every visible device. "" or "off" is no split.
func splitPlan(spec string, nLayers int) ([]layerPart, error) {
	spec = strings.TrimSpace(spec)
	if spec == "" || spec == "off" {
		return nil, nil
	}

	var counts []int
	if spec == "even" {
		n, err := DeviceCount()
		if err != nil {
			return nil, err
		}
		if n < 2 {
			return nil, fmt.Errorf("GOINFER_CUDA_SPLIT=even: %d CUDA device(s) visible, a split needs 2 or more", n)
		}
		for i := range n {
			counts = append(counts, nLayers/n+boolInt(i < nLayers%n))
		}
	} else {
		for f := range strings.SplitSeq(spec, ",") {
			c, err := strconv.Atoi(strings.TrimSpace(f))
			if err != nil || c <= 0 {
				return nil, fmt.Errorf("GOINFER_CUDA_SPLIT=%q: want layer counts per device (\"33,32\") or \"even\"", spec)
			}
			counts = append(counts, c)
		}
	}

	total := 0
	for _, c := range counts {
		total += c
	}
	if total != nLayers {
		return nil, fmt.Errorf("GOINFER_CUDA_SPLIT=%q: the counts add to %d, the model has %d layers", spec, total, nLayers)
	}
	if len(counts) < 2 {
		return nil, fmt.Errorf("GOINFER_CUDA_SPLIT=%q: a split needs 2 or more devices", spec)
	}

	parts := make([]layerPart, len(counts))
	lo := 0
	for i, c := range counts {
		parts[i] = layerPart{lo: lo, hi: lo + c, dev: i, head: i == len(counts)-1}
		lo += c
	}
	return parts, nil
}

func boolInt(b bool) int {
	if b {
		return 1
	}
	return 0
}

// =============================================================================

// splitResident is the decoder's ResidentForward over a layer split: each token runs every range in order, the residual stream
// copied through host memory between them (one row of hidden floats each way per token per boundary), and the last range
// returns the logits. It offers only the base contract; the decoder runs prefill and verify through it token by token.
type splitResident struct {
	parts []*cudaResident
	// promptEnd is the whole prompt's end while PrefillLastMarked runs its two prefills, so both halves judge the fast-prefill floor on
	// it; zero otherwise.
	promptEnd int

	// batchedPrefills counts PrefillLast calls that ran batched through every range, so a test can tell the batched path from
	// the decoder's sequential fallback.
	batchedPrefills atomic.Int64
	// pipelinedPrefills counts the batched prefills that ran the ranges at once (prefillPipelined).
	pipelinedPrefills atomic.Int64
	// pipelineOff runs every prefill range after range, as before the pipeline: a test's comparison.
	pipelineOff bool
	// slotPlant breaks UseKVSlot for a test's plant (splitSlotPlantFirstOnly binds the first range alone); splitSlotPlantNone in a build.
	slotPlant splitSlotPlant
	// passRowsDense chunks a pipelined prefill at a dense model's per-pass cost (pipelinePassRows) whatever the ranges hold: a test's
	// comparison.
	passRowsDense bool

	// capAt places each armed capture tap: its range and its slot among that range's taps (SetBatchedCapture, mtp.go).
	capAt [][2]int
}

var _ decoder.ResidentForward = (*splitResident)(nil)

func (s *splitResident) last() *cudaResident { return s.parts[len(s.parts)-1] }

// through runs every range but the last, returning the residual row the last one takes.
func (s *splitResident) through(embedding []float32, pos int) ([]float32, error) {
	row := embedding
	for i, p := range s.parts[:len(s.parts)-1] {
		h, err := p.forwardHidden(row, pos)
		if err != nil {
			return nil, fmt.Errorf("layer split: range %d (layers %d-%d, device %d): %w", i, p.part.lo, p.part.hi-1, p.part.dev, err)
		}
		row = h
	}
	return row, nil
}

// throughAt is through with the rotation position apart from the KV position (ForwardMRoPE).
func (s *splitResident) throughAt(embedding []float32, pos, ropePos int) ([]float32, error) {
	row := embedding
	for i, p := range s.parts[:len(s.parts)-1] {
		h, err := p.forwardHiddenAt(row, pos, ropePos)
		if err != nil {
			return nil, fmt.Errorf("layer split: range %d (layers %d-%d, device %d): %w", i, p.part.lo, p.part.hi-1, p.part.dev, err)
		}
		row = h
	}
	return row, nil
}

// ForwardMRoPE runs one token through every range with its rotation position apart from its KV position, as one device's
// ForwardMRoPE does, and returns its logits.
func (s *splitResident) ForwardMRoPE(embedding []float32, pos, ropePos int) ([]float32, error) {
	row, err := s.throughAt(embedding, pos, ropePos)
	if err != nil {
		return nil, err
	}
	return s.last().ForwardMRoPE(row, pos, ropePos)
}

// mropePrefillReady reports whether every range has the batched m-RoPE kernels: an image prompt's prefill runs on all of them.
func (s *splitResident) mropePrefillReady() bool {
	for _, p := range s.parts {
		if !p.mropePrefillReady {
			return false
		}
	}
	return true
}

// hybridMRoPEPrefill is one device's HybridMRoPEPrefill over the whole model: every range has the m-RoPE kernels, no layer is
// MoE, and some layer is Gated DeltaNet, whose recurrence the ranges' passes run over the spliced image rows.
func (s *splitResident) hybridMRoPEPrefill() bool {
	if !s.mropePrefillReady() {
		return false
	}
	if q4 := s.parts[0].q4; q4 != nil { // Qwen4-MoE: every range's own pass takes the table (HybridMRoPEPrefill)
		for _, p := range s.parts {
			if !p.HybridMRoPEPrefill() {
				return false
			}
		}
		return true
	}
	delta := false
	for _, p := range s.parts {
		for l := range p.layers {
			if p.layers[l].isMoE || p.layers[l].g4moe {
				return false
			}
			delta = delta || p.layers[l].isDeltaNet()
		}
	}
	return delta
}

// PrefillMRoPELast is one device's PrefillMRoPELast across the ranges: each range but the last runs the image prompt's passes with
// the m-RoPE table and hands its residual rows on (residualAll), and the last returns the logits. The ranges run one after
// another, not pipelined: an image turn is the rare one, and this keeps the split's text pipeline untouched. The floor is the
// whole prompt's, as for PrefillLast.
func (s *splitResident) PrefillMRoPELast(ctx context.Context, embeddings [][]float32, startPos int, mropePos [][3]int) ([]float32, error) {
	M := len(embeddings)
	if M == 0 {
		return nil, fmt.Errorf("layer split: empty prompt")
	}
	if len(mropePos) != startPos+M {
		return nil, fmt.Errorf("layer split: mropePos len %d, want %d (startPos+M): %w", len(mropePos), startPos+M, errPrefillDeclined)
	}
	if !s.mropePrefillReady() {
		return nil, fmt.Errorf("layer split: m-RoPE batched kernels unavailable on a range: %w", errPrefillDeclined)
	}
	for i, p := range s.parts {
		if err := p.prefillStaticDecline(); err != nil {
			return nil, fmt.Errorf("layer split: range %d: %w", i, err)
		}
		if err := p.checkCap(startPos, M); err != nil {
			return nil, err
		}
	}
	for _, p := range s.parts {
		p.splitOrdinary, p.splitPromptLen = true, startPos+M
	}
	defer func() {
		for _, p := range s.parts {
			p.splitOrdinary, p.splitPromptLen = false, 0
		}
	}()
	rows := embeddings
	for i, p := range s.parts[:len(s.parts)-1] {
		out, err := p.residualAll(ctx, rows, startPos, mropePos)
		if err != nil {
			if i == 0 && errors.Is(err, errPrefillDeclined) {
				return nil, err // nothing committed yet: the decoder's fallback is safe
			}
			return nil, splitRangeErr(err, "layer split: range %d (layers %d-%d) m-RoPE prefill", i, p.part.lo, p.part.hi-1)
		}
		rows = out
	}
	logits, err := s.last().PrefillMRoPELast(ctx, rows, startPos, mropePos)
	if err != nil {
		return nil, splitRangeErr(err, "layer split: last range m-RoPE prefill")
	}
	s.batchedPrefills.Add(1)
	return logits, nil
}

// Forward runs one token through every range and returns its logits.
func (s *splitResident) Forward(embedding []float32, pos int) ([]float32, error) {
	row, err := s.through(embedding, pos)
	if err != nil {
		return nil, err
	}
	return s.last().Forward(row, pos)
}

// ForwardN runs consecutive tokens one at a time: bit-identical to len(embeddings) Forward calls, as the contract requires.
func (s *splitResident) ForwardN(embeddings [][]float32, startPos int) ([][]float32, error) {
	out := make([][]float32, 0, len(embeddings))
	for i, e := range embeddings {
		logits, err := s.Forward(e, startPos+i)
		if err != nil {
			return out, err
		}
		// Forward returns the runner's reused logits buffer: keep a copy per row.
		out = append(out, append([]float32(nil), logits...))
	}
	return out, nil
}

// UploadKV writes a layer's K/V into the range that holds it.
func (s *splitResident) UploadKV(layer, base int, keys, vals []float32) error {
	for _, p := range s.parts {
		if layer >= p.part.lo && layer < p.part.hi {
			return p.UploadKV(layer-p.part.lo, base, keys, vals)
		}
	}
	return fmt.Errorf("layer split: no range holds layer %d", layer)
}

// TruncateTo is a no-op on every range (the resident caches are positional).
func (s *splitResident) TruncateTo(pos int) {
	for _, p := range s.parts {
		p.TruncateTo(pos)
	}
}

// Reset clears every range's state for a fresh generation.
func (s *splitResident) Reset() {
	for _, p := range s.parts {
		p.Reset()
	}
}

// Close releases every range.
func (s *splitResident) Close() error {
	var errs []error
	for _, p := range s.parts {
		if err := p.Close(); err != nil {
			errs = append(errs, err)
		}
	}
	return errors.Join(errs...)
}

// ContextCap is the smallest range's resident KV capacity, so callers clamp to what every range can hold.
func (s *splitResident) ContextCap() int {
	c := s.parts[0].ContextCap()
	for _, p := range s.parts[1:] {
		c = min(c, p.ContextCap())
	}
	return c
}

// splitCtxCap is a split range's resident context: the request, or the single-device default when none was made, bounded by the
// model's own window.
// splitRangeErr is a range's prefill failure as the split returns it: err's text under what (a format and its args), and of err's
// chain only the ends the decoder acts on, so it ends the turn instead of retrying it on the per-token path: the KV pool stopping a
// conversation past its share (decoder.ErrKVPoolFull) and the request's context ending. A range's decoder.PrefillPartial is not
// passed on: its Next counts that range's rows, and the ranges after it wrote fewer.
func splitRangeErr(err error, what string, args ...any) error {
	msg := fmt.Sprintf(what, args...) + ": " + err.Error()
	for _, end := range []error{decoder.ErrKVPoolFull, context.Canceled, context.DeadlineExceeded} {
		if errors.Is(err, end) {
			return &splitEndErr{msg: msg, end: end}
		}
	}
	return errors.New(msg)
}

// splitEndErr is splitRangeErr's error for a failure the decoder acts on: its text, unwrapping to that end alone.
type splitEndErr struct {
	msg string
	end error
}

func (e *splitEndErr) Error() string { return e.msg }
func (e *splitEndErr) Unwrap() error { return e.end }

func splitCtxCap(request, modelCtx int) int {
	c := request
	if c <= 0 {
		c = cudaCtxCapDefault
	}
	if modelCtx > 0 && c > modelCtx {
		c = modelCtx
	}
	return c
}

// checkRangeWeightsFit is the weights check of bindKernels. A whole-model build prices the model's dense weights (checkWeightsFit on
// the resident). A split range prices only the weights it planned (rangeWeightBytes), against its own device's free memory, and
// keeps the price in r.part.priced.
func (s *buildState) checkRangeWeightsFit(r *cudaResident) error {
	if !s.part.split() {
		return r.checkWeightsFit(s.m)
	}
	free, _, err := r.dev.Context().MemInfo()
	r.part.priced = s.rangeWeightBytes()
	return fitdecide.WeightsFitDecision(r.part.priced, 0, int64(free), err == nil, r.ctxMargin())
}

// rangeWeightBytes is a split range's share of the weights: every buffer it planned, the head's step on the range that runs it (a
// Qwen4-MoE model's final mixer), and its layers' share of the plan's allocation rounding (decoder.Model.PlanSlack, by layer
// count), so the plan stays the one place that rounding is computed.
func (s *buildState) rangeWeightBytes() int64 {
	parts := []any{s.hls, s.hlm}
	total := s.m.BackendView().Dims().Layers
	if s.q4P != nil && s.part.holdsHead(total) {
		parts = append(parts, &s.q4P.final)
	}
	var weights int64
	walkWeightBuffers(parts, func(n int64, _ bool) {
		if n > 0 {
			weights += weightAligned(n)
		}
	})
	if total > 0 {
		weights += s.m.PlanSlack("cuda") * int64(s.nLayers) / int64(total)
	}
	return weights
}

// resolveContext sets r.ctxCap and its margin. A whole-model build plans the context against free VRAM (resolveCtxCapFitFree). The
// plan prices the whole model against one device, so a split range takes the requested context (the default when none was asked),
// bounded by the model's window; the KV allocation and checkKVFits refuse one that does not fit.
func (s *buildState) resolveContext(r *cudaResident, kvSlotsReq int, kvRound int64, readFree func() (int64, bool)) {
	m := s.m
	if s.part.split() {
		r.ctxCap = splitCtxCap(kvShareSlotRequest(m, kvSlotsReq), m.Config().MaxPositions)
		r.ctxMarginCtx = r.ctxCap
		r.ctxMarginBytes = r.ctxMarginFor(r.ctxCap)
		return
	}
	r.ctxCap, r.ctxMarginBytes = resolveCtxCapFitFree(m, kvShareSlotRequest(m, kvSlotsReq), m.Config().MaxPositions, kvSlotsReq,
		func(ctx int) int64 { r.ctxMarginCtx = ctx; return r.ctxMarginFor(ctx) }, kvRound, readFree)
}

// =============================================================================
// The split's subsystems: batched prefill through every range, the greedy and KV-only decode fast paths, and the context cap.

var _ decoder.ResidentSubsystemProvider = (*splitResident)(nil)

// ResidentSubsystems is decoder.ResidentSubsystemProvider's: what the split offers beyond the base Forward.
func (s *splitResident) ResidentSubsystems() decoder.ResidentSubsystems {
	return decoder.ResidentSubsystems{
		Decode:  splitDecodeSub{s: s},
		Prefill: splitPrefillSub{s: s},
		KV:      splitKVSub{s: s},
		Runtime: splitRuntimeSub{s: s},
	}
}

// PrefillLast ingests a prompt in batched passes through every range: each range but the last returns every row's residual
// stream after its layers (ResidualAll), which the next range takes as its rows, and the last returns the final row's logits.
// Each range writes its own layers' K/V and, from position 0, restarts its own recurrence, as a whole-model prefill does.
//
// A range that declines statically is found before any range runs, so a decline commits nothing and the decoder's sequential
// fallback starts clean. A failure after an earlier range has committed rows is returned as a hard error, not a decline:
// re-running those rows sequentially would advance a recurrent layer's state twice.
func (s *splitResident) PrefillLast(ctx context.Context, embeddings [][]float32, startPos int) ([]float32, error) {
	for i, p := range s.parts {
		if err := p.prefillStaticDecline(); err != nil {
			return nil, fmt.Errorf("layer split: range %d: %w", i, err)
		}
		if err := p.checkCap(startPos, len(embeddings)); err != nil {
			return nil, err
		}
	}

	// A yield (decoder.WithPrefillYield) is the pipeline's to ask, between its chunks; no range stops on its own.
	yield := decoder.PrefillYieldOf(ctx)
	ctx = decoder.WithPrefillYield(ctx, nil)
	// Every range's passes belong to this one prompt prefill, whose floor is the whole prompt's (a marked prefill's halves included).
	end := max(startPos+len(embeddings), s.promptEnd)
	for _, p := range s.parts {
		p.splitOrdinary, p.splitPromptLen = true, end
	}
	defer func() {
		for _, p := range s.parts {
			p.splitOrdinary, p.splitPromptLen = false, 0
		}
	}()

	for _, p := range s.parts {
		defer p.qwen4Prefetch(embeddings, startPos)()
	}
	w := s.pipelineWidth()
	if w > 0 {
		w = pipelineChunk(len(embeddings), w, len(s.parts), s.pipelinePassCost())
	}
	if w > 0 && len(embeddings) > w {
		logits, committed, err := s.prefillPipelined(ctx, embeddings, startPos, w, yield)
		if committed {
			if err == nil {
				s.batchedPrefills.Add(1)
				s.pipelinedPrefills.Add(1)
			}
			return logits, err
		}
		// Range 0 failed on the first chunk and nothing is written anywhere: the prompt runs range after range below, which retries
		// a pass that ran out of memory at half the width and reports a decline as one.
	}

	rows := embeddings
	for i, p := range s.parts[:len(s.parts)-1] {
		out, err := p.ResidualAll(ctx, rows, startPos)
		if err != nil {
			if i == 0 && errors.Is(err, errPrefillDeclined) {
				return nil, err // nothing committed yet: the sequential fallback is safe
			}
			return nil, splitRangeErr(err, "layer split: range %d (layers %d-%d) prefill", i, p.part.lo, p.part.hi-1)
		}
		rows = out
	}

	logits, err := s.last().PrefillLast(ctx, rows, startPos)
	if err != nil {
		return nil, splitRangeErr(err, "layer split: last range prefill")
	}
	s.batchedPrefills.Add(1)
	return logits, nil
}

// PrefillYields (decoder.PrefillYielder): a pipelined prefill stops between its chunks when its yield asks (prefillPipelined). A split
// that does not pipeline runs range after range, and cannot stop part way.
func (s *splitResident) PrefillYields() bool { return s.pipelineWidth() > 0 }

// ResidualAll (decoder.ResidentPrefillSubsystem) is PrefillLast's range-after-range path with the last range returning every
// row's residual too, so a head that reads every position (PromptHiddenAll) runs on the devices instead of the CPU. Every range
// takes the exact kernels, as a whole-model ResidualAll does (splitOrdinary stays false), so the rows are the whole model's.
// A decline before any range has written is returned as one; a failure after is a hard error, as in PrefillLast.
func (s *splitResident) ResidualAll(ctx context.Context, embeddings [][]float32, startPos int) ([][]float32, error) {
	for i, p := range s.parts {
		if err := p.prefillStaticDecline(); err != nil {
			return nil, fmt.Errorf("layer split: range %d: %w", i, err)
		}
		if err := p.checkCap(startPos, len(embeddings)); err != nil {
			return nil, err
		}
	}
	rows := embeddings
	for i, p := range s.parts {
		out, err := p.ResidualAll(ctx, rows, startPos)
		if err != nil {
			if i == 0 && errors.Is(err, errPrefillDeclined) {
				return nil, err // nothing written yet
			}
			return nil, fmt.Errorf("layer split: range %d (layers %d-%d) residual rows: %w", i, p.part.lo, p.part.hi-1, err)
		}
		rows = out
	}
	return rows, nil
}

// HiddenLast (decoder.ResidentPrefillSubsystem) is ResidualAll's twin for the last row: every range but the last hands its rows
// on, and the last returns the final row's post-norm hidden state (PromptHidden, and the head check of an every-position
// scorer), so it too runs on the devices instead of the CPU. The ranges take the exact kernels, as a whole-model HiddenLast does.
func (s *splitResident) HiddenLast(ctx context.Context, embeddings [][]float32, startPos int) ([]float32, error) {
	for i, p := range s.parts {
		if err := p.prefillStaticDecline(); err != nil {
			return nil, fmt.Errorf("layer split: range %d: %w", i, err)
		}
		if err := p.checkCap(startPos, len(embeddings)); err != nil {
			return nil, err
		}
	}
	rows := embeddings
	for i, p := range s.parts[:len(s.parts)-1] {
		out, err := p.ResidualAll(ctx, rows, startPos)
		if err != nil {
			if i == 0 && errors.Is(err, errPrefillDeclined) {
				return nil, err // nothing written yet
			}
			return nil, fmt.Errorf("layer split: range %d (layers %d-%d) residual rows: %w", i, p.part.lo, p.part.hi-1, err)
		}
		rows = out
	}
	h, err := s.last().HiddenLast(ctx, rows, startPos)
	if err != nil {
		return nil, fmt.Errorf("layer split: last range hidden state: %w", err)
	}
	return h, nil
}

type splitPrefillSub struct {
	decoder.NoopResidentPrefill
	s *splitResident
}

func (p splitPrefillSub) PrefillAvailable() bool { return true }
func (p splitPrefillSub) PrefillLast(ctx context.Context, embeddings [][]float32, startPos int) ([]float32, error) {
	return p.s.PrefillLast(ctx, embeddings, startPos)
}
func (p splitPrefillSub) HiddenLastAvailable() bool { return true }
func (p splitPrefillSub) HiddenLast(ctx context.Context, embeddings [][]float32, startPos int) ([]float32, error) {
	return p.s.HiddenLast(ctx, embeddings, startPos)
}
func (p splitPrefillSub) ResidualAllAvailable() bool { return true }
func (p splitPrefillSub) ResidualAll(ctx context.Context, embeddings [][]float32, startPos int) ([][]float32, error) {
	return p.s.ResidualAll(ctx, embeddings, startPos)
}
func (p splitPrefillSub) PrefillMarkedAvailable() bool { return p.s.recurrent() }
func (p splitPrefillSub) PrefillMarkAlign() int        { return p.s.prefillMarkAlign() }
func (p splitPrefillSub) PrefillLastMarked(ctx context.Context, embeddings [][]float32, startPos, mark int, at func(pos int)) ([]float32, error) {
	return p.s.PrefillLastMarked(ctx, embeddings, startPos, mark, at)
}
func (p splitPrefillSub) MRoPEPrefillAvailable() bool { return p.s.mropePrefillReady() }
func (p splitPrefillSub) HybridMRoPEPrefill() bool    { return p.s.hybridMRoPEPrefill() }
func (p splitPrefillSub) PrefillMRoPELast(ctx context.Context, embeddings [][]float32, startPos int, mropePos [][3]int) ([]float32, error) {
	return p.s.PrefillMRoPELast(ctx, embeddings, startPos, mropePos)
}
func (p splitPrefillSub) PrefillPathInfo() (bool, string, bool) {
	return true, "layer split: batched passes per range, residual rows handed between devices", true
}

type splitDecodeSub struct {
	decoder.NoopResidentDecode
	s *splitResident
}

// GreedyAvailable: the last range reduces the argmax on its device, so a greedy token reads back 4 bytes, not the logits.
func (d splitDecodeSub) GreedyAvailable() bool { return true }
func (d splitDecodeSub) ForwardArgmax(embedding []float32, pos int) (int, error) {
	row, err := d.s.through(embedding, pos)
	if err != nil {
		return 0, err
	}
	return d.s.last().ForwardArgmax(row, pos)
}

// TopKAvailable: the last range reduces the logits row to its k best on its device, as ForwardArgmax reduces it to one, so a filtered
// sample (top_k, top_p, min_p) reads back the candidates and not the whole row (goinfer #143). The rule is the last range's.
func (d splitDecodeSub) TopKAvailable() bool { return d.s.last().TopKAvailable() }
func (d splitDecodeSub) ForwardTopK(embedding []float32, pos, k int, temperature float64, wantZ bool) (resident.TopKRow, error) {
	row, err := d.s.through(embedding, pos)
	if err != nil {
		return resident.TopKRow{}, err
	}
	return d.s.last().ForwardTopK(row, pos, k, temperature, wantZ)
}

// SampleAvailable: the last range draws a temperature-only sample on its device (Gumbel-max) and returns just the id.
func (d splitDecodeSub) SampleAvailable() bool { return d.s.last().SampleAvailable() }
func (d splitDecodeSub) ForwardSample(embedding []float32, pos int, temperature float64, seed, draw uint64) (int, error) {
	row, err := d.s.through(embedding, pos)
	if err != nil {
		return 0, err
	}
	return d.s.last().ForwardSample(row, pos, temperature, seed, draw)
}

// NoLogitsAvailable: a prompt token whose logits nobody reads writes its K/V in every range and skips the head.
func (d splitDecodeSub) MRoPEDecodeAvailable() bool { return true }
func (d splitDecodeSub) ForwardMRoPE(embedding []float32, pos, ropePos int) ([]float32, error) {
	return d.s.ForwardMRoPE(embedding, pos, ropePos)
}
func (d splitDecodeSub) NoLogitsAvailable() bool { return true }
func (d splitDecodeSub) ForwardNoLogits(embedding []float32, pos int) error {
	row, err := d.s.through(embedding, pos)
	if err != nil {
		return err
	}
	return d.s.last().ForwardNoLogits(row, pos)
}

type splitRuntimeSub struct {
	decoder.NoopResidentRuntime
	s *splitResident
}

// ResidentCaps reports the smallest range's context cap: a position every range can hold.
func (r splitRuntimeSub) ResidentCaps() decoder.ResidentCaps {
	return decoder.ResidentCaps{ContextCap: r.s.ContextCap(), OfferMinRows: r.s.parts[0].prefillOfferMinRows()}
}

// =============================================================================
// Speculative verify through a split. A recurrent (Gated DeltaNet) model verifies drafts without writing its state: every range
// runs its rows through the scan twins that never store and keeps them in its own arena, and the rows the loop accepts fold in
// later (FoldVerified, then the next verify or FlushFold), in every range alike. A non-recurrent model verifies with the ordinary
// batched pass, its K/V positional.

// verifyResiduals is ResidualAll in verify mode: this range's DeltaNet layers scan the rows without writing their state, the rows
// wait in its arena for FoldVerified, and the residual stream after its layers comes back for the next range. A range with no
// recurrent layer has nothing to keep and runs ResidualAll.
func (r *cudaResident) verifyResiduals(rows [][]float32, startPos int) ([][]float32, error) {
	r.faVerifyResidual = true // its rows attend on the lane, as the last range's verify and every range's decode do
	defer func() { r.faVerifyResidual = false }()
	a := r.dnSpec
	if r.dnet == nil {
		return r.ResidualAll(context.Background(), rows, startPos)
	}
	switch {
	case a == nil:
		return nil, errors.New("cuda: no speculative recurrent rows kept on this range")
	case len(rows) < 1 || len(rows) > a.rows:
		return nil, fmt.Errorf("cuda: a verify of %d rows; the arena holds 1 to %d", len(rows), a.rows)
	case startPos < 1:
		return nil, errors.New("cuda: a speculative verify at position 0")
	}
	r.dnSpecOn = true
	defer func() { r.dnSpecOn = false }()
	a.pos[a.bank^1] = startPos // where this verify's rows sit, for their fold (a Qwen4-MoE ring and indexer tail)
	out, err := r.ResidualAll(context.Background(), rows, startPos)
	a.bank, a.avail, a.pend = a.bank^1, 0, 0
	if err == nil {
		a.avail = len(rows)
	}
	return out, err
}

// recurrent reports whether any range keeps recurrent state, the case the fold path exists for.
func (s *splitResident) recurrent() bool {
	for _, p := range s.parts {
		if p.dnet != nil {
			return true
		}
	}
	return false
}

// VerifyLastNArgmax verifies drafted rows through every range and returns each row's argmax from the last.
func (s *splitResident) VerifyLastNArgmax(embeddings [][]float32, startPos int) ([]int, error) {
	if i := s.specUncovered(); i >= 0 {
		return nil, fmt.Errorf("layer split: range %d holds Qwen4-MoE state and no DeltaNet layer, so no verify arena", i)
	}
	rows := embeddings
	for i, p := range s.parts[:len(s.parts)-1] {
		out, err := p.verifyResiduals(rows, startPos)
		if err != nil {
			return nil, fmt.Errorf("layer split: range %d verify: %w", i, err)
		}
		rows = out
	}
	last := s.last()
	if last.dnet == nil {
		return last.PrefillLastNArgmax(rows, startPos)
	}
	return last.VerifyLastNArgmax(rows, startPos)
}

// VerifyLastNLogits is VerifyLastNArgmax returning every row's logits from the last range (specdecode.LogitsVerifier).
func (s *splitResident) VerifyLastNLogits(embeddings [][]float32, startPos int) ([][]float32, error) {
	if i := s.specUncovered(); i >= 0 {
		return nil, fmt.Errorf("layer split: range %d holds Qwen4-MoE state and no DeltaNet layer, so no verify arena", i)
	}
	rows := embeddings
	for i, p := range s.parts[:len(s.parts)-1] {
		out, err := p.verifyResiduals(rows, startPos)
		if err != nil {
			return nil, fmt.Errorf("layer split: range %d verify: %w", i, err)
		}
		rows = out
	}
	last := s.last()
	if last.dnet == nil {
		return last.PrefillLastN(rows, startPos)
	}
	return last.VerifyLastNLogits(rows, startPos)
}

// eachRecurrent runs f on every range that keeps recurrent state.
func (s *splitResident) eachRecurrent(f func(p *cudaResident) error) error {
	for i, p := range s.parts {
		if p.dnet == nil {
			continue
		}
		if err := f(p); err != nil {
			return fmt.Errorf("layer split: range %d: %w", i, err)
		}
	}
	return nil
}

// PrefillLastNArgmax runs every row through every range and returns each row's argmax: the ordinary batched verify.
func (s *splitResident) PrefillLastNArgmax(embeddings [][]float32, startPos int) ([]int, error) {
	rows, err := s.residualsBeforeLast(embeddings, startPos)
	if err != nil {
		return nil, err
	}
	return s.last().PrefillLastNArgmax(rows, startPos)
}

// PrefillSeedArgmax runs a prompt through every range and returns its last row's argmax: the head runs over that row alone, where
// PrefillLastNArgmax runs it over every row. It is PrefillLast and an argmax, as one device's is, so a block-spec seed (an MTP
// head's, its taps armed) takes the pipelined prefill.
func (s *splitResident) PrefillSeedArgmax(ctx context.Context, embeddings [][]float32, startPos int) (int, error) {
	row, err := s.PrefillLast(ctx, embeddings, startPos)
	if err != nil {
		return 0, err
	}
	best := 0
	for i, v := range row {
		if v > row[best] {
			best = i
		}
	}
	return best, nil
}

// residualsBeforeLast runs rows through every range but the last, in batched passes, returning the residual rows the last takes.
func (s *splitResident) residualsBeforeLast(rows [][]float32, startPos int) ([][]float32, error) {
	for i, p := range s.parts[:len(s.parts)-1] {
		out, err := p.ResidualAll(context.Background(), rows, startPos)
		if err != nil {
			return nil, fmt.Errorf("layer split: range %d: %w", i, err)
		}
		rows = out
	}
	return rows, nil
}

// RecurrentSpecAvailable: every recurrent range has the fold path (one without recurrent state needs none), and no range holds
// Qwen4-MoE state outside it (specUncovered).
func (r splitRuntimeSub) RecurrentSpecAvailable() bool {
	return r.s.recurrent() && r.s.specUncovered() < 0
}

// specUncovered is the first range a verify would write state into, or -1. A Qwen4-MoE range keeps its n-gram conv ring and
// indexer tail in the arena (allocRecurrentSpec), which only a range with a DeltaNet layer gets: one of attention layers alone would
// take every drafted row into them. (Such a range still loads the DeltaNet parameters, so dnet is no test.)
func (s *splitResident) specUncovered() int {
	for i, p := range s.parts {
		if p.q4 != nil && !slices.ContainsFunc(p.layers, func(Ly cudaLayer) bool { return Ly.isDeltaNet() }) {
			return i
		}
	}
	return -1
}

// PrepareRecurrentSpec allocates every recurrent range's arena for verifies of up to rows rows.
func (r splitRuntimeSub) PrepareRecurrentSpec(rows int) error {
	return r.s.eachRecurrent(func(p *cudaResident) error { return p.PrepareRecurrentSpec(rows) })
}

// RecurrentSpecRows is the widest verify every recurrent range's arena holds.
func (r splitRuntimeSub) RecurrentSpecRows() int {
	rows := -1
	_ = r.s.eachRecurrent(func(p *cudaResident) error {
		if n := p.RecurrentSpecRows(); rows < 0 || n < rows {
			rows = n
		}
		return nil
	})
	return max(rows, 0)
}

func (r splitRuntimeSub) VerifyLastNArgmax(embeddings [][]float32, startPos int) ([]int, error) {
	return r.s.VerifyLastNArgmax(embeddings, startPos)
}

func (r splitRuntimeSub) VerifyLastNLogits(embeddings [][]float32, startPos int) ([][]float32, error) {
	return r.s.VerifyLastNLogits(embeddings, startPos)
}

// SetRopeShift sets every range's rope shift (cudaResident.SetRopeShift); on an error each range is left at 0.
func (r splitRuntimeSub) SetRopeShift(d int) error {
	for i, p := range r.s.parts {
		if err := p.SetRopeShift(d); err != nil {
			for _, q := range r.s.parts {
				_ = q.SetRopeShift(0)
			}
			return fmt.Errorf("layer split: range %d: %w", i, err)
		}
	}
	return nil
}

// FoldVerified marks the last verify's first n rows committed in every recurrent range.
func (r splitRuntimeSub) FoldVerified(n int) error {
	return r.s.eachRecurrent(func(p *cudaResident) error { return p.FoldVerified(n) })
}

// FlushFold folds the marked rows now in every recurrent range.
func (r splitRuntimeSub) FlushFold() error {
	return r.s.eachRecurrent(func(p *cudaResident) error { return p.FlushFold() })
}

// DropFold forgets the marked and verified rows in every recurrent range.
func (r splitRuntimeSub) DropFold() {
	_ = r.s.eachRecurrent(func(p *cudaResident) error { p.DropFold(); return nil })
}

func (r splitRuntimeSub) SeedArgmaxAvailable() bool { return true }
func (r splitRuntimeSub) PrefillSeedArgmax(ctx context.Context, embeddings [][]float32, startPos int) (int, error) {
	return r.s.PrefillSeedArgmax(ctx, embeddings, startPos)
}

func (r splitRuntimeSub) LastNArgmaxAvailable() bool { return true }
func (r splitRuntimeSub) PrefillLastNArgmax(embeddings [][]float32, startPos int) ([]int, error) {
	return r.s.PrefillLastNArgmax(embeddings, startPos)
}

// VerifyPathInfo: a verify runs batched through every range.
func (r splitRuntimeSub) VerifyPathInfo() (bool, string, bool) {
	return true, "layer split: batched verify per range", true
}
