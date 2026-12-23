//go:build cuda

package cuda

import (
	"fmt"
	"slices"
	"strconv"
	"strings"

	gpu "github.com/townsendmerino/goinfer/backend/cuda/internal/gpudev"
	"github.com/townsendmerino/goinfer/backend/cuda/internal/launchgeom"
	"github.com/townsendmerino/goinfer/decoder/resident"
	"github.com/townsendmerino/goinfer/internal/runtime/batchplan"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
)

// fastPrefillEnabled reports which fast prefill kernels are selected, per lever: L2 (fused attention) and L3
// (tensor-core GEMM), and g32, whether they also serve a model with per-32 activations (actG32, the q4k lane). The levers
// are separately selectable so each can be measured against the exact path alone, and so a fidelity failure of the
// combined path can be attributed to a kernel.
//
// Default on above fastPrefillFloor, and `=0` is a complete undo. The default rests on the fidelity gate passing at
// every cell at or above that floor on both bench models and failing below it, which is why the floor is 512 and not
// lower; that failure stands on the record (docs/code-notes/cuda.md#fastPrefillEnabled,
// ). The exact path (attn_batched, gemm_w4a8_exact, gemv_w4a8_rn) stays bit-identical to the
// M=1 decode kernels, is what spec-decode verify and the parity gates run, and serves every shape the fast kernels decline
// (hd not in {64,96,128}, M below the mma row floors, int8 bundles, K%32 != 0, every prompt below the floor).
//
// An actG32 model takes whichever levers are selected, as every other model does (attn_fused, gemm_g32_mma); it is on by
// the maintainer's decision on the q4k fidelity record (docs/measurements/pf7-q4k-fidelity-2026-12-14/README.md).
//
//	GOINFER_CUDA_FAST_PREFILL  unset | 1 | true   both levers — THE DEFAULT, above the floor
//	                           0 | false | off    neither: the exact path everywhere (complete undo)
//	                           attn                L2 only (fused attention; exact GEMV)
//	                           gemm                L3 only (tensor-core GEMM; exact attention)
//	                           q4k | hd256         the default (kept so a setting written while either was opt-in still reads)
//
// L2 includes the fused attention at head dim 256 (attn_fused_hd256, fastAttn256), which unlike the other levers also serves
// a recurrent model's attention layers while its GEMMs stay exact. Its fidelity evidence is one model, ambiguous by its
// registered gate, and it is on by the maintainer's decision (docs/measurements/pt14f-hd256-gate-2026-12-14/README.md); 0,
// off, gemm and --exact-prefill turn it off.
func fastPrefillEnabled(v string) (attn, gemm, g32 bool) {
	switch strings.ToLower(strings.TrimSpace(v)) {
	case "0", "false", "off":
		return false, false, false
	case "attn":
		return true, false, true
	case "gemm":
		return false, true, true
	}
	// Unset, "1", "true", "q4k", "hd256" or anything else: both levers. An unrecognised value takes the default, not off: a
	// typo'd knob must not silently change which kernels serve production, and PrefillPath reports what is in use.
	return true, true, true
}

// selectFastPrefill sets the fast prefill levers for model m: GOINFER_CUDA_FAST_PREFILL's selection (fastPrefillEnabled),
// with Options.ExactPrefill (--exact-prefill) clearing every lever, so it wins over the knob.
func (r *cudaResident) selectFastPrefill(m residentModel) {
	r.fastAttn, r.fastGemm, r.fastG32 = fastPrefillEnabled(r.knobValue("GOINFER_CUDA_FAST_PREFILL"))
	r.fastAttn256 = r.fastAttn
	if m.ExactPrefill() {
		r.fastAttn, r.fastGemm, r.fastG32, r.fastAttn256 = false, false, false, false
	}
}

// g32Exact reports whether this is an actG32 model with the fast levers turned off (GOINFER_CUDA_FAST_PREFILL=0 or
// --exact-prefill, selectFastPrefill): every one of its passes runs the exact kernels.
func (r *cudaResident) g32Exact() bool { return r.actG32 && !r.fastG32 }

// g32LeversOff reports whether a per-32 model's passes keep off the levers the other models take: one with the levers
// turned off (g32Exact), and a recurrent one, whose resumed prompt must equal a cold one while gemm_g32_mma serves only passes of
// gemmMMAMinRows rows and up.
func (r *cudaResident) g32LeversOff() bool { return r.actG32 && (!r.fastG32 || r.recurrent()) }

// batchedHeadArgmax is tailAllArgmax's tail: ONE batched final norm, ONE batched head GEMV over all M rows, M argmax
// reductions, then a 4-bytes-per-row readback. The per-row tail issues the head as an M=1 GEMV per row, re-reading the
// head's weights M times with no amortization.
//
// Buffers are allocated lazily here because af/ai need r.dev's context current, which holds on the executor thread this
// runs on. They are sized to M and reused; a wider block releases the old ones and reallocates.
func (r *cudaResident) batchedHeadArgmax(xB, aqB, aScB, xFB Buffer, M int, out *[]int) error {
	defer r.onLine(mem.LineScratch)()
	r.growLogitsB(M)
	// ONE head GEMV for all M rows: the weights are read once instead of M times.
	if e := r.headGemv(xB, aqB, aScB, xFB, M); e != nil {
		return e
	}
	// The argmax is taken on the device (argmax_rows) and M ints come back, not M x vocab logits to the host
	// (docs/measurements/r14-drafter-argmax-2026-09-22.md).
	ids := make([]int, M)
	if e := r.argmaxRows(r.logitsB, r.logitsBIdx, M, ids); e != nil {
		return e
	}
	*out = ids
	return r.launchErr
}

// growLogitsB makes r.logitsB hold M rows of logits and r.logitsBIdx M ids, on the caller's memory line.
func (r *cudaResident) growLogitsB(M int) {
	if M > r.logitsBCap {
		// Release before growing: abandoning the old buffer to the device ledger would strand each shorter prompt's M x vocab
		// logits.
		if r.logitsBCap > 0 {
			r.dev.ReleaseBuf(r.logitsB)
			r.dev.ReleaseBuf(r.logitsBIdx)
		}
		r.logitsB = r.af(M * r.vocab)
		r.logitsBIdx = r.ai(M)
		r.logitsBCap = M
	}
}

// batchedHeadFull is prefillCore's batched head for tailAllLogits, where every row's FULL logits are needed
// (PrefillLastN, speculative verify, the multi-sequence StepBatch), unlike batchedHeadArgmax. It runs ONE batched
// norm+quant (bNormB) and ONE batched GEMV (bGemvB) over all M rows instead of M single-row calls, so the lm_head
// weights are read once; bGemvB's kernels are bit-identical to the per-row GEMVs by construction.
//
// Everything after the GEMV stays per row. A step row with an on-device draw goes through the unmodified
// stepDraw/gumbelPick kernels, which read r.logits, so that row's slice is copied there first (gpu.CopyDevice). Every
// other row is downloaded to the pinned host buffer (r.logitsPinned/r.logitsHost) one at a time. The rows it returns are
// raw head output: prefillCore applies the softcap and logit scale to every logits row after the job. Rows before from (a
// ragged step's prefill chunk, raggedChunk.headFrom) are not headed and come back nil.
func (r *cudaResident) batchedHeadFull(xB, aqB, aScB, xFB Buffer, M int, rows []stepRow, from int) (outs [][]float32, ids []int, err error) {
	n := M - from
	if n <= 0 {
		return make([][]float32, M), nil, nil // a step of a non-final chunk alone: no row is read
	}
	defer r.onLine(mem.LineScratch)()
	if n > r.logitsBCap { // sized by the headed rows, so a chunk's unread rows hold no logits
		if r.logitsBCap > 0 {
			r.dev.ReleaseBuf(r.logitsB)
			r.dev.ReleaseBuf(r.logitsBIdx)
		}
		r.logitsB = r.af(n * r.vocab)
		r.logitsBIdx = r.ai(n)
		r.logitsBCap = n
	}
	if e := r.headGemv(xB.At(from*r.hidden*4), aqB, aScB, xFB, n); e != nil {
		return nil, nil, e
	}
	r.headRows += n
	outs = make([][]float32, M)
	for m := from; m < M; m++ {
		row := r.logitsB.At((m - from) * r.vocab * 4)
		if rows != nil && rows[m].draw != nil {
			// stepDraw/gumbelPick read r.logits, not a caller-supplied buffer — copy this row's
			// slice into it rather than changing kernels the per-row path already proved correct.
			if e := gpu.CopyDevice(r.logits, row, r.vocab*4); e != nil {
				return nil, nil, e
			}
			if ids == nil {
				ids = make([]int, M)
			}
			id, e := r.stepDraw(rows[m].draw)
			if e != nil {
				return nil, nil, e
			}
			ids[m] = id
			continue
		}
		if e := r.stream.Sync(); e != nil {
			return nil, nil, e
		}
		if e := gpu.ReadToHost(row, r.logitsPinned); e != nil {
			return nil, nil, e
		}
		outs[m] = slices.Clone(r.logitsHost)
	}
	return outs, ids, r.launchErr
}

// headGemv is the batched heads' final norm and LM head over n rows of xB into logitsB: the norm and int8 quantization over all
// rows, exactly as the layer loop norms its input, then bGemvB; under W16A32 the rows copied into xFB and normed there in f32, then
// bGemmF, each row headLogits' normInto and gemvF.
func (r *cudaResident) headGemv(xB, aqB, aScB, xFB Buffer, n int) error {
	if r.w16 {
		if e := r.copyF32(xB, xFB, n*r.hidden); e != nil {
			return e
		}
		if e := r.bNormF32B(xFB, r.finalNorm, r.hidden, n); e != nil {
			return e
		}
		return r.bGemmF(r.lmW, xFB, ArgNull(), r.logitsB, n, 0)
	}
	if e := r.bNormB(xB, r.finalNorm, r.hidden, aqB, aScB, n); e != nil {
		return e
	}
	return r.bGemvB(r.lmW, aqB, aScB, ArgNull(), r.logitsB, n, 0)
}

// attnTempRows returns rope_kv_batched's per-row query-scale table for rows at positions [startPos, startPos+M): each
// entry is launchToken's float64 expression rounded once to float32, so a batched row's Q matches decode bit for bit. A
// family without an attention temperature gets a NULL argument, which the kernel reads as scale 1. The table is rebuilt
// only when (startPos, M) changes, so every layer of one prefill shares one upload.
func (r *cudaResident) attnTempRows(startPos, M int) (gpu.KernelArg, error) {
	defer r.onLine(mem.LineScratch)()
	if r.attnTempBeta == 0 {
		return ArgNull(), nil
	}
	if M > r.qTempRowsCap {
		if r.qTempRowsCap > 0 {
			r.dev.ReleaseBuf(r.qTempRowsB)
		}
		r.qTempRowsB, r.qTempRowsCap, r.qTempRowsKey = r.af(M), M, [2]int{-1, -1}
	}
	if key := [2]int{startPos, M}; key != r.qTempRowsKey {
		rows := make([]float32, M)
		batchplan.FillAttnTempRows(rows, startPos, r.attnTempBeta, r.attnTempOrigMaxPos)
		if e := gpu.Upload(r.qTempRowsB, rows); e != nil {
			return ArgNull(), e
		}
		r.qTempRowsKey = key
	}
	return Arg(r.qTempRowsB), nil
}

// bNormB dispatches the batched pre-GEMV norm+quant for M rows — layernorm_quant_batched
// (Cohere's bias-free mean-centered LayerNorm) when r.layerNorm, else the default rmsnorm_quant_batched —
// mirroring r.norm's decode-path dispatch.
func (r *cudaResident) bNormB(x, w Buffer, N int, qOut, sOut Buffer, M int) error {
	if r.layerNorm {
		return r.bLayerNormQuantB(x, w, N, M, qOut, sOut)
	}
	return r.bRmsB(x, w, N, qOut, sOut, M)
}

func (r *cudaResident) bLayerNormQuantB(x, w Buffer, N, M int, qOut, sOut Buffer) error {
	return r.bLayerNormQuantBiasB(x, w, Buffer{}, N, M, qOut, sOut)
}

func (r *cudaResident) bLayerNormQuantBiasB(x, w, b Buffer, N, M int, qOut, sOut Buffer) error {
	bias := b
	if bias == (Buffer{}) {
		bias = r.zeroBias
	}
	if r.bLN != (Pipeline{}) && bias != (Buffer{}) {
		return r.launch(r.bLN, LaunchConfig{GridX: uint32(M), GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1, SharedMemBytes: uint32((256 + N) * 4)},
			Arg(x), Arg(w), Arg(bias), gpu.ArgValue(int32(N)), gpu.ArgValue(r.eps), Arg(qOut), Arg(sOut))
	}
	// Fallback: loop M rows with r.fLN (layernorm_quant from glue.ptx)
	for m := range M {
		xm := x.At(m * N * 4)
		qm := qOut.At(m * N) // N bytes per row (N/4 int32 words)
		sm := sOut.At(m * 4) // 4 bytes per float32 scale
		if e := r.launch(r.fLN, onecfg(256, (N+256)*4),
			Arg(xm), Arg(w), gpu.ArgValue(int32(N)), gpu.ArgValue(r.eps), Arg(qm), Arg(sm)); e != nil {
			return e
		}
	}
	return nil
}

// bRmsB launches rmsnorm_quant_batched over M rows (shared = [blockDim]+[hidden]).
func (r *cudaResident) bRmsB(x, w Buffer, N int, qOut, sOut Buffer, M int) error {
	return r.launch(r.bRms, LaunchConfig{GridX: uint32(M), GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1,
		SharedMemBytes: uint32((256 + N) * 4)},
		Arg(x), Arg(w), gpu.ArgValue(int32(N)), gpu.ArgValue(r.eps), gpu.ArgValue(r.addOneArg()),
		Arg(qOut), Arg(sOut))
}

// bNormPostF32B is the batched counterpart of normPostF32: bNormF32B at postEps.
func (r *cudaResident) bNormPostF32B(x, w Buffer, H, M int) error {
	return r.bNormF32EpsB(x, w, H, M, r.postEps)
}

// bNormF32B is the batched counterpart of normF32: a plain in-place f32 RMSNorm of an [M, H] matrix, one block per row
// (grid.y = m), blockDim 256 to match the decode reduction tree. No-op on an empty weight buffer.
func (r *cudaResident) bNormF32B(x, w Buffer, H, M int) error {
	return r.bNormF32EpsB(x, w, H, M, r.eps)
}

func (r *cudaResident) bNormF32EpsB(x, w Buffer, H, M int, eps float32) error {
	if w.Len() == 0 {
		return nil
	}
	return r.launch(r.bNormF32, LaunchConfig{GridX: 1, GridY: uint32(M), GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1, SharedMemBytes: 256 * 4},
		Arg(x), Arg(w), gpu.ArgValue(int32(H)), gpu.ArgValue(eps), gpu.ArgValue(r.addOneArg()), gpu.ArgValue(int32(M)))
}

// The fused attention kernel's launch geometry (package launchgeom has the contracts).
const (
	attnFusedBM      = launchgeom.AttnFusedBM
	attnFusedThreads = launchgeom.AttnFusedThreads
	attnFusedKPAD    = launchgeom.AttnFusedKPAD
	attnFusedMinRows = launchgeom.AttnFusedMinRows
)

// fastPrefillFloor is the prompt length below which neither fast lever engages. It sits at a depth that was actually
// measured: L2 is slower than the exact path at K=128 and wins from K=512, and the fidelity gate passes at K>=512 and
// fails at K=256 for the two levers combined. Moving it DOWN requires a passing fidelity-gate cell at the new depth, not
// an argument that the curve looks smooth (docs/code-notes/cuda.md#fastPrefillFloor,
// docs/measurements/prefill-l2l3-phase3-2026-09-05.md).
const fastPrefillFloor = resident.CUDAFastPrefillFloor

// fastPrefillFloorFor returns the floor, allowing an experiment to move it. Set
// GOINFER_CUDA_FAST_PREFILL_FLOOR to override; 0 disables the floor entirely (both levers engage
// at any length), which is how the sub-floor cells are measured at all.
func fastPrefillFloorFor(v string) int {
	if v != "" {
		if n, err := strconv.Atoi(v); err == nil && n >= 0 {
			return n
		}
	}
	return fastPrefillFloor
}

// aboveFastPrefillFloor reports whether THIS PROMPT is long enough for the fast levers. It reads
// passPromptLen (the whole prompt) rather than M (this chunk) — see the field's note.
func (r *cudaResident) aboveFastPrefillFloor() bool {
	return r.passPromptLen >= fastPrefillFloorFor(r.knobValue("GOINFER_CUDA_FAST_PREFILL_FLOOR"))
}

// FastPrefillFloor is ResidentCaps' FastPrefillFloor (decoder.ResidentCaps): the prompt length from which this resident's batched prefill runs the fast (non-exact) kernels, 0 when it never does (both levers
// off, or neither kernel module loaded, in which case every selection site falls back to the exact path). GOINFER_CUDA_FAST_PREFILL_FLOOR=0 means "fast at any length", reported as 1: 0 is
// the record's "never". The decoder uses it to decline reuse of a short prefix whose rows an exact-kernel request computed (decoder.declineShortLeadReuse).
func (r *cudaResident) FastPrefillFloor() int {
	if r.actG32 {
		// choosePassKernels keeps every per-32 pass on the exact kernels unless a per-32 lever is on, and those take an ordinary
		// prompt's prefill at every length: fast from the first token.
		attn := r.g32Attn && (r.bAttnFused64 != (Pipeline{}) || r.bAttnFused96 != (Pipeline{}) || r.bAttnFused128 != (Pipeline{}) || r.attnFused256Bound())
		if attn || r.q4kTC && (r.bQ4KTC64 != (Pipeline{}) || r.bW8TC64 != (Pipeline{})) {
			return 1
		}
	}
	if r.g32Exact() {
		return 0 // choosePassKernels keeps every other pass of a per-32 model with the levers off on the exact kernels
	}
	attn := r.fastAttn && (r.bAttnFused64 != (Pipeline{}) || r.bAttnFused96 != (Pipeline{}) || r.bAttnFused128 != (Pipeline{}) || r.attnFused256Bound())
	gemm := r.fastGemm && (r.bGemmMMA != (Pipeline{}) || r.bGemmTC64 != (Pipeline{}) || r.fBF16TC != (Pipeline{}) || r.gemmG32MMALoaded())
	if !attn && !gemm {
		return 0
	}
	return max(1, fastPrefillFloorFor(r.knobValue("GOINFER_CUDA_FAST_PREFILL_FLOOR")))
}

// attnFusedShmem is the dynamic shared memory attn_fused needs: Ksh[BN][hd+KPAD] plus Vtsh[hd][BN+KPAD], in halves. It
// is constant in K, unlike the exact path's (maxNWin+128)*4 scratch, so a layer it serves is not held to
// singleBlockAttnShmemLimit's span bound (checkPrefillShmem).
//
// hd 256 runs 32-key tiles (attn_fused_sk_hd256 and attn_fused_hd256): ~37 KB, inside the default limit.
func attnFusedShmem(hd int) uint32 {
	bn := attnFusedBM
	if hd == 256 {
		bn = attnFusedHD256BN
	}
	return uint32(2 * (bn*(hd+attnFusedKPAD) + hd*(bn+attnFusedKPAD)))
}

// attnFusedHD256BN is the key tile of both head-dim-256 kernels.
const attnFusedHD256BN = launchgeom.AttnFusedHD256BN

// The split-key hd256 attention (attn_fused_sk.cu): a pass of at most attnSKMaxRows rows splits each tile's keys up to attnSKMaxSplits
// ways, at least attnSKMinKeys keys a split, its partials held in a scratch of attnSKRowSplits rows x splits; a wider pass already fills
// the device with (head, tile) blocks and runs one split, normalised in place. Measured on a 16 GB sm_120 card at 24 heads x hd 256 over
// an int8 cache (TestAttnFusedSK_matchesFusedAndIsFaster): 8 splits are the fastest of 2, 4 and 8 at 48 and 256 rows from 2k to 45k keys.
const (
	attnSKMaxRows   = launchgeom.AttnSKMaxRows
	attnSKMaxSplits = launchgeom.AttnSKMaxSplits
	attnSKMinKeys   = launchgeom.AttnSKMinKeys
	attnSKRowSplits = launchgeom.AttnSKRowSplits
)

// attnSKLoaded reports whether the split-key hd256 attention serves this model: its kernels loaded (while planning, as a build whose
// modules load under fastAttn) and a layer that attends at hd 256.
func (r *cudaResident) attnSKLoaded() bool {
	if !(r.attnSKBound() || r.planning && r.fastAttn) {
		return false
	}
	for l := range r.layers {
		if r.layers[l].hd == 256 && !r.layers[l].noKV() {
			return true
		}
	}
	return false
}

// attnSKScratchRows is the rows x splits a pass of M rows holds partials for: 0 (no scratch) when it runs one split.
func (r *cudaResident) attnSKScratchRows(M int) int {
	if M <= 0 || M > attnSKMaxRows || !r.attnSKLoaded() {
		return 0
	}
	return min(M*attnSKMaxSplits, attnSKRowSplits)
}

// attnSKBound reports whether the split-key hd256 attention's two kernels loaded. They serve head dim 256 wherever they did, and
// attn_fused_hd256 (useAttnFused256) only where they did not.
func (r *cudaResident) attnSKBound() bool {
	return r.bAttnSK256 != (Pipeline{}) && r.bAttnSKCombine != (Pipeline{})
}

// attnFused256Bound reports whether a fused attention is loaded for head dim 256: the split-key kernels, or attn_fused_hd256 on a
// cache it serves.
func (r *cudaResident) attnFused256Bound() bool {
	return r.attnSKBound() || r.bAttnFused256 != (Pipeline{}) && !r.kvI8
}

// attnFusedFor returns the fused pipeline serving this head dim, or the zero Pipeline. hd 64, 96 and 128 are the three
// instantiations attn_fused.cu emits, and hd 256 has its own kernels (attnFused256Bound); any other hd, or a build where the module did not load, is served by attn_batched,
// which handles every shape, so there is no special case to write.
func (r *cudaResident) attnFusedFor(hd int) (Pipeline, uint32) {
	switch hd {
	case 64:
		return r.bAttnFused64, attnFusedShmem(64)
	case 96:
		return r.bAttnFused96, attnFusedShmem(96)
	case 128:
		return r.bAttnFused128, attnFusedShmem(128)
	case 256:
		if r.attnSKBound() {
			return r.bAttnSK256, attnFusedShmem(256)
		}
		if r.attnFused256Bound() {
			return r.bAttnFused256, attnFusedShmem(256)
		}
	}
	return Pipeline{}, 0
}

// useAttnFused is the ONE place the L2 kernel is chosen, so the fallback cannot drift between call sites. Every "no"
// means attn_batched, the exact path, bit-identical to decode and what spec-decode verify and the parity gates run. That
// is a guarantee only because forceExactKernels (set by prefillCore) makes it an unconditional "no" for any tail but
// tailLastLogits, independent of M/K/position; the M/floor gates alone (attnFusedMinRows, aboveFastPrefillFloor) could
// be met by verify's own M by coincidence of constants.
//
// It returns only the shared-memory size, NOT the pipeline: the launch site names r.bAttnFused64 / r.bAttnFused96 / r.bAttnFused128
// explicitly. Handing back a Pipeline in a local variable would hide WHICH kernel runs from every static reader,
// including TestPipelineLint_boundKernelsAreLaunched, which flags a field bound at every model load and launched by
// nothing.
func (r *cudaResident) useAttnFused(hd, M int) (uint32, bool) {
	if hd == 256 && !r.attnSKBound() {
		return r.useAttnFused256(M)
	}
	if hd == 256 && !r.fastAttn256 {
		return 0, false
	}
	// A per-32 load's pass may take it under GOINFER_CUDA_G32_FAST_ATTN (g32AttnPass): at every prompt length, so a prompt's rows
	// are never split between the two classes, as gemm_q4k_tc80's are not.
	if r.forceExactKernels && !r.g32AttnPass || !r.fastAttn || r.attnCap != 0 || M < r.attnFusedRowFloor() ||
		!r.aboveFastPrefillFloor() && !r.g32AttnPass {
		return 0, false
	}
	p, sh := r.attnFusedFor(hd)
	if p == (Pipeline{}) {
		return 0, false
	}
	return sh, true
}

// attnFusedRowFloor is the fewest rows a pass takes the fused attention at: attnFusedMinRows (a shorter pass does not fill a
// 64-row query tile), except on a Gated-DeltaNet model whose attention layers have no sliding window, where it is one. Without a
// window a row's fused result depends only on its own keys and the key tiles counted from position 0, not on the pass it lands in,
// so taking every row keeps it row-free, as gemm_w4a8_tc80 is (gemmRowFree): a recurrent prompt continued from a snapshot must
// equal the same prompt prefilled cold, and a tail pass under the floor would otherwise give its rows the exact kernel.
func (r *cudaResident) attnFusedRowFloor() int {
	if r.dnet == nil {
		return attnFusedMinRows
	}
	for l := range r.layers {
		if r.layers[l].window > 0 {
			return attnFusedMinRows
		}
	}
	return 1
}

// attnFused256Threads is attn_fused_hd256's block: 8 warps, 4 query strips of 16 rows times 2 halves of the head.
const attnFused256Threads = 256

// attnFused256Shmem is attn_fused_hd256's dynamic shared memory: Ksh[32][256+KPAD] plus Vtsh[256][32+KPAD], in halves.
const attnFused256Shmem = 2 * (attnFusedHD256BN*(256+attnFusedKPAD) + 256*(attnFusedHD256BN+attnFusedKPAD))

// useAttnFused256 is useAttnFused's rule for attn_fused_hd256, which serves head dim 256 where the split-key kernels did not load
// (attnSKBound). It is on wherever L2 is (fastAttn256, set with fastAttn by
// selectFastPrefill, so GOINFER_CUDA_FAST_PREFILL=0 or =gemm and Options.ExactPrefill turn it off). attn256Pass replaces
// forceExactKernels: it holds the same tail and model classes except two. A recurrent model's attention may take it (its
// GEMMs stay exact), and so may a prompt past the row-batched attention's bound (prefillPastBoundExact keeps the GEMM exact
// there, not the attention). The 64-row tile and the M and prompt floors are the other head dims'. An int8 cache keeps the
// exact attention: the _kv8 build of the kernel has no fidelity reading.
func (r *cudaResident) useAttnFused256(M int) (uint32, bool) {
	if !r.attn256Pass || r.kvI8 || r.bAttnFused256 == (Pipeline{}) || r.attnCap != 0 || M < attnFusedMinRows || !r.aboveFastPrefillFloor() {
		return 0, false
	}
	return attnFused256Shmem, true
}

// gemmMMAMinRows: tensor cores lose below a warp's worth of rows, so M<16 takes the exact path. 16 is two
// m8n8k16 M-tiles. The kernel's tile geometry is launchgeom's GemmMMA*.
const gemmMMAMinRows = 16

// gemvTileMinRows: below a token tile of rows gemv_w4a8_tile computes mostly padding, and a narrower exact kernel serves.
const gemvTileMinRows = launchgeom.GemvTileTokens

// gemmW4ExactMinRows is the fewest rows a pass gives gemm_w4a8_exact: under it the 16-row tile is mostly empty, and gemv_w4a8_rn,
// which it equals bit for bit, is faster. Measurements: docs/code-notes/cuda.md#gemmW4ExactMinRows.
const gemmW4ExactMinRows = 6

// useGemmMMA is the ONE place the L3 kernel is chosen. Every "no" means the exact path (gemv_w4a8_tile, gemm_w4a8_exact or
// gemv_w4a8_rn), bit-identical to the M=1 decode GEMV and what the parity gates run. forceExactKernels makes that unconditional
// for any prefillCore tail but tailLastLogits (speculative verify's own M could otherwise cross the shape gates by coincidence).
//
// The K constraint is not defensive padding: the kernel contracts 32 elements per group scale and 8 per packed weight
// word, so a K that is not a multiple of 32 would misalign the group-scale fold. The exact path serves such a shape
// correctly.
//
// gemm_w4a8_tc80 (sm_80+) has no M floor: it tiles down to one row, and taking every row of a fast pass keeps a row's result
// independent of the pass it lands in (gemmRowFree), which a recurrent prompt continued from a snapshot relies on.
func (r *cudaResident) useGemmMMA(kind string, K, M int) bool {
	tc := r.bGemmTC64 != (Pipeline{})
	return !r.forceExactKernels && r.fastGemm && kind == "int4" && (tc || M >= gemmMMAMinRows && r.bGemmMMA != (Pipeline{})) &&
		r.aboveFastPrefillFloor() && K%32 == 0
}

// bGemvB launches the batched GEMV for a projection. int4 uses gemm_w4a8_mma when useGemmMMA selects it, else the exact path:
// gemv_w4a8_tile from gemvTileMinRows rows, gemm_w4a8_exact from gemmW4ExactMinRows, else the register-blocked gemv_w4a8_rn (RN
// rows per warp). All three are bit-identical to the M=1 GEMV: each row keeps its own accumulator across all K, folded in the same
// order. int8 uses gemm_w8a8_mma from gemmMMAMinRows rows, else gemv_w8a8_batched, both bit-identical to gemv_w8a8_fwd by
// construction (exact int32 accumulation, so tiling M changes no element).
func (r *cudaResident) bGemvB(wt cudaWQ, a, as Buffer, bias KernelArg, dst Buffer, M int, accum int32) error {
	if c := r.stepChunk; c.split && c.rows > 0 {
		// A ragged step's prefill chunk, rows [0, c.rows): the launch its own pass makes, in its class; the step's other rows
		// follow on the exact kernels. Rows are K activation bytes, one scale and N outputs apart (bQuant's and the GEMVs' layout).
		exact := r.forceExactKernels
		r.forceExactKernels = c.exact
		e := r.bGemvRows(wt, a, as, bias, dst, c.rows, accum)
		r.forceExactKernels = exact
		if e != nil || c.rows == M {
			return e
		}
		return r.bGemvRows(wt, a.At(c.rows*wt.K), as.At(c.rows*r.actScaleLen(wt.K)*4), bias, dst.At(c.rows*wt.N*4), M-c.rows, accum)
	}
	return r.bGemvRows(wt, a, as, bias, dst, M, accum)
}

// bGemvRows is bGemvB's launch over M rows in the class forceExactKernels and the pass allow.
func (r *cudaResident) bGemvRows(wt cudaWQ, a, as Buffer, bias KernelArg, dst Buffer, M int, accum int32) error {
	if r.actG32 {
		return r.bGemvRowsG32(wt, a, as, bias, dst, M, accum)
	}
	switch wt.kind {
	case "int4":
		if r.useGemmMMA(wt.kind, wt.K, M) && r.bGemmTC64 != (Pipeline{}) {
			// L3 on sm_80+: gemm_w4a8_tc80 at the token tile this pass's width takes (launchgeom.GemmTC80Tile).
			bm := launchgeom.GemmTC80Tile(M)
			gx, gy := launchgeom.GemmTC80Grid(wt.N, M, bm)
			cfg := LaunchConfig{GridX: gx, GridY: gy, GridZ: 1, BlockX: launchgeom.GemmTC80Threads, BlockY: 1, BlockZ: 1}
			args := []KernelArg{Arg(wt.W), Arg(a), Arg(wt.ws16), Arg(as), bias,
				gpu.ArgValue(int32(wt.N)), gpu.ArgValue(int32(wt.K / 8)), gpu.ArgValue(int32(wt.K / 32)),
				gpu.ArgValue(int32(M)), Arg(dst), gpu.ArgValue(accum)}
			r.fastGemmLaunches++
			switch bm {
			case 16:
				return r.launch(r.bGemmTC16, cfg, args...)
			case 32:
				return r.launch(r.bGemmTC32, cfg, args...)
			case 48:
				return r.launch(r.bGemmTC48, cfg, args...)
			}
			return r.launch(r.bGemmTC64, cfg, args...)
		}
		if r.useGemmMMA(wt.kind, wt.K, M) {
			// L3: block tile 64(M) x 64(N), 4 warps, activation panel staged in shared.
			gx, gy := launchgeom.GemmMMAGrid(wt.N, M)
			cfg := LaunchConfig{GridX: gx, GridY: gy, GridZ: 1,
				BlockX: launchgeom.GemmMMAThreads, BlockY: 1, BlockZ: 1, SharedMemBytes: launchgeom.GemmMMAShmem()}
			r.fastGemmLaunches++
			return r.launch(r.bGemmMMA, cfg, Arg(wt.W), Arg(a), Arg(wt.ws16), Arg(as), bias,
				gpu.ArgValue(int32(wt.N)), gpu.ArgValue(int32(wt.K/8)), gpu.ArgValue(int32(wt.K/32)),
				gpu.ArgValue(int32(M)), Arg(dst), gpu.ArgValue(accum))
		}
		if M >= gemvTileMinRows && r.bGemvTile != (Pipeline{}) {
			// The exact path, tiled: bit-identical to gemv_w4a8_rn, so the exact class, forceExactKernels included, takes it.
			gx, gy := launchgeom.GemvTileGrid(wt.N, M)
			cfg := LaunchConfig{GridX: gx, GridY: gy, GridZ: 1, BlockX: launchgeom.GemvTileWarps * 32, BlockY: 1, BlockZ: 1}
			return r.launch(r.bGemvTile, cfg, Arg(wt.W), Arg(a), Arg(wt.ws16), Arg(as), bias,
				gpu.ArgValue(int32(wt.N)), gpu.ArgValue(int32(wt.K/8)), gpu.ArgValue(int32(wt.K/32)),
				gpu.ArgValue(int32(M)), Arg(dst), gpu.ArgValue(accum))
		}
		if M >= gemmW4ExactMinRows && wt.K%32 == 0 && r.bW4Exact != (Pipeline{}) {
			// Bit-identical to bRN, so every pass may take it, forceExactKernels or not.
			gx, gy := launchgeom.GemmW4ExactGrid(wt.N, M)
			cfg := LaunchConfig{GridX: gx, GridY: gy, GridZ: 1, BlockX: launchgeom.GemmW4ExactThreads, BlockY: 1, BlockZ: 1, SharedMemBytes: launchgeom.GemmW4ExactShmem()}
			r.exactGemmLaunches++
			return r.launch(r.bW4Exact, cfg, Arg(wt.W), Arg(a), Arg(wt.ws16), Arg(as), bias,
				gpu.ArgValue(int32(wt.N)), gpu.ArgValue(int32(wt.K/8)), gpu.ArgValue(int32(wt.K/32)),
				gpu.ArgValue(int32(M)), Arg(dst), gpu.ArgValue(accum))
		}
		cfg := LaunchConfig{GridX: uint32(launchgeom.GemvRNGridX(wt.N)), GridY: 1, GridZ: 1, BlockX: launchgeom.GemvRNThreads, BlockY: 1, BlockZ: 1}
		return r.launch(r.bRN, cfg, Arg(wt.W), Arg(a), Arg(wt.ws16), Arg(as), bias,
			gpu.ArgValue(int32(wt.N)), gpu.ArgValue(int32(wt.K/8)), gpu.ArgValue(int32(wt.K/32)),
			gpu.ArgValue(int32(M)), Arg(dst), gpu.ArgValue(accum))
	case "int8":
		if M >= gemmMMAMinRows && wt.K%32 == 0 && r.bW8Gemm != (Pipeline{}) {
			// Bit-identical to bW8, so every pass may take it, forceExactKernels or not.
			gx, gy := launchgeom.GemmW8Grid(wt.N, M)
			cfg := LaunchConfig{GridX: gx, GridY: gy, GridZ: 1, BlockX: launchgeom.GemmW8Threads, BlockY: 1, BlockZ: 1, SharedMemBytes: launchgeom.GemmW8Shmem()}
			r.exactGemmLaunches++
			return r.launch(r.bW8Gemm, cfg, Arg(wt.W), Arg(a), Arg(wt.ws), Arg(as), bias,
				gpu.ArgValue(int32(wt.N)), gpu.ArgValue(int32(wt.K/4)), gpu.ArgValue(int32(M)),
				Arg(dst), gpu.ArgValue(accum))
		}
		// Batched W8A8: one warp per output row (8 warps per block), the layout of doG's int8 GEMV (wt.ws = per-row f32 scale,
		// K/4 int words).
		cfg := LaunchConfig{GridX: uint32((wt.N + 7) / 8), GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1}
		return r.launch(r.bW8, cfg, Arg(wt.W), Arg(a), Arg(wt.ws), Arg(as), bias,
			gpu.ArgValue(int32(wt.N)), gpu.ArgValue(int32(wt.K/4)), gpu.ArgValue(int32(M)),
			Arg(dst), gpu.ArgValue(accum))
	default:
		return fmt.Errorf("cuda prefill: batched GEMV is int4/int8-only, got %q", wt.kind)
	}
}

// q4kRowsShape is the gemv_q4k_g32_rows tile shape a pass of M rows takes, its output rows a warp, and its grid. Up to 8 rows,
// a speculative verify's widths: two rows a warp with the next pass's weights prefetched, in 4-row tiles to 4 and 8-row tiles
// to 8. Above 8: four rows a warp in 16-row tiles. TestPrefillG32_q4kShapesSpeed times the shapes. Every shape's arithmetic is
// decode's. The shapes load with the rest of the per-32 set (bindPrefillG32), all or none, so each is bound whenever this runs.
//
// To 4 rows, on a weight of at least r.ppMin (N·K, ppMinWeights unless GOINFER_CUDA_Q4K_PP_MIN_WEIGHTS sets it) and when the SM count is known, the persistent shape pp_r2m4 takes over
// from pf_r2m4, and grid is its block count: whole waves of ppBlocksPerSM a SM. grid 0 is the usual grid, N at 8·rows a block.
func (r *cudaResident) q4kRowsShape(M, N, K int) (pl Pipeline, rows, grid int) {
	switch {
	case M <= 4 && N*K >= r.ppMin && r.smCount > 0:
		return r.bQ4KRowsPP4, 2, ppBlocksPerSM * r.smCount
	case M <= 4:
		return r.bQ4KRowsPF4, 2, 0
	case M <= 8:
		return r.bQ4KRowsPF8, 2, 0
	default:
		return r.bQ4KRowsR4M16, 4, 0
	}
}

// ppBlocksPerSM is pp_r2m4's blocks a SM: two 256-thread blocks of its ~128 registers fill a 64K-register SM. The grid is one
// whole wave: a grid that isn't whole waves leaves a partial wave at the end, and one too large for a smaller SM only queues.
const ppBlocksPerSM = 2

// ppMinWeights is the smallest weight (N·K) the persistent shape takes. Its grid is a fixed wave, so it pays only when each warp
// walks many units: on a smaller weight pf_r2m4's grid of one block per 16 rows does better (TestPrefillG32_q4kShapesSpeed).
const ppMinWeights = 1 << 26

// ppMinWeightsFor is the persistent shape's weight floor for the GOINFER_CUDA_Q4K_PP_MIN_WEIGHTS value v: a whole number of weights, 0 for
// every 1 to 4 row pass, and ppMinWeights when v is unset or not a whole number. The floor was measured one kernel at a time;
// inside a model's verify pass the persistent shape can lead on smaller weights too.
func ppMinWeightsFor(v string) int {
	if v != "" {
		if n, err := strconv.Atoi(v); err == nil && n >= 0 {
			return n
		}
	}
	return ppMinWeights
}

// useGemmG32MMA reports whether a per-32 K-quant GEMV takes the sm_75 s8 tensor-core MMA kernel (gemm_g32_mma.cu): the
// pass and shape are eligible (gemmG32MMAEligible) and the kind's pipeline loaded. Every "no" is the exact rows GEMV.
func (r *cudaResident) useGemmG32MMA(kind string, K, M int) bool {
	return r.gemmG32MMAEligible(kind, K, M) && r.gemmG32MMAPipeline(kind) != (Pipeline{})
}

// gemmG32MMAEligible is useGemmG32MMA's rule without the pipeline handle, which a test cannot forge without a device:
// the pass is not forced exact, L3 is selected, M reaches the MMA row floor, the prompt reaches the fast-prefill floor,
// K is whole super-blocks and the kind is one gemm_g32_mma.cu emits.
func (r *cudaResident) gemmG32MMAEligible(kind string, K, M int) bool {
	if r.forceExactKernels || !r.fastGemm || M < gemmMMAMinRows || !r.aboveFastPrefillFloor() || K%256 != 0 {
		return false
	}
	return kind == "q4k" || kind == "q5k" || kind == "q6k"
}

// gemmG32MMAPipeline returns the gemm_g32_mma pipeline for a weight kind, or the zero Pipeline when it did not load or the
// kind has none.
func (r *cudaResident) gemmG32MMAPipeline(kind string) Pipeline {
	switch kind {
	case "q4k":
		return r.bQ4KMMA
	case "q5k":
		return r.bQ5KMMA
	case "q6k":
		return r.bQ6KMMA
	}
	return Pipeline{}
}

// gemmG32MMALoaded reports whether any gemm_g32_mma pipeline loaded.
func (r *cudaResident) gemmG32MMALoaded() bool {
	return r.bQ4KMMA != (Pipeline{}) || r.bQ5KMMA != (Pipeline{}) || r.bQ6KMMA != (Pipeline{})
}

// gemmG32ExactMinRows is the fewest rows a pass gives gemm_g32_exact.cu. Its tile is 32 rows at full cost, so a narrower pass runs
// the rows GEMV sooner. Measurements: docs/code-notes/cuda.md#gemmG32ExactMinRows.
const gemmG32ExactMinRows = 16

// gemmW8G32MinRows is gemmG32ExactMinRows for int8 weights, on gemm_w8a8_g32_exact, whose narrower tile pays from fewer rows.
const gemmW8G32MinRows = 4

// bGemvRowsG32 is bGemvRows under per-32 activations: gemm_g32_mma.cu's tensor-core MMA when useGemmG32MMA selects it, else, from
// gemmG32ExactMinRows rows (gemmW8G32MinRows for int8), gemm_g32_exact.cu's, else prefill_g32.cu's rows GEMV. The last two give
// the same bits, the kind's decode kernel's. a and as hold M activation rows of K/4 ints and actScaleLen(K) floats.
func (r *cudaResident) bGemvRowsG32(wt cudaWQ, a, as Buffer, bias KernelArg, dst Buffer, M int, accum int32) error {
	nSB, n, m := gpu.ArgValue(int32(wt.K/256)), gpu.ArgValue(int32(wt.N)), gpu.ArgValue(int32(M))
	// GOINFER_CUDA_Q4K_TC names gemm_q4k_tc80 for Q4_K, so it wins over the opt-in's kernel where both are on.
	if tc := wt.kind == "q4k" && r.q4kTCPass && r.bQ4KTC64 != (Pipeline{}); !tc && r.useGemmG32MMA(wt.kind, wt.K, M) {
		gx, gy := launchgeom.GemmG32MMAGrid(wt.N, M)
		mcfg := LaunchConfig{GridX: gx, GridY: gy, GridZ: 1,
			BlockX: launchgeom.GemmG32MMAThreads, BlockY: 1, BlockZ: 1, SharedMemBytes: launchgeom.GemmG32MMAShmem(wt.kind)}
		args := []KernelArg{Arg(wt.W), Arg(a), Arg(as), bias, n, nSB, m, Arg(dst), gpu.ArgValue(accum)}
		r.fastGemmLaunches++
		switch wt.kind {
		case "q4k":
			return r.launch(r.bQ4KMMA, mcfg, args...)
		case "q5k":
			return r.launch(r.bQ5KMMA, mcfg, args...)
		case "q6k":
			return r.launch(r.bQ6KMMA, mcfg, args...)
		}
	}
	if M >= gemmG32ExactMinRows && wt.kind != "int8" && r.bQ4KExact != (Pipeline{}) {
		gx, gy := launchgeom.GemmG32ExactGrid(wt.N, M)
		xcfg := LaunchConfig{GridX: gx, GridY: gy, GridZ: 1,
			BlockX: launchgeom.GemmG32ExactThreads, BlockY: 1, BlockZ: 1, SharedMemBytes: launchgeom.GemmG32ExactShmem()}
		args := []KernelArg{Arg(wt.W), Arg(a), Arg(as), bias, n, nSB, m, Arg(dst), gpu.ArgValue(accum)}
		r.exactGemmLaunches++
		switch wt.kind {
		case "q4k":
			return r.launch(r.bQ4KExact, xcfg, args...)
		case "q5k":
			return r.launch(r.bQ5KExact, xcfg, args...)
		case "q6k":
			return r.launch(r.bQ6KExact, xcfg, args...)
		}
	}
	if M >= gemmW8G32MinRows && wt.kind == "int8" && wt.K%64 == 0 && r.bW8G32Exact != (Pipeline{}) {
		gx, gy := launchgeom.GemmW8G32Grid(wt.N, M)
		r.exactGemmLaunches++
		return r.launch(r.bW8G32Exact, LaunchConfig{GridX: gx, GridY: gy, GridZ: 1,
			BlockX: launchgeom.GemmW8G32Threads, BlockY: 1, BlockZ: 1, SharedMemBytes: launchgeom.GemmW8G32Shmem()},
			Arg(wt.W), Arg(a), Arg(wt.ws), Arg(as), bias, n, gpu.ArgValue(int32(wt.K/4)), m, Arg(dst), gpu.ArgValue(accum))
	}
	cfg := LaunchConfig{GridX: uint32(launchgeom.PrefillG32RowsGridX(wt.N)), GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1}
	switch wt.kind {
	case "q4k":
		if r.q4kTCPass && r.bQ4KTC64 != (Pipeline{}) {
			// The tensor-core GEMM (gemm_q4k_tc80), for every row of a pass that may take it: rounding-close to the rows GEMV,
			// not bit-identical, so only an ordinary prompt's prefill (choosePassKernels) and only on request.
			bm := 64
			switch {
			case M <= 16:
				bm = 16
			case M <= 32:
				bm = 32
			}
			r.q4kTCLaunches++
			tc := LaunchConfig{GridX: uint32((wt.N + 63) / 64), GridY: uint32((M + bm - 1) / bm), GridZ: 1, BlockX: 128, BlockY: 1, BlockZ: 1}
			args := []KernelArg{Arg(wt.W), Arg(a), Arg(as), bias, n, nSB, m, Arg(dst), gpu.ArgValue(accum)}
			// Each tile is launched by name, so TestPipelineLint_boundKernelsAreLaunched sees every bound one launched.
			switch bm {
			case 16:
				return r.launch(r.bQ4KTC16, tc, args...)
			case 32:
				return r.launch(r.bQ4KTC32, tc, args...)
			}
			return r.launch(r.bQ4KTC64, tc, args...)
		}
		pl, rows, grid := r.q4kRowsShape(M, wt.N, wt.K)
		cfg.GridX = uint32((wt.N + 8*rows - 1) / (8 * rows))
		if grid > 0 {
			cfg.GridX = uint32(grid)
		}
		args := []KernelArg{Arg(wt.W), Arg(a), Arg(as), bias, n, nSB, m, Arg(dst), gpu.ArgValue(accum)}
		// Each shape is launched by name, so TestPipelineLint_boundKernelsAreLaunched sees every bound one launched.
		switch pl {
		case r.bQ4KRowsPP4:
			return r.launch(r.bQ4KRowsPP4, cfg, args...)
		case r.bQ4KRowsPF4:
			return r.launch(r.bQ4KRowsPF4, cfg, args...)
		case r.bQ4KRowsPF8:
			return r.launch(r.bQ4KRowsPF8, cfg, args...)
		case r.bQ4KRowsR4M16:
			return r.launch(r.bQ4KRowsR4M16, cfg, args...)
		}
		return fmt.Errorf("cuda prefill: q4kRowsShape picked a pipeline that has no launch here")
	case "q5k":
		return r.launch(r.bQ5KRows, cfg, Arg(wt.W), Arg(a), Arg(as), bias, n, nSB, m, Arg(dst), gpu.ArgValue(accum))
	case "q6k":
		return r.launch(r.bQ6KRows, cfg, Arg(wt.W), Arg(a), Arg(as), bias, n, nSB, m, Arg(dst), gpu.ArgValue(accum))
	case "iq3s":
		if r.q4kTCPass && r.bIQ3STC64 != (Pipeline{}) {
			// gemm_iq3s_tc80: the IQ3_S blocks' tensor-core GEMM, under the same rule as the q4k one above.
			bm := 64
			switch {
			case M <= 16:
				bm = 16
			case M <= 32:
				bm = 32
			}
			r.iq3sTCLaunches++
			tc := LaunchConfig{GridX: uint32((wt.N + 63) / 64), GridY: uint32((M + bm - 1) / bm), GridZ: 1, BlockX: 128, BlockY: 1, BlockZ: 1}
			args := []KernelArg{Arg(wt.W), Arg(a), Arg(as), bias, n, nSB, m, Arg(dst), gpu.ArgValue(accum)}
			// Each tile is launched by name, so TestPipelineLint_boundKernelsAreLaunched sees every bound one launched.
			switch bm {
			case 16:
				return r.launch(r.bIQ3STC16, tc, args...)
			case 32:
				return r.launch(r.bIQ3STC32, tc, args...)
			}
			return r.launch(r.bIQ3STC64, tc, args...)
		}
		return r.launch(r.bIQ3SRows, cfg, Arg(wt.W), Arg(a), Arg(as), bias, n, nSB, m, Arg(dst), gpu.ArgValue(accum))
	case "int8":
		if r.q4kTCPass && r.bW8TC64 != (Pipeline{}) {
			// gemm_w8a8_g32_tc80: the int8 weights' tensor-core GEMM, under the same rule as the q4k one above.
			bm := 64
			switch {
			case M <= 16:
				bm = 16
			case M <= 32:
				bm = 32
			}
			r.w8TCLaunches++
			tc := LaunchConfig{GridX: uint32((wt.N + 63) / 64), GridY: uint32((M + bm - 1) / bm), GridZ: 1, BlockX: 128, BlockY: 1, BlockZ: 1}
			args := []KernelArg{Arg(wt.W), Arg(a), Arg(wt.ws), Arg(as), bias, n, gpu.ArgValue(int32(wt.K / 4)), m, Arg(dst), gpu.ArgValue(accum)}
			// Each tile is launched by name, so TestPipelineLint_boundKernelsAreLaunched sees every bound one launched.
			switch bm {
			case 16:
				return r.launch(r.bW8TC16, tc, args...)
			case 32:
				return r.launch(r.bW8TC32, tc, args...)
			}
			return r.launch(r.bW8TC64, tc, args...)
		}
		return r.launch(r.bW8G32Rows, cfg, Arg(wt.W), Arg(a), Arg(wt.ws), Arg(as), bias,
			n, gpu.ArgValue(int32(wt.K/4)), m, Arg(dst), gpu.ArgValue(accum))
	}
	return fmt.Errorf("cuda prefill: the per-32 batched GEMV takes q4k, q5k, q6k, iq3s or int8, got %q", wt.kind)
}

// attnSK256 runs layer l's hd256 attention on the split-key kernel: fcfg is attn_fused's (head, tile) grid and args attn_fused's
// argument list (ctx at 11, the sink at 12). One split writes ctx in place; more write partials that attn_sk_combine folds into ctx.
func (p *prefillPass) attnSK256(l int, fcfg LaunchConfig, args []gpu.KernelArg, M, keys int) error {
	r := p.r
	n := launchgeom.AttnSKSplits(M, keys, p.skRows)
	per := launchgeom.AttnSKKeysPerSplit(keys, n)
	ctx, sink := args[11], args[12]
	a := slices.Clone(args[:11])
	cfg := fcfg
	cfg.GridZ = uint32(n)
	if n == 1 {
		a = append(a, ctx, ArgNull(), ArgNull(), gpu.ArgValue(int32(per)), sink)
		return r.launch(r.bAttnSK256, cfg, r.kvScaled(l, a...)...)
	}
	a = append(a, ArgNull(), Arg(p.skO), Arg(p.skML), gpu.ArgValue(int32(per)), sink)
	if e := r.launch(r.bAttnSK256, cfg, r.kvScaled(l, a...)...); e != nil {
		return e
	}
	r.skSplitLaunches++
	return r.launch(r.bAttnSKCombine, LaunchConfig{GridX: uint32(r.nH), GridY: uint32(M), GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
		Arg(p.skO), Arg(p.skML), gpu.ArgValue(int32(n)), gpu.ArgValue(int32(M)), gpu.ArgValue(int32(r.nH)), gpu.ArgValue(int32(256)), ctx)
}
