//go:build cuda

package cuda

import (
	"fmt"
	"unsafe"

	"github.com/townsendmerino/aikit/v2/linalg"
	gpu "github.com/townsendmerino/goinfer/backend/cuda/internal/gpudev"
	"github.com/townsendmerino/goinfer/internal/runtime/program"
)

// W16A32: a bf16 load (decoder Options.Quant "bf16") keeps its matrices bf16 on the device and runs every decode projection on
// f32 activations (gemv_bf16.cu), so the served model is the checkpoint's own weights with no int8 rounding on either side of
// the product. The family's f32 matrices (the DeltaNet gate projections) upload as f32. A prompt's batched pass keeps f32
// activations too (bGemmF): the exact rows kernels, each row bit-identical to decode, or above the fast-prefill floor on sm_80+
// the tensor-core GEMM, which rounds the activations to bf16. A speculative verify is such a pass on the exact class, its head
// batched over f32 rows too (headGemv), and the MTP head's block runs W16A32 beside the target. A step of several sequences,
// LoRA and the block drafter decline. The f32-activation scratch and the GLU kernel are floatAct's (floatActState).

// w16Decline is why a build of a bf16 load cannot run W16A32 on CUDA, or "" when it can: the decode sites carry an f32-activation
// path for the dense Qwen3.5 family only (Gated-DeltaNet and gated full-attention layers over a SwiGLU).
func (s *buildState) w16Decline() string {
	switch {
	case !s.dnetOK || !s.dnAttnGate:
		return "bf16 weights (W16A32) run resident for the dense Qwen3.5 family only; this model runs on the CPU"
	case s.isMoE:
		return "bf16 weights (W16A32): the MoE expert GEMVs read int8 activations; this model runs on the CPU"
	case s.actG32:
		return "bf16 weights (W16A32) quantize no activation, so per-32 activation groups do not apply"
	}
	return ""
}

// planW16 is planWeight for a bf16 load: a bf16 matrix is planned as its own bit patterns and an f32 one as its floats, each one
// device buffer of nBytes that gemv_bf16.cu reads. A matrix of any other kind declines, by name.
func planW16(w *linalg.WeightMat) (hostW, error) {
	N, K := w.Rows(), w.Cols()
	if N <= 0 || K <= 0 {
		return hostW{}, fmt.Errorf("cuda: a %dx%d weight", N, K)
	}
	switch w.Kind() {
	case "bf16":
		if u, bf, ok := w.Half16(); !ok || !bf || len(u) != N*K {
			return hostW{}, fmt.Errorf("cuda: a bf16 weight %dx%d holds no bf16 payload", N, K)
		}
		return hostW{kind: "bf16", N: N, K: K, src: w, nBytes: 2 * N * K}, nil
	case "f32":
		if f, ok := w.F32(); !ok || len(f) != N*K {
			return hostW{}, fmt.Errorf("cuda: an f32 weight %dx%d holds no f32 payload", N, K)
		}
		return hostW{kind: "f32", N: N, K: K, src: w, nBytes: 4 * N * K}, nil
	}
	return hostW{}, fmt.Errorf("cuda: a bf16 load's weight is %q; W16A32 uploads bf16 and f32 only", w.Kind())
}

// streamW16 is streamW for a planW16 weight: the payload's rows uploaded as they are, a staging block at a time.
func (r *cudaResident) streamW16(h hostW) cudaWQ {
	w := cudaWQ{kind: h.kind, N: h.N, K: h.K, W: wbuf[uint8](r, h.nBytes)}
	rb := h.nBytes / h.N
	var src []byte
	if u, _, ok := h.src.Half16(); ok && h.kind == "bf16" {
		src = unsafe.Slice((*byte)(unsafe.Pointer(unsafe.SliceData(u))), 2*len(u))
	} else if f, ok := h.src.F32(); ok && h.kind == "f32" {
		src = unsafe.Slice((*byte)(unsafe.Pointer(unsafe.SliceData(f))), 4*len(f))
	}
	if len(src) != h.nBytes {
		r.recordUpload(fmt.Errorf("cuda: a %s weight's payload is %d bytes, planned %d", h.kind, len(src), h.nBytes))
		return w
	}
	r.streamBlocks(h.N, kquantStageRows(rb), func(st *packStage, r0, rows int) {
		b := st.bytes(rows * rb)
		copy(b, src[r0*rb:(r0+rows)*rb])
		st.outB = b
	}, func(st *packStage, r0, rows int) { r.recordUpload(gpu.Upload(w.W.At(r0*rb), st.outB)) })
	return w
}

// bindW16 loads the W16A32 kernels and allocates their f32 scratch: xF for a normed input, dF for a GLU output of the widest
// FFN (maxI). It runs in the setup job's scratch allocation, which postPoolBytes prices.
func (r *cudaResident) bindW16(maxI int) error {
	mod, err := r.dev.CompileLibrary(gemvBF16PTX)
	if err != nil {
		return fmt.Errorf("cuda: JIT gemv_bf16.ptx: %w", err)
	}
	if r.fBF16F32, err = r.dev.NewComputePipeline(mod, "gemv_bf16f32"); err != nil {
		return err
	}
	if r.fF32F32, err = r.dev.NewComputePipeline(mod, "gemv_f32f32"); err != nil {
		return err
	}
	gmod, err := r.dev.CompileLibrary(gemvW4F32PTX)
	if err != nil {
		return fmt.Errorf("cuda: JIT gemv_w4f32.ptx: %w", err)
	}
	if r.fGluF32, err = r.dev.NewComputePipeline(gmod, "glu_f32"); err != nil {
		return err
	}
	rmod, err := r.dev.CompileLibrary(gemvBF16RowsPTX)
	if err != nil {
		return fmt.Errorf("cuda: JIT gemv_bf16_rows.ptx: %w", err)
	}
	if r.fBF16Rows, err = r.dev.NewComputePipeline(rmod, "gemv_bf16f32_rows"); err != nil {
		return err
	}
	if r.fF32Rows, err = r.dev.NewComputePipeline(rmod, "gemv_f32f32_rows"); err != nil {
		return err
	}
	// The tensor-core GEMM is optional: without it (a device below sm_80, the fast GEMM lever off, or a module that does not load)
	// every pass takes the rows kernels.
	if r.fastGemm && r.computeAtLeast(8, 0) {
		if tmod, e := r.dev.CompileLibrary(gemmBF16TC80PTX); e == nil {
			if pl, pe := r.dev.NewComputePipeline(tmod, "gemm_bf16f32_tc80"); pe == nil {
				loadT := func(dst *Pipeline) { *dst = pl }
				loadT(&r.fBF16TC)
			}
		}
	}
	r.xF, r.dF = r.af(r.hidden), r.af(max(maxI, 1))
	return nil
}

// useGemmBF16 reports whether a pass's bf16 projection takes the tensor-core GEMM: a fast pass (forceExactKernels off) whose prompt
// reaches the fast-prefill floor, with the fast GEMM lever on and the kernel loaded.
func (r *cudaResident) useGemmBF16(kind string) bool {
	return kind == "bf16" && r.fBF16TC != (Pipeline{}) && !r.forceExactKernels && r.fastGemm && r.aboveFastPrefillFloor()
}

// bGemmF is bGemvB for a W16A32 projection: dst [M, N] (+)= a [M, K] · wtᵀ + bias over f32 activation rows. The exact class runs
// gemv_bf16f32_rows / gemv_f32f32_rows, each row bit-identical to gemvF's; useGemmBF16 selects gemm_bf16f32_tc80.
func (r *cudaResident) bGemmF(wt cudaWQ, a Buffer, bias KernelArg, dst Buffer, M int, accum int32) error {
	n, k, m := gpu.ArgValue(int32(wt.N)), gpu.ArgValue(int32(wt.K)), gpu.ArgValue(int32(M))
	if r.useGemmBF16(wt.kind) {
		cfg := LaunchConfig{GridX: uint32((wt.N + 63) / 64), GridY: uint32((M + 63) / 64), GridZ: 1, BlockX: 128, BlockY: 1, BlockZ: 1}
		return r.launch(r.fBF16TC, cfg, Arg(wt.W), Arg(a), bias, n, k, m, Arg(dst), gpu.ArgValue(accum))
	}
	cfg := LaunchConfig{GridX: uint32((wt.N + 7) / 8), GridY: uint32((M + bf16Rows - 1) / bf16Rows), GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1}
	switch wt.kind {
	case "bf16":
		return r.launch(r.fBF16Rows, cfg, Arg(wt.W), Arg(a), bias, n, k, m, Arg(dst), gpu.ArgValue(accum))
	case "f32":
		return r.launch(r.fF32Rows, cfg, Arg(wt.W), Arg(a), bias, n, k, m, Arg(dst), gpu.ArgValue(accum))
	}
	return fmt.Errorf("cuda prefill: no f32-activation batched GEMM for a %q weight", wt.kind)
}

// bf16Rows is gemv_bf16_rows.cu's BF16_ROWS: the rows one block takes.
const bf16Rows = 16

// w16GemmNote describes a W16A32 pass's weight term for PrefillPath, "" for any other load.
func (r *cudaResident) w16GemmNote() string {
	switch {
	case !r.w16:
		return ""
	case r.fBF16TC != (Pipeline{}):
		return "; bf16 weight term: gemm_bf16f32_tc80 (tensor cores, activations rounded to bf16) from the fast-prefill floor, else gemv_bf16f32_rows (exact)"
	}
	return "; bf16 weight term: gemv_bf16f32_rows (exact)"
}

// w16NormRows is the pass's input norm under W16A32: xB's rows copied into xFB and RMS-normed there in f32 by w (bNormF32B).
func (p *prefillPass) w16NormRows(w Buffer) error {
	if e := p.r.copyF32(p.xB, p.xFB, p.M*p.hidden); e != nil {
		return e
	}
	return p.r.bNormF32B(p.xFB, w, p.hidden, p.M)
}

// w16AttnIn is stepAttn's input half under W16A32: the norm, then q (a gated q_proj split into query and gate), k and v.
func (p *prefillPass) w16AttnIn(Ly *cudaLayer, g *prefillLayerGeom) error {
	r, M := p.r, p.M
	if e := p.w16NormRows(Ly.preNorm); e != nil {
		return e
	}
	if Ly.walk.Attn.Gated {
		if e := r.bGemmF(Ly.q, p.xFB, g.qb, p.dnB.qg, M, 0); e != nil {
			return e
		}
		if e := r.launch(r.dnQSplit, g1cfg(M*g.qDim, 256), Arg(p.dnB.qg), Arg(p.qBb), Arg(p.dnB.gate),
			gpu.ArgValue(int32(M*g.qDim)), gpu.ArgValue(int32(g.hd))); e != nil {
			return e
		}
	} else if e := r.bGemmF(Ly.q, p.xFB, g.qb, p.qBb, M, 0); e != nil {
		return e
	}
	switch {
	case Ly.kvShared:
		return nil
	case Ly.kEqV:
		if e := r.bGemmF(Ly.k, p.xFB, g.kb, p.kBb, M, 0); e != nil {
			return e
		}
		return r.copyF32(p.kBb, p.vBb, M*Ly.kvDim)
	}
	if e := r.bGemmF(Ly.k, p.xFB, g.kb, p.kBb, M, 0); e != nil {
		return e
	}
	return r.bGemmF(Ly.v, p.xFB, g.vb, p.vBb, M, 0)
}

// w16AttnOut is stepAttn's o-projection under W16A32: the f32 context rows straight into the residual, or through the post-attention
// norm first.
func (p *prefillPass) w16AttnOut(Ly *cudaLayer) error {
	r, M := p.r, p.M
	if !Ly.attnOutUnfused() {
		return r.bGemmF(Ly.o, p.cctxB, r.oBiasArg(Ly), p.xB, M, 1)
	}
	if e := r.bGemmF(Ly.o, p.cctxB, r.oBiasArg(Ly), p.sbB, M, 0); e != nil {
		return e
	}
	if Ly.walk.Attn.OutMode == program.OutPostNormResidual {
		if e := r.bNormF32B(p.sbB, Ly.postAttnNorm, p.hidden, M); e != nil {
			return e
		}
	}
	return r.launch(r.bRes, LaunchConfig{GridX: p.residMN, GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
		Arg(p.xB), Arg(p.sbB), gpu.ArgValue(int32(M*p.hidden)))
}

// w16FFN is stepDenseFFN under W16A32: the norm, gate and up, the GLU as f32 in place over gOb (glu_f32 over all M rows at
// once: the rows are packed at the layer's width), then down into the residual or through the post-MLP norm.
func (p *prefillPass) w16FFN(Ly *cudaLayer, ffn int) error {
	r, M := p.r, p.M
	fw := &Ly.walk.FFN
	if fw.InputMode != program.FFNInNorm {
		return fmt.Errorf("cuda prefill: W16A32 runs a normed FFN input only (layer input mode %v)", fw.InputMode)
	}
	if e := p.w16NormRows(Ly.postNorm); e != nil {
		return e
	}
	if e := r.bGemmF(Ly.g, p.xFB, ArgNull(), p.gOb, M, 0); e != nil {
		return e
	}
	if e := r.bGemmF(Ly.u, p.xFB, ArgNull(), p.uOb, M, 0); e != nil {
		return e
	}
	if e := r.launch(r.fGluF32, g1cfg(M*ffn, 256), Arg(p.gOb), Arg(p.uOb), gpu.ArgValue(int32(0)), gpu.ArgValue(int32(0)),
		gpu.ArgValue(int32(M*ffn)), gpu.ArgValue(int32(fw.FFN.Act)), Arg(p.gOb)); e != nil {
		return e
	}
	if fw.OutMode == program.OutFusedResidual {
		return r.bGemmF(Ly.d, p.gOb, ArgNull(), p.xB, M, 1)
	}
	if e := r.bGemmF(Ly.d, p.gOb, ArgNull(), p.sbB, M, 0); e != nil {
		return e
	}
	if fw.OutMode == program.OutPostNormResidual {
		if e := r.bNormF32B(p.sbB, Ly.postMLPNorm, p.hidden, M); e != nil {
			return e
		}
	}
	return r.launch(r.bRes, LaunchConfig{GridX: p.residMN, GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
		Arg(p.xB), Arg(p.sbB), gpu.ArgValue(int32(M*p.hidden)))
}

// w16TailRow is tailLastRow's head for one row already in r.x under W16A32: its f32 post-final-norm hidden state (tailHiddenLast),
// or its logits left in r.logits.
func (r *cudaResident) w16TailRow(hiddenLast bool) ([]float32, error) {
	if e := r.normInto(r.x, r.finalNorm); e != nil {
		return nil, e
	}
	if !hiddenLast {
		return nil, r.gemvF(r.lmW, r.xF, ArgNull(), r.logits, 0)
	}
	if e := r.stream.Sync(); e != nil {
		return nil, e
	}
	row := make([]float32, r.hidden)
	return row, gpu.Download(r.xF, row)
}

// w16QKV is segA's projection under W16A32: the pre-norm into xF, then q (a gated q_proj into dnQg, split into query and gate
// as the int8 chain splits it), k and v.
func (r *cudaResident) w16QKV(Ly *cudaLayer, qb, kb, vb KernelArg) error {
	if e := r.normInto(r.x, Ly.preNorm); e != nil {
		return e
	}
	if Ly.walk.Attn.Gated {
		if e := r.gemvF(Ly.q, r.xF, qb, r.dnQg, 0); e != nil {
			return e
		}
		if e := r.launch(r.dnQSplit, g1cfg(Ly.qDim, 256), Arg(r.dnQg), Arg(r.qB), Arg(r.dnAGate),
			gpu.ArgValue(int32(Ly.qDim)), gpu.ArgValue(int32(Ly.hd))); e != nil {
			return e
		}
	} else if e := r.gemvF(Ly.q, r.xF, qb, r.qB, 0); e != nil {
		return e
	}
	if Ly.kvShared {
		return nil
	}
	if e := r.gemvF(Ly.k, r.xF, kb, r.kB, 0); e != nil {
		return e
	}
	if Ly.kEqV {
		return r.copyF32(r.kB, r.vB, Ly.kvDim)
	}
	return r.gemvF(Ly.v, r.xF, vb, r.vB, 0)
}

// w16FFN is segBFFN's dense MLP under W16A32: the input norm into xF, gate and up, the GLU as f32 into dF, then down, into the
// residual x or through the post-MLP norm first.
func (r *cudaResident) w16FFN(Ly *cudaLayer, x Buffer, ffnI int) error {
	fw := &Ly.walk.FFN
	if fw.InputMode != program.FFNInNorm {
		return fmt.Errorf("cuda: W16A32 runs a normed FFN input only (layer input mode %v)", fw.InputMode)
	}
	nullBias := ArgNull()
	if e := r.normInto(x, Ly.postNorm); e != nil {
		return e
	}
	if e := r.gemvF(Ly.g, r.xF, nullBias, r.gO, 0); e != nil {
		return e
	}
	if e := r.gemvF(Ly.u, r.xF, nullBias, r.uO, 0); e != nil {
		return e
	}
	if e := r.launch(r.fGluF32, g1cfg(ffnI, 256), Arg(r.gO), Arg(r.uO), gpu.ArgValue(int32(0)), gpu.ArgValue(int32(0)),
		gpu.ArgValue(int32(ffnI)), gpu.ArgValue(int32(fw.FFN.Act)), Arg(r.dF)); e != nil {
		return e
	}
	if fw.OutMode == program.OutFusedResidual {
		return r.gemvF(Ly.d, r.dF, nullBias, x, 1)
	}
	if e := r.gemvF(Ly.d, r.dF, nullBias, r.dO, 0); e != nil {
		return e
	}
	if fw.OutMode == program.OutPostNormResidual {
		if e := r.normF32(r.dO, Ly.postMLPNorm); e != nil {
			return e
		}
	}
	return r.launch(r.fRes, g1cfg(r.hidden, 256), Arg(x), Arg(r.dO), gpu.ArgValue(int32(r.hidden)))
}

// w16DeltaIn is deltaNetMixer's input projections under W16A32: the pre-norm into xF, then qkv, the two gate projections and z.
func (r *cudaResident) w16DeltaIn(Ly *cudaLayer) error {
	nullBias := ArgNull()
	if e := r.normInto(r.x, Ly.preNorm); e != nil {
		return e
	}
	for _, p := range []struct {
		w   cudaWQ
		dst Buffer
	}{{Ly.dnQKV, r.dnMixed}, {Ly.dnB, r.dnBt}, {Ly.dnA, r.dnAt}, {Ly.dnZ, r.dnZOut}} {
		if e := r.gemvF(p.w, r.xF, nullBias, p.dst, 0); e != nil {
			return e
		}
	}
	return nil
}

// headLogits is the final norm and the LM head into r.logits: on the int8 activation, or on f32 under W16A32.
func (r *cudaResident) headLogits() error {
	if r.lmW.N == 0 {
		return fmt.Errorf("cuda: layer split range %d-%d holds no LM head; the last range runs it", r.part.lo, r.part.hi-1)
	}
	if r.w16 {
		if e := r.normInto(r.x, r.finalNorm); e != nil {
			return e
		}
		return r.gemvF(r.lmW, r.xF, ArgNull(), r.logits, 0)
	}
	if r.q4 != nil { // Qwen4-MoE's final mixer wrote r.x, and no norm follows it
		if e := r.qwen4Quant(r.x, r.hidden, r.aq, r.aSc); e != nil {
			return e
		}
	} else if e := r.normBias(r.x, r.finalNorm, r.finalNormBias, r.aq, r.aSc); e != nil {
		return e
	}
	return r.doG(r.lmW, r.aq, r.aSc, ArgNull(), r.logits, 0)
}
