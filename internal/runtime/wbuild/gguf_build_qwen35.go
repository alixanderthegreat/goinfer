package wbuild

import (
	"errors"
	"fmt"

	"github.com/townsendmerino/aikit/v2/linalg"
	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
)

// qwen3_5_moe (qwen35moe): the Gated DeltaNet / gated-softmax hybrid. The GGUF
// converter bakes layout transforms the HF safetensors path never sees — V
// heads tiled (num_v>num_k), A_log stored as −exp(A_log), the standard norms
// (1+w)'d (ssm_norm exempt) — all reversed here so the shared forward runs
// unchanged. Attention stays f32 (parity-first, like the safetensors path);
// experts/embeddings quantize. Only blk.{0..NumLayers-1} load — the trailing
// NextN/MTP block is excluded by ggufQwen35Config's NumLayers.
func (b *ggufBuild) loadQwen35(q *archparts.Qwen35Params) (*darch.Weights, error) {
	arch, w, quant, sink, abort, hidden := b.arch, b.w, b.quant, b.sink, b.abort, b.hidden
	streamMat, mat, vec, vnorm, stackedExperts := b.streamMat, b.mat, b.vec, b.vnorm, b.stackedExperts
	// wmQ is f32Mat + Options.Quant, for the projections that dominate decode bandwidth. These are the projections for
	// which the row4 side-copy is waste, so they route through the skip-aware wrapper like every other family's.
	wmQ := func(name string, out, in int) (linalg.WeightMat, error) {
		f, e := b.f32Mat(name, out, in)
		if e != nil {
			return linalg.WeightMat{}, e
		}
		return b.wrapQ(name, f, out, in), nil
	}
	// loadQ35Into loads the block whose tensors are prefixed p into l: a Gated DeltaNet block when linear, else a gated
	// full-attention one, with the family's FFN either way.
	loadQ35Into := func(l *darch.LayerWeights, p string, linear bool, i int) error {
		var e error
		// attn_norm = input_layernorm (pre-attn); post_attention_norm =
		// post_attention_layernorm (pre-MLP, Pre2). Both (1+w)'d → vnorm subtracts.
		if l.PreAttnNorm, e = vnorm(p+"attn_norm.weight", hidden); e != nil {
			return e
		}
		if l.PreMLPNorm, e = vnorm(p+"post_attention_norm.weight", hidden); e != nil {
			return e
		}
		if linear {
			if l.Delta, e = b.loadQwen35Delta(q, p); e != nil {
				return e
			}
		} else {
			// Gated softmax layer: double-width q_proj (query ‖ gate per head, kept
			// fused in attn_q), per-head QK-norm. NEOX rope ⇒ no q/k permute.
			a := &archparts.QwenAttnWeights{}
			shd := arch.HeadDim
			kvDim := arch.NumKVHeads * shd
			proj := wmQ
			if quant == QuantQ4K { // no transform on these: Q4_K stays in its blocks, row for row
				proj = func(name string, out, in int) (linalg.WeightMat, error) {
					return streamMat(name, out, in, QuantQ4K, func(r int) int { return r * in })
				}
			}
			if a.QProj, e = proj(p+"attn_q.weight", arch.NumHeads*shd*2, hidden); e != nil {
				return e
			}
			if a.KProj, e = proj(p+"attn_k.weight", kvDim, hidden); e != nil {
				return e
			}
			if a.VProj, e = proj(p+"attn_v.weight", kvDim, hidden); e != nil {
				return e
			}
			if a.OProj, e = proj(p+"attn_output.weight", hidden, arch.NumHeads*shd); e != nil {
				return e
			}
			if a.QNorm, e = vnorm(p+"attn_q_norm.weight", shd); e != nil {
				return e
			}
			if a.KNorm, e = vnorm(p+"attn_k_norm.weight", shd); e != nil {
				return e
			}
			l.QAttn = a
		}
		// DENSE (Qwen3.8, llama.cpp arch "qwen35"): a plain SwiGLU where the MoE sibling has a router. The rest of this loader (the
		// V un-tile, the -exp(A_log) un-bake, the (1+w) norms) is shared.
		if arch.MoE == nil {
			if l.GateProj, e = mat(p+"ffn_gate.weight", arch.IntermediateDim, hidden); e != nil {
				return e
			}
			if l.UpProj, e = mat(p+"ffn_up.weight", arch.IntermediateDim, hidden); e != nil {
				return e
			}
			if l.DownProj, e = mat(p+"ffn_down.weight", hidden, arch.IntermediateDim); e != nil {
				return e
			}
			return nil
		}
		// MoE FFN (every layer): router f32 (matching safetensors), 256 stacked
		// experts quantized, shared expert quantized + f32 sigmoid gate.
		if l.Router, e = streamMat(p+"ffn_gate_inp.weight", arch.MoE.NumExperts, hidden, QuantNone, func(r int) int { return r * hidden }); e != nil {
			return e
		}
		expInter := arch.MoE.IntermediateDim
		gate, gerr := stackedExperts(p+"ffn_gate_exps.weight", expInter, hidden, arch.MoE.NumExperts)
		up, uerr := stackedExperts(p+"ffn_up_exps.weight", expInter, hidden, arch.MoE.NumExperts)
		down, derr := stackedExperts(p+"ffn_down_exps.weight", hidden, expInter, arch.MoE.NumExperts)
		if gerr != nil || uerr != nil || derr != nil {
			return fmt.Errorf("decoder(gguf-qwen35): experts layer %d: %w", i, errors.Join(gerr, uerr, derr))
		}
		l.Experts = make([]archparts.ExpertWeights, arch.MoE.NumExperts)
		for ei := range arch.MoE.NumExperts {
			l.Experts[ei] = archparts.ExpertWeights{Gate: gate[ei], Up: up[ei], Down: down[ei]}
		}
		sInter := arch.MoE.SharedIntermediateDim
		if l.SharedExpert.Gate, e = mat(p+"ffn_gate_shexp.weight", sInter, hidden); e != nil {
			return e
		}
		if l.SharedExpert.Up, e = mat(p+"ffn_up_shexp.weight", sInter, hidden); e != nil {
			return e
		}
		if l.SharedExpert.Down, e = mat(p+"ffn_down_shexp.weight", hidden, sInter); e != nil {
			return e
		}
		// shared_expert_gate (ffn_gate_inp_shexp): 1-D [hidden] → [1, hidden] f32.
		sg, err := vec(p+"ffn_gate_inp_shexp.weight", hidden)
		if err != nil {
			return err
		}
		l.SharedGate = linalg.WrapF32(sg, 1, hidden)
		return nil
	}
	loadQ35 := func(i int) error {
		return loadQ35Into(&w.Layers[i], fmt.Sprintf("blk.%d.", i), arch.IsLinearLayer(i), i)
	}
	// Streaming (sink != nil, e.g. cmd/prequant): loadQ35 builds one layer's data independently of every other layer
	// (parallelLayers's concurrency is a speed choice, not a correctness dependency), so streamLayers' build, write and
	// release, a window of layers at a time, writes bit-identical per-layer output while bounding peak RSS to about one
	// window. Non-streaming (sink == nil): all layers in parallel.
	if sink != nil {
		if err := StreamLayers(w, arch, sink, loadQ35); err != nil {
			return nil, err
		}
		return w, nil
	}
	if err := ParallelLayers(arch.NumLayers, abort, loadQ35); err != nil {
		return nil, err
	}
	var err error
	w.MTP, err = b.loadQwen35MTP(loadQ35Into, wmQ)
	return w, err
}

// f32Mat dequantizes a [out, in] tensor to a row-major f32 slice. Some of these need a layout transform (UntileVHeads)
// before they can be used, so the f32 form is still the working intermediate; wrapQ applies Options.Quant to the result.
func (b *ggufBuild) f32Mat(name string, out, in int) ([]float32, error) {
	defer b.release(name)
	dims, data, err := b.g.Tensor(name)
	if err != nil {
		return nil, err
	}
	if len(dims) != 2 || dims[0] != in || dims[1] != out {
		return nil, fmt.Errorf("decoder(gguf-qwen35): %q dims %v, want [in=%d, out=%d]", name, dims, in, out)
	}
	return data, nil
}

// wrapQ quantizes the f32 [out, in] projection name under Options.Quant, through the skip-aware layer wrapper. The
// precision is resolved per tensor (MatmulQuant), so int4mix gives the attention projections int8, as the fit guard prices them.
func (b *ggufBuild) wrapQ(name string, f []float32, out, in int) linalg.WeightMat {
	return b.h.QuantizeLayerWM(linalg.WrapF32(f, out, in), MatmulQuant(b.quant, name), b.needCanonical, b.skipRow4)
}

// loadQwen35Delta loads the Gated DeltaNet mixer of the block whose tensors are prefixed p, un-tiling the GGUF's V heads.
//
// Under q4k the in_proj projections keep their own Q4_K super-blocks (streamMat, then q4kMat): the dequantize, un-tile
// and re-quantize path would widen them to int8. The V-head un-tile moves whole rows of attn_qkv's V block and of
// attn_gate, so it becomes a row map (untiledVRow). ssm_out's un-tile moves columns across Q4_K's 256-wide blocks and
// stays on the f32 path. A tensor that is not Q4_K falls back to int8 inside streamMat, as on every other family.
func (b *ggufBuild) loadQwen35Delta(q *archparts.Qwen35Params, p string) (*archparts.DeltaNetWeights, error) {
	hidden := b.hidden
	numK, numV := q.NumKeyHeads, q.NumValueHeads
	vpk := numV / numK
	hvd := q.ValueHeadDim
	keyDim, valueDim := q.KeyHeadDim*numK, hvd*numV
	convDim := 2*keyDim + valueDim
	d := &archparts.DeltaNetWeights{}
	var err error
	if b.quant == QuantQ4K {
		untiled := func(r int) int { return untiledVRow(r, numK, vpk, hvd) }
		// in_proj_qkv: q/k rows as stored, then the V rows un-tiled.
		if d.InProjQKV, err = b.streamMat(p+"attn_qkv.weight", convDim, hidden, QuantQ4K, func(r int) int {
			if r < 2*keyDim {
				return r * hidden
			}
			return (2*keyDim + untiled(r-2*keyDim)) * hidden
		}); err != nil {
			return nil, err
		}
		if d.InProjZ, err = b.streamMat(p+"attn_gate.weight", valueDim, hidden, QuantQ4K, func(r int) int {
			return untiled(r) * hidden
		}); err != nil {
			return nil, err
		}
	} else {
		// in_proj_qkv (attn_qkv): only the V output rows are tiled; q/k untouched.
		qkv, err := b.f32Mat(p+"attn_qkv.weight", convDim, hidden)
		if err != nil {
			return nil, err
		}
		vOff := 2 * keyDim * hidden
		copy(qkv[vOff:], UntileVHeads(qkv[vOff:], 1, numK, vpk, hvd, hidden))
		d.InProjQKV = b.wrapQ(p+"attn_qkv.weight", qkv, convDim, hidden)
		// in_proj_z (attn_gate): all rows tiled.
		z, err := b.f32Mat(p+"attn_gate.weight", valueDim, hidden)
		if err != nil {
			return nil, err
		}
		d.InProjZ = b.wrapQ(p+"attn_gate.weight", UntileVHeads(z, 1, numK, vpk, hvd, hidden), valueDim, hidden)
	}
	// in_proj_a / in_proj_b (ssm_alpha/ssm_beta): one row per value head (hd=1).
	a, err := b.f32Mat(p+"ssm_alpha.weight", numV, hidden)
	if err != nil {
		return nil, err
	}
	d.InProjA = UntileVHeads(a, 1, numK, vpk, 1, hidden)
	beta, err := b.f32Mat(p+"ssm_beta.weight", numV, hidden)
	if err != nil {
		return nil, err
	}
	d.InProjB = UntileVHeads(beta, 1, numK, vpk, 1, hidden)
	// conv1d (ssm_conv1d): only the V channel block tiled; trail = kernel width.
	cw, err := b.f32Mat(p+"ssm_conv1d.weight", convDim, q.ConvKernel)
	if err != nil {
		return nil, err
	}
	vOffC := 2 * keyDim * q.ConvKernel
	copy(cw[vOffC:], UntileVHeads(cw[vOffC:], 1, numK, vpk, hvd, q.ConvKernel))
	d.ConvW = cw
	// ssm_a is already −exp(A_log); reorder by value head (1-D).
	av, err := b.vec(p+"ssm_a", numV)
	if err != nil {
		return nil, err
	}
	d.NegExpA = UntileVHeads(av, 1, numK, vpk, 1, 1)
	// dt_bias (ssm_dt.bias): reorder by value head (1-D).
	dt, err := b.vec(p+"ssm_dt.bias", numV)
	if err != nil {
		return nil, err
	}
	d.DtBias = UntileVHeads(dt, 1, numK, vpk, 1, 1)
	// ssm_norm: per-head_v_dim gated-RMSNorm weight — NOT tiled and NOT (1+w)'d by the converter, so load raw (vec, not
	// vnorm).
	if d.NormW, err = b.vec(p+"ssm_norm.weight", hvd); err != nil {
		return nil, err
	}
	// out_proj (ssm_out): the value/input columns are tiled.
	op, err := b.f32Mat(p+"ssm_out.weight", hidden, valueDim)
	if err != nil {
		return nil, err
	}
	d.OutProj = b.wrapQ(p+"ssm_out.weight", UntileVHeads(op, hidden, numK, vpk, hvd, 1), hidden, valueDim)
	if b.quant == QuantQ4K && b.sink == nil && b.h.Q4KTiledOut {
		// The file's Q4_K blocks for a GPU lane that feeds them a tiled input (GOINFER_CUDA_Q4K_NATIVE_SSM_OUT): the int8 copy
		// above stays the CPU's.
		b.w.NoteKQuantTiled(b.g, p+"ssm_out.weight", d.OutProj, valueDim, func(r int) int { return r * valueDim }, [3]int{numK, vpk, hvd})
	}
	return d, nil
}

// loadQwen35MTP loads the NextN/MTP block the converter appends after the decoder's layers: blk.<NumLayers>, a gated
// full-attention block of the target's shape, plus its nextn.* projection and norms. It returns nil, and no error, for a
// checkpoint with no such block (nextn_predict_layers 0, or a converter that dropped it). Only one MTP block is supported.
func (b *ggufBuild) loadQwen35MTP(loadInto func(l *darch.LayerWeights, p string, linear bool, i int) error,
	wmQ func(name string, out, in int) (linalg.WeightMat, error)) (*darch.MTPWeights, error) {
	if !b.h.LoadMTP {
		return nil, nil
	}
	nextn := 0
	for _, key := range []string{"qwen35.nextn_predict_layers", "qwen35moe.nextn_predict_layers"} {
		if v, ok := b.g.Uint(key); ok {
			nextn = int(v)
		}
	}
	if nextn == 0 {
		return nil, nil
	}
	if nextn != 1 {
		return nil, fmt.Errorf("decoder(gguf-qwen35): %d MTP blocks; one is supported", nextn)
	}
	i := b.arch.NumLayers
	p := fmt.Sprintf("blk.%d.", i)
	if !b.g.Has(p + "nextn.eh_proj.weight") {
		return nil, nil // the converter dropped the head's tensors
	}
	m := &darch.MTPWeights{}
	if err := loadInto(&m.Layer, p, false, i); err != nil {
		return nil, fmt.Errorf("decoder(gguf-qwen35): MTP block: %w", err)
	}
	var err error
	if m.EHProj, err = wmQ(p+"nextn.eh_proj.weight", b.hidden, 2*b.hidden); err != nil {
		return nil, fmt.Errorf("decoder(gguf-qwen35): MTP eh_proj: %w", err)
	}
	for _, n := range []struct {
		name string
		dst  *[]float32
	}{{"nextn.enorm.weight", &m.ENorm}, {"nextn.hnorm.weight", &m.HNorm}, {"nextn.shared_head_norm.weight", &m.HeadNorm}} {
		if *n.dst, err = b.vec(p+n.name, b.hidden); err != nil {
			return nil, fmt.Errorf("decoder(gguf-qwen35): MTP %s: %w", n.name, err)
		}
	}
	return m, nil
}
