package arch

import "github.com/townsendmerino/goinfer/internal/runtime/program"

// qwen4LayerOps is a qwen4_moe layer over the token's hyper-connection streams: the first layer expands the embedding into
// them; a PLE layer adds its n-gram block; each sublayer (a Gated DeltaNet with a sigmoid output gate or Qwen Sparse
// Attention, then the MoE) reads the streams' mix and injects its output back; the last layer mixes the streams into h,
// which the head reads unnormed.
func (a *Architecture) qwen4LayerOps(l int, hasExperts bool) []op {
	p := a.Qwen4
	hyper := func(m program.HyperMode, s program.HyperSlot, in, out opReg) op {
		return op{Kind: program.OpHyper, In: in, Out: out, HC: program.HyperParams{Mode: m, Slot: s, Eps: a.NormEps}}
	}
	var ops []op
	if l == 0 {
		ops = append(ops, hyper(program.HyperExpand, program.HyperAttn, regH, regH))
	}
	if k := p.PLEIndex(l); k >= 0 {
		ops = append(ops, op{Kind: program.OpNgram, Ngram: a.qwen4NgramParams(k)})
	}
	ops = append(ops, hyper(program.HyperIn, program.HyperAttn, regH, regX))
	qk := qkNormParams{Form: qkRMS, Eps: a.NormEps, AddOne: a.RMSAddOne}
	if p.Indexed[l] {
		ops = append(ops, op{Kind: program.OpQSA, In: regX, Out: regA, QSA: program.QSAParams{
			QKNorm:  qk,
			Rope:    ropeParams{Kernel: ropeAtKernel, InvFreq: a.RoPEInvFreq(l), Mscale: a.RoPEMscale(l), MRopeSection: a.MRopeSection, MRopeInterleaved: a.MRopeInterleaved},
			Attn:    attentionParams{Scale: a.AttnScale, Order: attnQuery},
			IdxNorm: qk, Budget: p.IndexerBudget, Block: p.IndexerCompressRatio,
		}})
	} else {
		ops = append(ops, op{Kind: opDeltaNet, In: regX, Out: regA, Delta: deltaNetOpParams{Eps: a.NormEps, GateSigmoid: p.DeltaNetGateSigmoid}})
	}
	ops = append(ops, hyper(program.HyperOut, program.HyperAttn, regA, regH), hyper(program.HyperIn, program.HyperMLP, regH, regX))
	f := ffnParams{Form: ffnGated, Act: a.Act}
	if hasExperts {
		f.Form, f.MoE = ffnMoE, *a.MoE
	}
	ops = append(ops, op{Kind: opFFN, In: regX, Out: regA, FFN: f}, hyper(program.HyperOut, program.HyperMLP, regA, regH))
	if l == a.NumLayers-1 {
		ops = append(ops, hyper(program.HyperFinal, program.HyperAttn, regH, regH))
	}
	return ops
}

// qwen4NgramParams is the opNgram of the pleIndex-th n-gram layer: its hash multipliers, its heads' prime table sizes and
// their row offsets, derived from the config as Qwen4MoeTextNGramEmbedding derives them.
func (a *Architecture) qwen4NgramParams(pleIndex int) program.NgramParams {
	p := a.Qwen4
	sizes := p.NgramHeadVocabSizes(pleIndex)
	offsets := make([]int, len(sizes))
	for i := 1; i < len(sizes); i++ {
		offsets[i] = offsets[i-1] + sizes[i-1]
	}
	return program.NgramParams{Eps: a.NormEps, ConvK: p.PLEConvKernel, Dil: p.NgramSize, EOS: p.EOS, Order: p.NgramSize,
		PerOrder: p.HeadsPerNgram, Multipliers: p.NgramMultipliers(a.VocabSize, pleIndex), Sizes: sizes, Offsets: offsets}
}
