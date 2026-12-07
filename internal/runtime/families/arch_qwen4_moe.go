package families

import (
	"cmp"
	"fmt"
	"math"
	"slices"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
	"github.com/townsendmerino/goinfer/internal/runtime/rope"
)

// qwen4MoeArchitecture expresses Qwen4 MoE (model_type qwen4_moe, its text config qwen4_moe_text): the Qwen3.5 MoE hybrid's
// Gated DeltaNet layers, routed + gated-shared MoE and partial interleaved m-RoPE, with three departures carried in
// Architecture.Qwen4: Qwen Sparse Attention on the layers that were full attention, a multi-stream hyper-connection residual
// around every sublayer (in place of the pre-norms, and of the final norm), and a hashed n-gram embedding before the
// ple_layer_ids layers. The returned schema is Qwen3.5 MoE's without its norms; the loader reads the family's own tensors itself,
// after holding the checkpoint to CheckQwen4Tensors (wbuild).
func qwen4MoeArchitecture(cfg *Config) (*darch.Architecture, *archparts.TensorSchema, error) {
	if err := cfg.ValidateQwen4Shared(); err != nil {
		return nil, nil, err
	}
	spec, partialRotary, err := rope.ParseFlat(cfg.RopeParameters)
	if err != nil {
		return nil, nil, fmt.Errorf("decoder(qwen4_moe): %w", err)
	}
	rotaryDim := 0
	if partialRotary > 0 && partialRotary < 1 {
		rotaryDim = int(partialRotary * float64(cfg.HeadDim))
	}
	p, err := qwen4Params(cfg)
	if err != nil {
		return nil, nil, err
	}
	if err := p.Validate(cfg.NumLayers, rotaryDim); err != nil {
		return nil, nil, err
	}
	normTopK := true // Qwen4MoeTextConfig.norm_topk_prob defaults to true
	if cfg.NormTopKProb != nil {
		normTopK = *cfg.NormTopKProb
	}
	arch := &darch.Architecture{
		Name:            "qwen4_moe",
		HiddenDim:       cfg.HiddenDim,
		NumLayers:       cfg.NumLayers,
		NumHeads:        cfg.NumHeads,
		NumKVHeads:      cfg.NumKVHeads,
		HeadDim:         cfg.HeadDim,
		IntermediateDim: cfg.IntermediateDim,
		VocabSize:       cfg.VocabSize,
		Norm:            darch.NormRMS,
		RMSAddOne:       true, // Qwen4MoeTextRMSNorm: output × (1 + weight)
		NormEps:         cfg.RMSNormEps,
		NormPlacement:   darch.NormPre2,
		Act:             darch.ActSiLU,
		MoE: &MoEConfig{
			NumExperts:            cfg.NumExperts,
			TopK:                  cfg.NumExpertsPerTok,
			NormTopKProb:          normTopK,
			IntermediateDim:       cfg.MoeIntermediateSize,
			SharedIntermediateDim: cfg.SharedExpertIntermediateSize,
		},
		QKNorm:           true,
		AttnScale:        math.Pow(float64(cfg.HeadDim), -0.5),
		LayerIsGlobal:    func(i int) bool { return i >= 0 && i < len(p.Indexed) && p.Indexed[i] },
		LayerIsLinear:    func(i int) bool { return i >= 0 && i < len(p.Indexed) && !p.Indexed[i] },
		RoPELocalBase:    spec.Base,
		RoPEGlobalBase:   spec.Base,
		RoPEScaling:      spec.Scaling,
		RoPEScalingLocal: spec.Scaling,
		RotaryDim:        rotaryDim,
		Qwen35: &archparts.Qwen35Params{
			ConvKernel:    cfg.LinearConvKernelDim,
			KeyHeadDim:    cfg.LinearKeyHeadDim,
			ValueHeadDim:  cfg.LinearValueHeadDim,
			NumKeyHeads:   cfg.LinearNumKeyHeads,
			NumValueHeads: cfg.LinearNumValueHeads,
			AttnGate:      true, // the QSA layers keep qwen3.5's double-width [query ‖ gate] q_proj
		},
		Qwen4: p,
	}
	arch.MRopeSection, arch.MRopeInterleaved = rope.ParseMRoPEFlat(cfg.RopeParameters)
	return arch, &qwen4TensorSchema, nil
}

// qwen4TensorSchema is Qwen35TensorSchema without the pre-norms and the final norm, which qwen4_moe's hyper-connections
// replace.
var qwen4TensorSchema = func() archparts.TensorSchema {
	s := Qwen35TensorSchema
	s.PreAttnNorm, s.PreMLPNorm, s.FinalNorm = "", "", ""
	return s
}()

// qwen4Params resolves cfg's qwen4_moe fields with the defaults transformers' Qwen4MoeTextConfig gives an absent field:
// layer_types' "full_attention" and "indexed_attention" both mean Qwen Sparse Attention, and with no layer_types the
// pattern is full_attention_interval's (default 4); ple_layer_ids are one-indexed and deduplicated.
func qwen4Params(cfg *Config) (*archparts.Qwen4Params, error) {
	q := cfg.Qwen4Fields
	p := &archparts.Qwen4Params{
		HCCount: cmp.Or(q.HCCount, 4), HCLowrank: cmp.Or(q.HCLowrank, 320),
		IndexerHeads: cmp.Or(q.IndexerNHeads, 4), IndexerHeadDim: cmp.Or(q.IndexerHeadDim, 256),
		IndexerBudget: cmp.Or(q.IndexerBudget, 2048), IndexerCompressRatio: cmp.Or(q.IndexerCompressRatio, 4),
		PLEEmbedDim: cmp.Or(q.PLEEmbedDim, cfg.HiddenDim), PLEConvKernel: cmp.Or(q.PLEConvKernelSize, 4),
		NgramSize: cmp.Or(q.NgramSize, 3), HeadsPerNgram: cmp.Or(q.HeadsPerNgram, 8),
		NgramVocabBase: cmp.Or(q.NgramVocabSizeBase, 20_000_000), NgramDivisor: cmp.Or(q.MakeNgramVocabSizeDivisibleBy, 128),
		NgramSplitParts: cmp.Or(q.SplitNgramParts, 512), NgramSeed: 1234, EOS: -1,
	}
	if q.NgramSeed != nil {
		p.NgramSeed = *q.NgramSeed
	}
	if kv := cmp.Or(q.IndexerKVHeads, 1); kv != 1 {
		return nil, fmt.Errorf("decoder(qwen4_moe): indexer_kv_heads %d, but Qwen Sparse Attention has one indexer key head", kv)
	}
	switch gate := cmp.Or(q.OutputGateType, cfg.HiddenAct); gate {
	case "sigmoid":
		p.DeltaNetGateSigmoid = true
	case "silu":
	default:
		return nil, fmt.Errorf("decoder(qwen4_moe): output_gate_type %q is not sigmoid or silu", gate)
	}
	switch {
	case q.NumMTPLayers != nil:
		p.MTPLayers = *q.NumMTPLayers
	case q.MTPNumHiddenLayers != nil:
		p.MTPLayers = *q.MTPNumHiddenLayers
	}
	if ids := cfg.EOSIDs(); len(ids) > 0 {
		p.EOS = ids[0]
	}

	types := cfg.LayerTypes
	if len(types) == 0 {
		interval := cmp.Or(cfg.FullAttentionInterval, 4)
		for i := range cfg.NumLayers {
			if (i+1)%interval == 0 {
				types = append(types, "indexed_attention")
			} else {
				types = append(types, "linear_attention")
			}
		}
	}
	p.Indexed = make([]bool, len(types))
	for i, lt := range types {
		switch lt {
		case "full_attention", "indexed_attention":
			p.Indexed[i] = true
		case "linear_attention":
		default:
			return nil, fmt.Errorf("decoder(qwen4_moe): layer_types[%d] %q is not linear_attention or indexed_attention", i, lt)
		}
	}

	for _, id := range q.PLELayerIDs {
		if id < 1 || id > cfg.NumLayers {
			return nil, fmt.Errorf("decoder(qwen4_moe): ple_layer_ids holds %d, outside [1, %d]", id, cfg.NumLayers)
		}
		p.PLELayers = append(p.PLELayers, id-1)
	}
	slices.Sort(p.PLELayers)
	p.PLELayers = slices.Compact(p.PLELayers)
	return p, nil
}
