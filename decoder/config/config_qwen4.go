package config

import "fmt"

// Qwen4Fields is the qwen4_moe text config beyond the Qwen3.5 MoE hybrid's fields: the hyper-connection residual (hc_*),
// the hashed n-gram embedding (ple_*, ngram_*), Qwen Sparse Attention's indexer (indexer_*), the DeltaNet output gate's
// activation and the MTP head count. Embedded in Config, so the keys stay flat as in config.json. Every field is optional
// there: an absent (or zero) one takes transformers' Qwen4MoeTextConfig default, which the family adapter applies; the
// values that may legitimately be zero are pointers.
type Qwen4Fields struct {
	HCCount                       int    `json:"hc_count,omitempty"`
	HCLowrank                     int    `json:"hc_lowrank,omitempty"`
	PLELayerIDs                   []int  `json:"ple_layer_ids,omitempty"` // one-indexed decoder layers
	PLEEmbedDim                   int    `json:"ple_embed_dim,omitempty"`
	PLEConvKernelSize             int    `json:"ple_conv_kernel_size,omitempty"`
	NgramSize                     int    `json:"ngram_size,omitempty"`
	HeadsPerNgram                 int    `json:"heads_per_ngram,omitempty"`
	NgramVocabSizeBase            int    `json:"ngram_vocab_size_base,omitempty"`
	MakeNgramVocabSizeDivisibleBy int    `json:"make_ngram_vocab_size_divisible_by,omitempty"`
	NgramSeed                     *int64 `json:"seed,omitempty"`
	SplitNgramParts               int    `json:"split_ngram_parts,omitempty"`
	IndexerNHeads                 int    `json:"indexer_n_heads,omitempty"`
	IndexerKVHeads                int    `json:"indexer_kv_heads,omitempty"`
	IndexerHeadDim                int    `json:"indexer_head_dim,omitempty"`
	IndexerBudget                 int    `json:"indexer_budget,omitempty"`
	IndexerCompressRatio          int    `json:"indexer_compress_ratio,omitempty"`
	OutputGateType                string `json:"output_gate_type,omitempty"`
	NumMTPLayers                  *int   `json:"num_mtp_layers,omitempty"`
	MTPNumHiddenLayers            *int   `json:"mtp_num_hidden_layers,omitempty"` // the released config's spelling of num_mtp_layers
}

// ValidateQwen4Shared checks the fields qwen4_moe shares with the Qwen3.5 MoE hybrid: core dims, the Gated DeltaNet geometry
// and a routed + shared MoE on every layer. Unlike ValidateQwen35 it does not require layer_types, which the adapter
// derives when absent.
func (c *Config) ValidateQwen4Shared() error {
	switch {
	case c.HiddenDim <= 0 || c.NumLayers <= 0 || c.NumHeads <= 0 || c.HeadDim <= 0 || c.VocabSize <= 0:
		return fmt.Errorf("decoder(qwen4_moe): missing core dims (hidden=%d layers=%d heads=%d headDim=%d vocab=%d)",
			c.HiddenDim, c.NumLayers, c.NumHeads, c.HeadDim, c.VocabSize)
	case c.NumKVHeads <= 0 || c.NumHeads%c.NumKVHeads != 0:
		return fmt.Errorf("decoder(qwen4_moe): num_heads %d not a multiple of num_kv_heads %d (GQA)", c.NumHeads, c.NumKVHeads)
	case c.LinearConvKernelDim <= 0 || c.LinearKeyHeadDim <= 0 || c.LinearValueHeadDim <= 0:
		return fmt.Errorf("decoder(qwen4_moe): missing linear (DeltaNet) dims (conv=%d kHead=%d vHead=%d)",
			c.LinearConvKernelDim, c.LinearKeyHeadDim, c.LinearValueHeadDim)
	case c.LinearNumKeyHeads <= 0 || c.LinearNumValueHeads <= 0 || c.LinearNumValueHeads%c.LinearNumKeyHeads != 0:
		return fmt.Errorf("decoder(qwen4_moe): linear_num_value_heads %d not a multiple of linear_num_key_heads %d (GVA)",
			c.LinearNumValueHeads, c.LinearNumKeyHeads)
	case c.NumExperts <= 0 || c.NumExpertsPerTok <= 0 || c.NumExpertsPerTok > c.NumExperts:
		return fmt.Errorf("decoder(qwen4_moe): bad MoE (experts=%d top_k=%d)", c.NumExperts, c.NumExpertsPerTok)
	case c.MoeIntermediateSize <= 0 || c.SharedExpertIntermediateSize <= 0:
		return fmt.Errorf("decoder(qwen4_moe): moe_intermediate_size %d and shared_expert_intermediate_size %d must be >0",
			c.MoeIntermediateSize, c.SharedExpertIntermediateSize)
	case len(c.RopeParameters) == 0:
		return fmt.Errorf("decoder(qwen4_moe): rope_parameters required")
	case !(c.RMSNormEps > 0):
		return fmt.Errorf("decoder(qwen4_moe): rms_norm_eps must be >0")
	}
	return nil
}
