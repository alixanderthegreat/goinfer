package archparts

import (
	"fmt"
	"math"
)

// Qwen4Params is the geometry qwen4_moe adds to the Qwen3.5 MoE hybrid (whose DeltaNet geometry Qwen35Params carries):
// Qwen Sparse Attention on the Indexed layers, the HCCount-stream hyper-connection residual around every sublayer, and the
// hashed n-gram embedding (PLE) injected before the PLELayers. Every field is resolved: defaults applied, layer kinds known.
type Qwen4Params struct {
	Indexed []bool // per decoder layer: Qwen Sparse Attention (else Gated DeltaNet)

	HCCount   int // residual streams
	HCLowrank int // rank of each hyper-connection's input mixer

	// The QSA indexer: IndexerHeads query heads and one key head of IndexerHeadDim, keys mean-pooled over blocks of
	// IndexerCompressRatio tokens, the top IndexerBudget/IndexerCompressRatio complete blocks chosen per query.
	IndexerHeads, IndexerHeadDim, IndexerBudget, IndexerCompressRatio int

	PLELayers     []int // zero-based decoder layers carrying the n-gram block, ascending; empty = none
	PLEEmbedDim   int   // the concatenated n-gram embedding's width
	PLEConvKernel int   // the dilated depthwise conv's kernel (its dilation is NgramSize)
	NgramSize     int   // largest n-gram order (orders 2..NgramSize are embedded)
	HeadsPerNgram int   // hashed embedding heads per order
	// NgramVocabBase is the lower bound of each head's prime table size; the table is padded to a multiple of NgramDivisor
	// rows, and a checkpoint may store it in NgramSplitParts row shards.
	NgramVocabBase, NgramDivisor, NgramSplitParts int
	NgramSeed                                     int64 // seeds the per-layer hash multipliers
	EOS                                           int   // pads the n-gram context and restarts it

	DeltaNetGateSigmoid bool // the DeltaNet gated norm's activation is sigmoid (else SiLU)
	MTPLayers           int  // multi-token-prediction layers the checkpoint ships (none are loaded)
}

// Validate checks the invariants transformers' Qwen4MoeTextConfig.validate_architecture enforces, for a decoder of
// numLayers layers whose attention rotates rotaryDim dims.
func (p *Qwen4Params) Validate(numLayers, rotaryDim int) error {
	switch {
	case len(p.Indexed) != numLayers:
		return fmt.Errorf("decoder(qwen4_moe): %d layer kinds for %d layers", len(p.Indexed), numLayers)
	case p.HCCount <= 1 || p.HCLowrank <= 0:
		return fmt.Errorf("decoder(qwen4_moe): hc_count %d must be >1 and hc_lowrank %d >0", p.HCCount, p.HCLowrank)
	case p.IndexerHeads <= 0 || p.IndexerHeadDim <= 0 || p.IndexerBudget <= 0 || p.IndexerCompressRatio <= 0:
		return fmt.Errorf("decoder(qwen4_moe): indexer geometry must be positive (heads %d, head_dim %d, budget %d, compress_ratio %d)",
			p.IndexerHeads, p.IndexerHeadDim, p.IndexerBudget, p.IndexerCompressRatio)
	case p.IndexerBudget%p.IndexerCompressRatio != 0:
		return fmt.Errorf("decoder(qwen4_moe): indexer_budget %d is not a multiple of indexer_compress_ratio %d", p.IndexerBudget, p.IndexerCompressRatio)
	case rotaryDim > p.IndexerHeadDim:
		return fmt.Errorf("decoder(qwen4_moe): the rotary width %d does not fit the indexer head dim %d", rotaryDim, p.IndexerHeadDim)
	case p.MTPLayers < 0:
		return fmt.Errorf("decoder(qwen4_moe): %d MTP layers", p.MTPLayers)
	}
	if len(p.PLELayers) == 0 {
		return nil
	}
	heads := p.NgramHeads()
	switch {
	case heads <= 0 || p.PLEEmbedDim <= 0 || p.PLEEmbedDim%heads != 0:
		return fmt.Errorf("decoder(qwen4_moe): ple_embed_dim %d does not split over %d n-gram heads", p.PLEEmbedDim, heads)
	case p.PLEConvKernel <= 0 || p.NgramVocabBase <= 1 || p.NgramDivisor <= 0 || p.NgramSplitParts <= 0:
		return fmt.Errorf("decoder(qwen4_moe): n-gram geometry must be positive (conv %d, vocab base %d, divisor %d, split parts %d)",
			p.PLEConvKernel, p.NgramVocabBase, p.NgramDivisor, p.NgramSplitParts)
	case p.EOS < 0:
		return fmt.Errorf("decoder(qwen4_moe): eos_token_id must be set when ple_layer_ids is (it pads the n-gram context)")
	}
	for i, l := range p.PLELayers {
		switch {
		case l < 0 || l >= numLayers || i > 0 && l <= p.PLELayers[i-1]:
			return fmt.Errorf("decoder(qwen4_moe): n-gram layers %v are not ascending decoder layers", p.PLELayers)
		case p.Indexed[l]:
			return fmt.Errorf("decoder(qwen4_moe): the n-gram embedding sits on layer %d (one-indexed), which is not a linear_attention layer", l+1)
		}
	}
	return nil
}

// NgramHeads is the n-gram embedding's head count over all orders.
func (p *Qwen4Params) NgramHeads() int { return (p.NgramSize - 1) * p.HeadsPerNgram }

// NgramHeadDim is one n-gram head's embedding width: a row of the n-gram table.
func (p *Qwen4Params) NgramHeadDim() int { return p.PLEEmbedDim / p.NgramHeads() }

// PLEIndex is layer's position among the n-gram layers, which seeds its hashes and picks its primes, or -1 when layer has
// no n-gram block.
func (p *Qwen4Params) PLEIndex(layer int) int {
	for i, l := range p.PLELayers {
		if l == layer {
			return i
		}
	}
	return -1
}

// NgramHeadVocabSizes is each n-gram head's table size for the n-gram layer at pleIndex: consecutive primes from
// NgramVocabBase up, each layer's heads continuing where the previous layer's stopped (Qwen4MoeTextNGramEmbedding).
func (p *Qwen4Params) NgramHeadVocabSizes(pleIndex int) []int {
	heads := p.NgramHeads()
	sizes := make([]int, 0, heads)
	skip := pleIndex * heads
	for n := p.NgramVocabBase; len(sizes) < heads; n++ {
		if !isPrime(n) {
			continue
		}
		if skip > 0 {
			skip--
			continue
		}
		sizes = append(sizes, n)
	}
	return sizes
}

// NgramTableRows is the n-gram table's row count at pleIndex: the heads' sizes summed, padded to a multiple of NgramDivisor.
func (p *Qwen4Params) NgramTableRows(pleIndex int) int {
	total := 0
	for _, s := range p.NgramHeadVocabSizes(pleIndex) {
		total += s
	}
	return (total + p.NgramDivisor - 1) / p.NgramDivisor * p.NgramDivisor
}

// NgramMultipliers is the odd per-position hash multipliers of the n-gram layer at pleIndex for a vocabulary of vocab
// tokens (Qwen4MoeTextNGramEmbedding's layer_multipliers): splitmix64 of the seeded position, bounded so a token id times
// its multiplier stays below 2^63.
func (p *Qwen4Params) NgramMultipliers(vocab, pleIndex int) []int64 {
	const gamma = 0x9E3779B97F4A7C15
	half := max(1, uint64(math.MaxInt64)/uint64(max(vocab, 1))/2)
	base := uint64(p.NgramSeed) + 10007*uint64(pleIndex)
	out := make([]int64, p.NgramSize)
	for i := range out {
		out[i] = int64(2*(splitmix64(base+gamma*uint64(i+1))%half) + 1)
	}
	return out
}

func splitmix64(v uint64) uint64 {
	v += 0x9E3779B97F4A7C15
	v = (v ^ v>>30) * 0xBF58476D1CE4E5B9
	v = (v ^ v>>27) * 0x94D049BB133111EB
	return v ^ v>>31
}

func isPrime(n int) bool {
	if n < 2 {
		return false
	}
	if n%2 == 0 {
		return n == 2
	}
	for d := 3; d*d <= n; d += 2 {
		if n%d == 0 {
			return false
		}
	}
	return true
}
