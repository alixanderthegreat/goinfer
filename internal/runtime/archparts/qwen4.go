package archparts

import (
	"encoding/binary"
	"hash/crc32"
	"math"

	"github.com/townsendmerino/aikit/v2/linalg"
	"github.com/townsendmerino/aikit/v2/safetensors"
)

// Qwen4Params carries Qwen4-MoE's (model_type qwen4_moe / qwen4_moe_text) architecture parameters:
// 4-stream gated residual hyper-connections, QSA block-sparse attention indexer, PLE n-gram embedding,
// and GDN output-gate activation.
type Qwen4Params struct {
	HCCount              int
	HCLowrank            int
	PLELayerIDs          []int // 1-indexed layer ids with PLE (e.g. [2] -> layer index 1)
	PLEEmbedDim          int
	PLEConvKernelSize    int
	NgramSize            int
	HeadsPerNgram        int
	NgramVocabSizeBase   int
	NgramVocabDivisor    int
	Seed                 int
	IndexerNHeads        int
	IndexerKVHeads       int
	IndexerHeadDim       int
	IndexerBudget        int
	IndexerCompressRatio int
	OutputGateSigmoid    bool // true when output_gate_type == "sigmoid", false for "silu"
	EOSTokenID           int
}

// PLEIndexOf returns the 0-based PLE layer index for 0-based decoder layer l, or -1 if layer l has no PLE.
func (p *Qwen4Params) PLEIndexOf(l int) int {
	for idx, id := range p.PLELayerIDs {
		if id == l+1 {
			return idx
		}
	}
	return -1
}

// Qwen4GatedResidualWeights holds one Qwen4MoeTextGatedResidual module's weights.
// BlockInject is empty on the final model.hyper_connection_mixer (use_combine=false).
type Qwen4GatedResidualWeights struct {
	HCNorm       []float32        // [hc_count * hidden]
	InputMixDown linalg.WeightMat // [hc_lowrank, hc_count * hidden]
	InputMixUp   linalg.WeightMat // [hc_count * hidden, hc_lowrank]
	BlockInject  linalg.WeightMat // [hc_count, hc_count * hidden] (empty for final mixer)
}

// Qwen4QSAIndexerWeights holds a full/indexed attention layer's QSA indexer weights.
type Qwen4QSAIndexerWeights struct {
	IndexQKProj linalg.WeightMat // [(indexer_n_heads + indexer_kv_heads) * indexer_head_dim, hidden]
	QLayerNorm  []float32        // [indexer_head_dim]
	KLayerNorm  []float32        // [indexer_head_dim]
}

// Qwen4NgramShard describes one contiguous row range of a disk-paged PLE n-gram embedding table
// backed either by a memory-mapped safetensors tensor (Tensor.SubF32) or by a memory-mapped GGUF
// RowDequantizer closure (RowInto, with optional Scale for FP8 tables) so multi-GB n-gram tables
// are demand-paged without loading the table into RAM.
type Qwen4NgramShard struct {
	Tensor   safetensors.Tensor
	RowInto  func(start int, dst []float32) error
	Scale    float32
	RowStart int64
	Rows     int64
	Cols     int
}

// Qwen4PLEWeights holds one Qwen4MoeTextPLELayer's weights and n-gram lookup state.
type Qwen4PLEWeights struct {
	KeyProj          linalg.WeightMat // [hc_count * hidden, ple_embed_dim]
	ValueProj        linalg.WeightMat // [hidden, ple_embed_dim]
	NormKey          []float32        // [hc_count * hidden]
	NormQuery        []float32        // [hc_count * hidden]
	NormConv         []float32        // [hc_count * hidden]
	Conv1D           []float32        // [hc_count * hidden * ple_conv_kernel_size]
	LayerMultipliers []int64          // [ngram_size]
	HeadVocabSizes   []int64          // [ngram_heads]
	HeadOffsets      []int64          // [ngram_heads]
	HeadDim          int              // ple_embed_dim / ngram_heads
	NgramRows        int              // total rows in NgramTable (when in-memory)
	NgramTable       []float32        // [NgramRows * HeadDim] when small/in-memory; nil when disk-paged
	DiskShards       []Qwen4NgramShard
	SourceShards     []Qwen4SourceShard // a .giw's record of DiskShards, until the load opens them (wbuild.OpenQwen4SourceTable)
}

// Qwen4SourceShard names one row block of an n-gram table that a .giw leaves in its source checkpoint: the tensor, its
// shape, and Sum, a checksum of its first and last values, which tells the checkpoint the bundle was built from from another.
type Qwen4SourceShard struct {
	Dir  string // the checkpoint directory's base name; the directory sits beside the bundle
	Name string
	Rows int64
	Cols int
	Sum  uint32
}

// SourceShard is sh as a bundle records it.
func (sh *Qwen4NgramShard) SourceShard(dir string) (Qwen4SourceShard, error) {
	out := Qwen4SourceShard{Dir: dir, Name: sh.Tensor.Name, Rows: sh.Rows, Cols: sh.Cols}
	n := sh.Tensor.Elements()
	span := min(n, 1024)
	for _, at := range []int{0, n - span} {
		vals, err := sh.Tensor.SubF32(at, span)
		if err != nil {
			return out, err
		}
		var b [4]byte
		for _, v := range vals {
			binary.LittleEndian.PutUint32(b[:], math.Float32bits(v))
			out.Sum = crc32.Update(out.Sum, crc32.IEEETable, b[:])
		}
	}
	return out, nil
}

// Qwen4LayerWeights holds the Qwen4-specific weights for one decoder layer (hyper-connections,
// optional QSA indexer on full-attention layers, optional PLE layer).
type Qwen4LayerWeights struct {
	AttnHC  Qwen4GatedResidualWeights
	MLPHC   Qwen4GatedResidualWeights
	Indexer *Qwen4QSAIndexerWeights
	PLE     *Qwen4PLEWeights
}

// Qwen4HeadWeights holds the model-level final hyper-connection mixer and per-layer Qwen4 weights
// (kept behind Architecture.Qwen4Head so Weights and LayerWeights stay at zero added bytes).
type Qwen4HeadWeights struct {
	FinalMixer Qwen4GatedResidualWeights
	Layers     []*Qwen4LayerWeights
}

// PagesFromSource reports whether any layer's n-gram table is read from the source mapping after the load (DiskShards),
// so the mapping must stay open. A nil head pages nothing.
func (h *Qwen4HeadWeights) PagesFromSource() bool {
	if h == nil {
		return false
	}
	for _, ql := range h.Layers {
		if ql != nil && ql.PLE != nil && len(ql.PLE.DiskShards) > 0 {
			return true
		}
	}
	return false
}
