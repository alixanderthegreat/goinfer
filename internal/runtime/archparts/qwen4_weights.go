package archparts

import (
	"fmt"
	"math"
	"sort"

	"github.com/townsendmerino/aikit/linalg"
)

// Qwen4HC is one hyper-connection's weights: the grouped (1+w) RMSNorm over the HCCount streams, the low-rank input mixer
// (Down, then Up), and the per-stream injection weights (Inject; zero on the final mixer, which injects nothing).
type Qwen4HC struct {
	Norm   []float32        // [HCCount*hidden]
	Down   linalg.WeightMat // [HCLowrank, HCCount*hidden]
	Up     linalg.WeightMat // [HCCount*hidden, HCLowrank]
	Inject linalg.WeightMat // [HCCount, HCCount*hidden]
}

// Qwen4LayerWeights holds a qwen4_moe layer's tensors beyond the Qwen3.5 hybrid's: its two hyper-connections, the Qwen Sparse
// Attention indexer (QSA layers only) and the n-gram block (the PLE layers only, else nil).
type Qwen4LayerWeights struct {
	AttnHC, MLPHC Qwen4HC

	IndexQK                linalg.WeightMat // [(IndexerHeads+1)*IndexerHeadDim, hidden]: the query heads, then the one key head
	IndexQNorm, IndexKNorm []float32        // [IndexerHeadDim] each, (1+w)

	PLE *Qwen4PLEWeights
}

// Qwen4PLEWeights is one n-gram block: the key and value projections of the concatenated n-gram embedding, the three grouped
// (1+w) norms, the dilated depthwise conv, and the hashed table it reads.
type Qwen4PLEWeights struct {
	KeyProj   linalg.WeightMat // [HCCount*hidden, PLEEmbedDim]
	ValueProj linalg.WeightMat // [hidden, PLEEmbedDim]
	NormKey   []float32        // [HCCount*hidden]
	NormQuery []float32        // [HCCount*hidden]
	NormConv  []float32        // [HCCount*hidden]
	Conv      []float32        // [HCCount*hidden, PLEConvKernel]
	Table     *NgramTable
}

// Qwen4Weights is the model-level part: the final hyper-connection mixer that feeds the LM head (in place of a final norm).
type Qwen4Weights struct {
	Final Qwen4HC
}

// NgramTable is a hashed n-gram embedding table stored as row shards, each a view of its checkpoint tensor's bytes (a mapped
// file's, in place) as f32 or as bf16 bit patterns. Row widens one row on demand, so a table far larger than memory is never
// held, or widened, as a whole. Row is safe for concurrent use.
type NgramTable struct {
	dim    int
	starts []int // starts[i] is shard i's first row; starts[len(shards)] is the row count
	shards []NgramShard
}

// NgramShard is one shard's rows, row-major: F32 when the tensor is f32, else BF16's raw bit patterns.
type NgramShard struct {
	F32  []float32
	BF16 []uint16
}

func (s *NgramShard) elems() int { return len(s.F32) + len(s.BF16) }

// NewNgramTable is a table of dim-wide rows over shards, in order.
func NewNgramTable(dim int, shards []NgramShard) (*NgramTable, error) {
	if dim <= 0 || len(shards) == 0 {
		return nil, fmt.Errorf("n-gram table: %d shards at width %d", len(shards), dim)
	}
	t := &NgramTable{dim: dim, starts: make([]int, len(shards)+1), shards: shards}
	for i := range shards {
		n := shards[i].elems()
		if n == 0 || n%dim != 0 || len(shards[i].F32) > 0 && len(shards[i].BF16) > 0 {
			return nil, fmt.Errorf("n-gram table: shard %d holds %d values, not whole rows of %d in one type", i, n, dim)
		}
		t.starts[i+1] = t.starts[i] + n/dim
	}
	return t, nil
}

// Rows is the table's row count over all shards; 0 for the zero table.
func (t *NgramTable) Rows() int {
	if len(t.starts) == 0 {
		return 0
	}
	return t.starts[len(t.starts)-1]
}

// Dim is a row's width.
func (t *NgramTable) Dim() int { return t.dim }

// Row fills dst ([Dim]) with row r of the table.
func (t *NgramTable) Row(r int, dst []float32) error {
	if r < 0 || r >= t.Rows() || len(dst) != t.dim {
		return fmt.Errorf("n-gram table: row %d of %d into %d floats (width %d)", r, t.Rows(), len(dst), t.dim)
	}
	i := sort.SearchInts(t.starts, r+1) - 1
	off := (r - t.starts[i]) * t.dim
	if sh := &t.shards[i]; sh.F32 != nil {
		copy(dst, sh.F32[off:off+t.dim])
	} else {
		for j, b := range sh.BF16[off : off+t.dim] {
			dst[j] = math.Float32frombits(uint32(b) << 16)
		}
	}
	return nil
}
