package archparts

import (
	"fmt"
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

// NgramTable reads rows of a hashed n-gram embedding table that is stored as row shards. Each shard's rows are read on demand
// through its reader, so a table far larger than memory (a checkpoint's mapped shards) is never held as one slice. Row is
// safe for concurrent use when every reader is.
type NgramTable struct {
	dim    int
	starts []int // starts[i] is shard i's first row; starts[len(reads)] is the row count
	reads  []func(row int, dst []float32) error
}

// NewNgramTable is a table of dim-wide rows over shards holding rows[i] rows each, in order; reads[i] fills dst with row r of
// shard i (0 ≤ r < rows[i]).
func NewNgramTable(dim int, rows []int, reads []func(row int, dst []float32) error) (*NgramTable, error) {
	if dim <= 0 || len(rows) == 0 || len(rows) != len(reads) {
		return nil, fmt.Errorf("n-gram table: %d shards with %d readers at width %d", len(rows), len(reads), dim)
	}
	t := &NgramTable{dim: dim, starts: make([]int, len(rows)+1), reads: reads}
	for i, n := range rows {
		if n <= 0 {
			return nil, fmt.Errorf("n-gram table: shard %d has %d rows", i, n)
		}
		t.starts[i+1] = t.starts[i] + n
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
	return t.reads[i](r-t.starts[i], dst)
}
