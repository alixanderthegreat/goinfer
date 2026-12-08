package wpack

import (
	"runtime"
	"sync"

	"github.com/townsendmerino/aikit/v2/linalg"
)

// int4Group is Int4FromInt8's group size: the f16 scale every 32 columns that the int4 GEMV reads.
const int4Group = 32

// Int4Bytes is what an int4 copy of an n x k table takes on the device: the nibbles and an f16 scale per 32 columns.
func Int4Bytes(n, k int) int64 { return int64(n)*int64(k)/2 + int64(n)*int64(k/int4Group)*2 }

// Int4FromInt8 quantizes an int8 table (k a multiple of 32) to int4 in groups of 32, row by row on up to 16 workers, so the host
// never holds the table in f32. Each row comes out as quantizing its dequantized f32 row would make it.
func Int4FromInt8(src *linalg.WeightMat) linalg.WeightMat {
	var (
		n, k           = src.Rows(), src.Cols()
		bpr, gpr       = k / 2, k / int4Group
		packed, scales = make([]byte, n*bpr), make([]float32, n*gpr)
		workers        = max(1, min(runtime.NumCPU(), 16))
		wg             sync.WaitGroup
	)
	for wkr := range workers {
		op := func() {
			row := make([]float32, k)
			for i := wkr; i < n; i += workers {
				src.Row(i, row)
				linalg.QuantizeGroupInt4Row(row, k, int4Group, packed[i*bpr:(i+1)*bpr], scales[i*gpr:(i+1)*gpr])
			}
		}
		wg.Go(op)
	}
	wg.Wait()
	q, ok := linalg.WrapInt4(packed, linalg.F32ToF16Scales(scales), n, k, int4Group, linalg.LayoutCanonical)
	if !ok {
		panic("wpack: WrapInt4 declined the canonical layout")
	}
	return q
}
