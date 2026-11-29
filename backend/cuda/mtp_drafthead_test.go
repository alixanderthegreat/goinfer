//go:build cuda

package cuda

import (
	"slices"
	"testing"

	"github.com/townsendmerino/aikit/linalg"
)

// TestDraftHeadInt4_matchesWholeQuantize holds the draft head's row-by-row, many-worker quantization to quantizing the int8 table's
// f32 rows in one go, byte for byte, and its size to what the device copy takes.
func TestDraftHeadInt4_matchesWholeQuantize(t *testing.T) {
	const n, k = 67, 96 // rows not a multiple of the workers, three groups a row
	f := make([]float32, n*k)
	for i := range f {
		f[i] = float32((i*7919)%201-100) / 37
	}
	q8, s8 := linalg.QuantizeRowsInt8(f, n, k)
	src := linalg.WrapInt8(q8, s8, n, k, false)

	got := draftHeadInt4(&src)
	deq := make([]float32, n*k)
	for i := range n {
		src.Row(i, deq[i*k:(i+1)*k])
	}
	want := linalg.QuantizeInt4(deq, n, k, 32)

	gq, gs, gg, gok := got.Int4F16()
	wq, ws, wg, wok := want.Int4F16()
	if !gok || !wok || gg != wg || !slices.Equal(gq, wq) || !slices.Equal(gs, ws) {
		t.Fatalf("draft head int4 differs from a whole-table quantize (group %d vs %d, ok %v %v)", gg, wg, gok, wok)
	}
	if b, want := draftHeadInt4Bytes(n, k), int64(len(gq)+2*len(gs)); b != want {
		t.Fatalf("draftHeadInt4Bytes(%d, %d) = %d, the copy is %d bytes", n, k, b, want)
	}
}
