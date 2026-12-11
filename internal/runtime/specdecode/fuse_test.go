package specdecode

import (
	"context"
	"slices"
	"testing"
)

// recordingDrafter keeps the rows FuseContext was handed.
type recordingDrafter struct{ rows [][]float32 }

func (d *recordingDrafter) FuseContext(rows [][]float32) ([][]float32, error) {
	d.rows = append(d.rows, rows...)
	return rows, nil
}
func (d *recordingDrafter) ExtendContext([][]float32) error                { return nil }
func (d *recordingDrafter) ContextLen() int                                { return len(d.rows) }
func (d *recordingDrafter) TruncateContext(int)                            {}
func (d *recordingDrafter) DraftBlock(in [][]float32) ([][]float32, error) { return in, nil }
func (d *recordingDrafter) DraftTokens([][]float32) ([]int, error)         { return nil, nil }

// TestFuseCaptures_tapWidths: each tap's row width is its length over the pass's rows, so taps of different widths (a Qwen4-MoE
// last-layer tap is its hc streams) join row by row; only the first n of the pass's rows are fused; a tap that is not whole rows
// of the pass is an error; no taps fuse empty rows, one per fused row.
func TestFuseCaptures_tapWidths(t *testing.T) {
	ctx := context.Background()
	// A pass of 3 rows: an input tap 2 wide and a stream tap 4 wide. Row i's floats are 10*i+column.
	in := []float32{0, 1, 10, 11, 20, 21}
	streams := []float32{0, 1, 2, 3, 10, 11, 12, 13, 20, 21, 22, 23}
	d := &recordingDrafter{}
	if err := fuseCaptures(ctx, d, [][]float32{in, streams}, 3, 2); err != nil {
		t.Fatal(err)
	}
	want := [][]float32{{0, 1, 0, 1, 2, 3}, {10, 11, 10, 11, 12, 13}}
	if !slices.EqualFunc(d.rows, want, slices.Equal[[]float32]) {
		t.Errorf("fused %v, want %v", d.rows, want)
	}
	if err := fuseCaptures(ctx, &recordingDrafter{}, [][]float32{in, streams[:11]}, 3, 2); err == nil {
		t.Error("a tap of 11 floats over a 3-row pass fused")
	}
	if err := fuseCaptures(ctx, &recordingDrafter{}, [][]float32{in}, 3, 4); err == nil {
		t.Error("fused 4 rows of a 3-row pass")
	}
	d = &recordingDrafter{}
	if err := fuseCaptures(ctx, d, nil, 3, 3); err != nil || len(d.rows) != 3 || len(d.rows[0]) != 0 {
		t.Errorf("no taps: %d rows (%v), want 3 empty", len(d.rows), err)
	}
}
