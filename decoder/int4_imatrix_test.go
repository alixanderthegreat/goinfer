package decoder

import (
	"slices"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/imatrix"
)

// TestInt4Imatrix_refusesWhatItDoesNotCover: the option is refused, not ignored, off an int4 load from a .gguf with
// DirectLoad; empty, it is no lookup at all.
func TestInt4Imatrix_refusesWhatItDoesNotCover(t *testing.T) {
	if f, err := int4ImportanceOf("m.gguf", Options{}); f != nil || err != nil {
		t.Errorf("empty: %v, %v", f != nil, err)
	}
	for name, tc := range map[string]struct {
		dir  string
		opts Options
		want string
	}{
		"int8":         {"m.gguf", Options{Int4Imatrix: "x", Quant: "int8", DirectLoad: true}, "int4"},
		"safetensors":  {"ckpt", Options{Int4Imatrix: "x", Quant: "int4", DirectLoad: true}, ".gguf"},
		"sidecar":      {"m.gguf", Options{Int4Imatrix: "x", Quant: "int4"}, "DirectLoad"},
		"missing file": {"m.gguf", Options{Int4Imatrix: t.TempDir() + "/none.gguf", Quant: "int4", DirectLoad: true}, "Int4Imatrix"},
	} {
		if _, err := int4ImportanceOf(tc.dir, tc.opts); err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("%s: %v, want an error naming %q", name, err, tc.want)
		}
	}
}

// TestInt4Imatrix_lookup: a single-matrix entry of the asked width gives its mean squared activation; an expert stack
// (several matrices), a width mismatch and an unknown name give nil, so those tensors keep the default int4.
func TestInt4Imatrix_lookup(t *testing.T) {
	f := &imatrix.File{Entries: []*imatrix.Entry{
		{Name: "blk.0.attn_q.weight", NPerRow: 4, NMat: 1, Sum2: []float32{2, 4, 6, 8}, Counts: []float32{2}},
		{Name: "blk.0.ffn_down_exps.weight", NPerRow: 2, NMat: 2, Sum2: []float32{1, 1, 1, 1}, Counts: []float32{1, 1}},
	}}
	look := int4ImportanceLookup(f)
	if got := look("blk.0.attn_q.weight", 4); !slices.Equal(got, []float32{1, 2, 3, 4}) {
		t.Errorf("single matrix: %v", got)
	}
	for _, c := range []struct {
		name string
		cols int
	}{{"blk.0.attn_q.weight", 8}, {"blk.0.ffn_down_exps.weight", 2}, {"blk.9.attn_q.weight", 4}} {
		if got := look(c.name, c.cols); got != nil {
			t.Errorf("%s at %d: %v, want nil", c.name, c.cols, got)
		}
	}
}
