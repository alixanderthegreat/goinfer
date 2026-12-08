package wbuild

import (
	"bytes"
	"encoding/binary"
	"slices"
	"testing"

	"github.com/townsendmerino/aikit/v2/gguf"
)

// f32GGUF is a GGUF v3 holding only F32 tensors, no metadata: enough to exercise the scale lookup.
func f32GGUF(t *testing.T, tensors []struct {
	name string
	dims []uint64
	data []float32
}) *gguf.GGUFFile {
	t.Helper()
	var hdr, data bytes.Buffer
	le := binary.LittleEndian
	hdr.WriteString("GGUF")
	_ = binary.Write(&hdr, le, uint32(3))
	_ = binary.Write(&hdr, le, uint64(len(tensors)))
	_ = binary.Write(&hdr, le, uint64(0))
	for _, x := range tensors {
		_ = binary.Write(&hdr, le, uint64(len(x.name)))
		hdr.WriteString(x.name)
		_ = binary.Write(&hdr, le, uint32(len(x.dims)))
		for _, d := range x.dims {
			_ = binary.Write(&hdr, le, d)
		}
		_ = binary.Write(&hdr, le, uint32(0)) // F32
		_ = binary.Write(&hdr, le, uint64(data.Len()))
		_ = binary.Write(&data, le, x.data)
		for data.Len()%32 != 0 {
			data.WriteByte(0)
		}
	}
	for hdr.Len()%32 != 0 {
		hdr.WriteByte(0)
	}
	g, err := gguf.OpenGGUFBytes(append(hdr.Bytes(), data.Bytes()...))
	if err != nil {
		t.Fatal(err)
	}
	return g
}

// TestGGUFScales_scaleNames: the per-tensor scale is found under llama.cpp's name (blk.0.attn_q.scale) and under the
// appended one (blk.0.attn_q.weight.scale), and scaledRowDequantizer multiplies it into every row; without either, rows are as
// stored. A vector under the base name is not the weight's scale (gemma4's per-channel router scale sits there), and both names
// at once are refused: which one the file means cannot be told.
func TestGGUFScales_scaleNames(t *testing.T) {
	const name = "blk.0.attn_q.weight"
	w := []float32{1, 2, 3, 4, 5, 6}
	type tensor = struct {
		name string
		dims []uint64
		data []float32
	}
	for _, tc := range []struct {
		label   string
		extra   []tensor
		want    []float32
		has     bool
		refused bool
	}{
		{"llama.cpp name", []tensor{{"blk.0.attn_q.scale", []uint64{1}, []float32{0.5}}}, []float32{0.5, 1, 1.5, 2, 2.5, 3}, true, false},
		{"appended name", []tensor{{"blk.0.attn_q.weight.scale", []uint64{1}, []float32{2}}}, []float32{2, 4, 6, 8, 10, 12}, true, false},
		{"both names", []tensor{{"blk.0.attn_q.scale", []uint64{1}, []float32{0.5}}, {"blk.0.attn_q.weight.scale", []uint64{1}, []float32{2}}}, nil, true, true},
		{"no scale", nil, w, false, false},
		{"a vector under the base name", []tensor{{"blk.0.attn_q.scale", []uint64{3}, []float32{9, 9, 9}}}, w, false, false},
	} {
		g := f32GGUF(t, append([]tensor{{name, []uint64{3, 2}, w}}, tc.extra...))
		sc := newGGUFScales(g)
		if (sc.err != nil) != tc.refused {
			t.Errorf("%s: newGGUFScales err %v, want refused %v", tc.label, sc.err, tc.refused)
			continue
		}
		if has := sc.has(name); has != tc.has {
			t.Errorf("%s: has = %v, want %v", tc.label, has, tc.has)
		}
		if tc.refused {
			continue
		}
		dims, into, err := scaledRowDequantizer(sc, name)
		if err != nil || !slices.Equal(dims, []int{3, 2}) {
			t.Fatalf("%s: dims %v, %v", tc.label, dims, err)
		}
		got := make([]float32, 6)
		for r := range 2 {
			if err := into(r*3, got[r*3:(r+1)*3]); err != nil {
				t.Fatalf("%s: row %d: %v", tc.label, r, err)
			}
		}
		if !slices.Equal(got, tc.want) {
			t.Errorf("%s: rows %v, want %v", tc.label, got, tc.want)
		}
	}
}
