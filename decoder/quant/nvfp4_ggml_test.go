package quant

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

// ggmlNVFP4Row decodes ggml NVFP4 blocks the way ggml does (dequantize_row_nvfp4): the scale byte as unsigned e4m3
// times 0.5 (0 and 0x7F as zero), the E2M1 values doubled, element j in byte j's low nibble and j+8 in its high.
func ggmlNVFP4Row(raw []byte, in int) []float32 {
	kv := [16]float32{0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12}
	out := make([]float32, in)
	for b := range in / 64 {
		blk := raw[b*36 : (b+1)*36]
		for s := range 4 {
			var d float32
			if x := blk[s]; x != 0 && x != 0x7F {
				d = FP8E4M3Table[x&0x7F] * 0.5
			}
			for j := range 8 {
				q := blk[4+8*s+j]
				out[b*64+16*s+j] = d * kv[q&0x0F]
				out[b*64+16*s+j+8] = d * kv[q>>4]
			}
		}
	}
	return out
}

func TestNVFP4ToGGMLBlocks_decodesAsTheWriterMeant(t *testing.T) {
	r := rand.New(rand.NewPCG(9, 10))
	const in = 192
	for trial := range 10 {
		src := randRow(r, in, trial%2 == 1)
		imp := make([]float32, in)
		for i := range imp {
			imp[i] = float32(r.Float64())
		}
		packed, scales := make([]byte, in/2), make([]byte, in/16)
		if err := NVFP4QuantizeRow(src, imp, 1, packed, scales); err != nil {
			t.Fatal(err)
		}
		dst := make([]byte, in/64*36)
		if err := NVFP4ToGGMLBlocks(packed, scales, in, dst); err != nil {
			t.Fatal(err)
		}
		sc := make([]float32, len(scales))
		for i, b := range scales {
			sc[i] = FP8E4M3Table[b]
		}
		want := make([]float32, in)
		if err := NVFP4DequantRow(packed, sc, 1, in, want); err != nil {
			t.Fatal(err)
		}
		if got := ggmlNVFP4Row(dst, in); !slices.EqualFunc(got, want, func(a, b float32) bool { return a == b || (a == 0 && b == 0) }) {
			t.Fatalf("trial %d: ggml decode\n%v\nwant\n%v", trial, got, want)
		}
	}
	// The hand block from the writer's spec, four times over: scales first, then j|j+8 nibble pairs.
	row := slices.Repeat(handBlock, 4)
	packed, scales := make([]byte, 32), make([]byte, 4)
	if err := NVFP4QuantizeRow(row, nil, 1, packed, scales); err != nil {
		t.Fatal(err)
	}
	dst := make([]byte, 36)
	if err := NVFP4ToGGMLBlocks(packed, scales, 64, dst); err != nil {
		t.Fatal(err)
	}
	// handBlock's nibbles in element order: 0 1 2 3 4 5 6 7 | 9 A B C D E F 0.
	wantSub := []byte{0x90, 0xA1, 0xB2, 0xC3, 0xD4, 0xE5, 0xF6, 0x07}
	if !slices.Equal(dst[:4], []byte{0x40, 0x40, 0x40, 0x40}) || !slices.Equal(dst[4:12], wantSub) || !slices.Equal(dst[28:36], wantSub) {
		t.Errorf("hand block as ggml: % x", dst)
	}
	if math.IsNaN(float64(ggmlNVFP4Row(dst, 64)[0])) {
		t.Error("NaN")
	}
}

func TestNVFP4ToGGMLBlocks_refuses(t *testing.T) {
	for _, tc := range []struct {
		name             string
		in, np, ns, ndst int
		sub              string
	}{
		{"width 48", 48, 24, 3, 27, "not a positive multiple of 64"},
		{"zero", 0, 0, 0, 0, "not a positive multiple of 64"},
		{"short packed", 64, 31, 4, 36, "31 packed bytes and 4 scales"},
		{"short scales", 64, 32, 3, 36, "32 packed bytes and 3 scales"},
		{"short dst", 64, 32, 4, 35, "dst of 35 bytes, want 36"},
	} {
		err := NVFP4ToGGMLBlocks(make([]byte, tc.np), make([]byte, tc.ns), tc.in, make([]byte, tc.ndst))
		wantErr(t, tc.name, err, tc.sub)
	}
}

// TestNVFP4ScaleName: llama.cpp names an NVFP4 tensor's per-tensor F32 scale by swapping its ".weight" for ".scale"
// (convert_hf_to_gguf's _repack_nvfp4; the loader's tn(..., "scale", i)), not by appending (#29).
func TestNVFP4ScaleName(t *testing.T) {
	for in, want := range map[string]string{
		"blk.0.attn_q.weight":         "blk.0.attn_q.scale",
		"blk.12.ffn_down.weight":      "blk.12.ffn_down.scale",
		"blk.64.nextn.eh_proj.weight": "blk.64.nextn.eh_proj.scale",
		"output.weight":               "output.scale",
		"no_suffix":                   "no_suffix.scale",
	} {
		if got := NVFP4ScaleName(in); got != want {
			t.Errorf("NVFP4ScaleName(%q) = %q, want %q", in, got, want)
		}
	}
}
