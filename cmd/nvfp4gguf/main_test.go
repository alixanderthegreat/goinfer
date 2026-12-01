package main

import (
	"bytes"
	"encoding/binary"
	"io"
	"math"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"

	"github.com/townsendmerino/aikit/embed"
	"github.com/townsendmerino/goinfer/decoder/quant"
	"github.com/townsendmerino/goinfer/internal/runtime/ggufrw"
	"github.com/townsendmerino/goinfer/internal/runtime/imatrix"
)

func bf16Bytes(v []float32) []byte {
	var b []byte
	for _, x := range v {
		b = binary.LittleEndian.AppendUint16(b, uint16(math.Float32bits(x)>>16))
	}
	return b
}

func bf16Round(v []float32) []float32 {
	out := make([]float32, len(v))
	for i, x := range v {
		out[i] = math.Float32frombits(math.Float32bits(x) &^ 0xFFFF)
	}
	return out
}

func f32Bytes(v []float32) []byte {
	var b []byte
	for _, x := range v {
		b = binary.LittleEndian.AppendUint32(b, math.Float32bits(x))
	}
	return b
}

func randVals(r *rand.Rand, n int) []float32 {
	v := make([]float32, n)
	for i := range v {
		v[i] = float32(r.NormFloat64() * 0.05)
	}
	return v
}

// source builds a small GGUF: two weights to quantize, one too narrow to, an embedding and a norm to keep.
func source(t *testing.T) (*ggufrw.File, map[string][]float32) {
	t.Helper()
	r := rand.New(rand.NewPCG(11, 12))
	vals := map[string][]float32{
		"token_embd.weight":      randVals(r, 128*3),
		"output.weight":          randVals(r, 256*3),
		"blk.0.attn_norm.weight": randVals(r, 128),
		"blk.0.ffn_up.weight":    randVals(r, 128*5),
		"blk.0.attn_qkv.weight":  randVals(r, 192*2),
		"blk.0.ssm_alpha.weight": randVals(r, 128*2),
		"blk.0.attn_k.weight":    randVals(r, 48*2),
	}
	vals["blk.0.ffn_up.weight"][37] = 3 // a loud value in a column the imatrix calls loud
	le := binary.LittleEndian
	str := func(b []byte, s string) []byte { return append(le.AppendUint64(b, uint64(len(s))), s...) }
	kv := str(nil, "general.architecture")
	kv = le.AppendUint32(kv, 8)
	kv = str(kv, "qwen35")
	src := &ggufrw.File{Version: 3, KVCount: 1, KVRaw: kv, Alignment: 32}
	out := func(name string, dims []uint64, typ uint32, data []byte) ggufrw.Out {
		return ggufrw.Out{Name: name, Dims: dims, Type: typ, Size: uint64(len(data)), Write: func(w io.Writer) error {
			_, err := w.Write(data)
			return err
		}}
	}
	var buf bytes.Buffer
	err := ggufrw.Write(&buf, src, []ggufrw.Out{
		out("token_embd.weight", []uint64{128, 3}, ggufrw.TypeBF16, bf16Bytes(vals["token_embd.weight"])),
		out("output.weight", []uint64{256, 3}, ggufrw.TypeBF16, bf16Bytes(vals["output.weight"])),
		out("blk.0.attn_norm.weight", []uint64{128}, ggufrw.TypeF32, f32Bytes(vals["blk.0.attn_norm.weight"])),
		out("blk.0.ffn_up.weight", []uint64{128, 5}, ggufrw.TypeBF16, bf16Bytes(vals["blk.0.ffn_up.weight"])),
		out("blk.0.attn_qkv.weight", []uint64{192, 2}, ggufrw.TypeF32, f32Bytes(vals["blk.0.attn_qkv.weight"])),
		out("blk.0.ssm_alpha.weight", []uint64{128, 2}, ggufrw.TypeBF16, bf16Bytes(vals["blk.0.ssm_alpha.weight"])),
		out("blk.0.attn_k.weight", []uint64{48, 2}, ggufrw.TypeBF16, bf16Bytes(vals["blk.0.attn_k.weight"])),
	})
	if err != nil {
		t.Fatal(err)
	}
	g, err := ggufrw.Parse(bytes.NewReader(buf.Bytes()), int64(buf.Len()))
	if err != nil {
		t.Fatal(err)
	}
	for _, n := range []string{"token_embd.weight", "output.weight", "blk.0.ffn_up.weight", "blk.0.ssm_alpha.weight", "blk.0.attn_k.weight"} {
		vals[n] = bf16Round(vals[n])
	}
	return g, vals
}

func rewriteToGGUF(t *testing.T, imp *imatrix.File, head string) (*embed.GGUFFile, string) {
	t.Helper()
	src, _ := source(t)
	var out, log bytes.Buffer
	if err := rewrite(src, imp, &out, head, 3, &log); err != nil {
		t.Fatal(err)
	}
	g, err := embed.OpenGGUFBytes(out.Bytes())
	if err != nil {
		t.Fatal(err)
	}
	return g, log.String()
}

// expected is what the writer gives for one weight, decoded, at its global scale.
func expected(t *testing.T, w []float32, in int, importance []float32) ([]float32, []byte) {
	t.Helper()
	var amax float32
	for _, v := range w {
		amax = max(amax, float32(math.Abs(float64(v))))
	}
	global := quant.NVFP4TensorGlobalScale(amax)
	var all []float32
	var allScales []byte
	for r := range len(w) / in {
		p, s := make([]byte, in/2), make([]byte, in/16)
		if err := quant.NVFP4QuantizeRow(w[r*in:(r+1)*in], importance, global, p, s); err != nil {
			t.Fatal(err)
		}
		sc := make([]float32, len(s))
		for i, b := range s {
			sc[i] = quant.FP8E4M3Table[b]
		}
		row := make([]float32, in)
		if err := quant.NVFP4DequantRow(p, sc, global, in, row); err != nil {
			t.Fatal(err)
		}
		all = append(all, row...)
		allScales = append(allScales, s...)
	}
	return all, allScales
}

func scaled(t *testing.T, g *embed.GGUFFile, name string) []float32 {
	t.Helper()
	_, w, err := g.Tensor(name)
	if err != nil {
		t.Fatal(err)
	}
	_, s, err := g.Tensor(quant.NVFP4ScaleName(name))
	if err != nil || len(s) != 1 {
		t.Fatalf("%s: %v %v", quant.NVFP4ScaleName(name), s, err)
	}
	if g.Has(name + ".scale") {
		t.Errorf("%s.scale: the scale goes under llama.cpp's name, %s (#29)", name, quant.NVFP4ScaleName(name))
	}
	for i := range w {
		w[i] *= s[0]
	}
	return w
}

func near(a, b []float32) bool {
	return slices.EqualFunc(a, b, func(x, y float32) bool { return math.Abs(float64(x-y)) <= 1e-6*math.Abs(float64(y))+1e-12 })
}

func TestRewrite_standardRecipe(t *testing.T) {
	g, log := rewriteToGGUF(t, nil, headBF16)
	_, vals := source(t)
	if a, ok := g.Str("general.architecture"); !ok || a != "qwen35" {
		t.Errorf("metadata: architecture %q %v", a, ok)
	}
	if !strings.Contains(log, "2 tensors quantized, 5 kept") {
		t.Errorf("log: %s", log)
	}
	for name, in := range map[string]int{"blk.0.ffn_up.weight": 128, "blk.0.attn_qkv.weight": 192} {
		want, _ := expected(t, vals[name], in, nil)
		if got := scaled(t, g, name); !near(got, want) {
			t.Errorf("%s: loads as\n%v\nwant\n%v", name, got, want)
		}
	}
	// Kept tensors come through exactly; the narrow projection and ssm_alpha stay as they were.
	for _, name := range []string{"token_embd.weight", "output.weight", "blk.0.attn_norm.weight", "blk.0.ssm_alpha.weight", "blk.0.attn_k.weight"} {
		if g.Has(quant.NVFP4ScaleName(name)) || g.Has(name+".scale") {
			t.Errorf("%s was quantized", name)
		}
		_, got, err := g.Tensor(name)
		if err != nil || !slices.Equal(got, vals[name]) {
			t.Errorf("%s: kept as %v (%v), want %v", name, got[:4], err, vals[name][:4])
		}
	}
}

func TestRewrite_importanceFromTheImatrix(t *testing.T) {
	_, vals := source(t)
	loud := make([]float32, 128)
	for i := range loud {
		loud[i] = 1
	}
	loud[37] = 1e4
	imp := &imatrix.File{Entries: []*imatrix.Entry{
		{Name: "blk.0.attn_qkv.weight", NPerRow: 64, NMat: 1, Sum2: make([]float32, 64), Counts: []float32{1}}, // wrong width: unused
		{Name: "blk.0.ffn_up.weight", NPerRow: 128, NMat: 1, Sum2: loud, Counts: []float32{1}},
	}}
	g, log := rewriteToGGUF(t, imp, headBF16)
	if !strings.Contains(log, "1 quantized without importance") || !strings.Contains(log, "blk.0.ffn_up.weight [5,128] nvfp4") {
		t.Errorf("log: %s", log)
	}
	want, scales := expected(t, vals["blk.0.ffn_up.weight"], 128, loud)
	if got := scaled(t, g, "blk.0.ffn_up.weight"); !near(got, want) {
		t.Errorf("ffn_up with importance: loads as\n%v\nwant\n%v", got, want)
	}
	_, std := expected(t, vals["blk.0.ffn_up.weight"], 128, nil)
	if slices.Equal(scales, std) {
		t.Error("the loud column's importance changed no block scale; the test does not exercise the search")
	}
	wantQKV, _ := expected(t, vals["blk.0.attn_qkv.weight"], 192, nil)
	if got := scaled(t, g, "blk.0.attn_qkv.weight"); !near(got, wantQKV) {
		t.Error("attn_qkv: an imatrix entry of the wrong width should leave the standard recipe")
	}
}

func TestRewrite_headQ6K(t *testing.T) {
	_, vals := source(t)
	loud := make([]float32, 256)
	for i := range loud {
		loud[i] = 1
	}
	loud[100] = 1e4
	imp := &imatrix.File{Entries: []*imatrix.Entry{{Name: "output.weight", NPerRow: 256, NMat: 1, Sum2: loud, Counts: []float32{1}}}}
	for _, tc := range []struct {
		imp     *imatrix.File
		wantImp string
	}{{nil, "importance false"}, {imp, "importance true"}} {
		g, log := rewriteToGGUF(t, tc.imp, headQ6K)
		if !strings.Contains(log, "3 tensors quantized, 4 kept") || !strings.Contains(log, "output.weight [3,256] q6_k "+tc.wantImp) {
			t.Errorf("log: %s", log)
		}
		if g.Has("output.scale") || g.Has("output.weight.scale") {
			t.Error("a Q6_K head has no .scale companion")
		}
		dims, got, err := g.Tensor("output.weight")
		if err != nil || !slices.Equal(dims, []int{256, 3}) {
			t.Fatalf("output.weight: dims %v, %v", dims, err)
		}
		// What loads is what the writer wrote, through aikit's own Q6_K decoder.
		want := vals["output.weight"]
		var e2, s2 float64
		for i := range want {
			d := float64(got[i] - want[i])
			e2 += d * d
			s2 += float64(want[i]) * float64(want[i])
		}
		if rel := math.Sqrt(e2 / s2); rel > 0.025 {
			t.Errorf("imatrix %v: the Q6_K head loads with relative RMS error %.4f", tc.imp != nil, rel)
		}
	}
}
