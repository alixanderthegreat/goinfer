package ggufrw

import (
	"bytes"
	"encoding/binary"
	"io"
	"slices"
	"strings"
	"testing"
)

// kvs encodes metadata pairs: a string, a u32 alignment, and an array of strings.
func kvs(align uint32) (raw []byte, n uint64) {
	le := binary.LittleEndian
	str := func(b []byte, s string) []byte { return append(le.AppendUint64(b, uint64(len(s))), s...) }
	raw = str(raw, "general.architecture")
	raw = le.AppendUint32(raw, typeString)
	raw = str(raw, "qwen35")
	raw = str(raw, alignmentKey)
	raw = le.AppendUint32(raw, typeUint32)
	raw = le.AppendUint32(raw, align)
	raw = str(raw, "tokenizer.ggml.tokens")
	raw = le.AppendUint32(raw, typeArray)
	raw = le.AppendUint32(raw, typeString)
	raw = le.AppendUint64(raw, 2)
	raw = str(str(raw, "a"), "bc")
	return raw, 3
}

func bytesOut(name string, dims []uint64, typ uint32, data []byte) Out {
	return Out{Name: name, Dims: dims, Type: typ, Size: uint64(len(data)), Write: func(w io.Writer) error {
		_, err := w.Write(data)
		return err
	}}
}

func TestWriteThenParse(t *testing.T) {
	raw, n := kvs(64)
	src := &File{Version: 3, KVCount: n, KVRaw: raw, Alignment: 64}
	a, b := bytes.Repeat([]byte{1}, 10), bytes.Repeat([]byte{2}, 130)
	var buf bytes.Buffer
	if err := Write(&buf, src, []Out{bytesOut("a", []uint64{5}, TypeBF16, a), bytesOut("b.weight", []uint64{65, 1}, TypeF16, b)}); err != nil {
		t.Fatal(err)
	}
	g, err := Parse(bytes.NewReader(buf.Bytes()), int64(buf.Len()))
	if err != nil {
		t.Fatal(err)
	}
	if g.Version != 3 || g.KVCount != 3 || !bytes.Equal(g.KVRaw, raw) || g.Alignment != 64 {
		t.Fatalf("header: version %d, %d keys, alignment %d, metadata equal %v", g.Version, g.KVCount, g.Alignment, bytes.Equal(g.KVRaw, raw))
	}
	if len(g.Tensors) != 2 || g.Tensors[1].Offset != 64 || g.Tensors[0].Span != 64 || g.Tensors[1].Span != 192 {
		t.Fatalf("tensors %+v", g.Tensors)
	}
	if bt, ok := g.Lookup("b.weight"); !ok || !slices.Equal(bt.Dims, []uint64{65, 1}) || bt.Type != TypeF16 || bt.Elems() != 65 {
		t.Fatalf("b.weight: %+v %v", bt, ok)
	}
	got, _ := io.ReadAll(g.Data(g.Tensors[1], 130))
	if !bytes.Equal(got, b) {
		t.Error("b's bytes differ")
	}
	got, _ = io.ReadAll(g.Data(g.Tensors[0], 10))
	if !bytes.Equal(got, a) {
		t.Error("a's bytes differ")
	}
	// The data section starts aligned, and the last tensor is padded out too.
	if (buf.Len()-64-192)%64 != 0 {
		t.Errorf("file of %d bytes: data section not 64-aligned", buf.Len())
	}

	// Rewriting the parsed file reproduces it byte for byte.
	var again bytes.Buffer
	outs := make([]Out, len(g.Tensors))
	for i, tt := range g.Tensors {
		data, _ := io.ReadAll(g.Data(tt, tt.Span))
		outs[i] = bytesOut(tt.Name, tt.Dims, tt.Type, data)
	}
	outs[0].Size, outs[0].Write = 10, bytesOut("", nil, 0, a).Write
	if err := Write(&again, g, outs); err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(again.Bytes(), buf.Bytes()) {
		t.Error("rewrite is not byte-identical")
	}
}

func TestWrite_sizeMustMatch(t *testing.T) {
	raw, n := kvs(32)
	src := &File{Version: 3, KVCount: n, KVRaw: raw, Alignment: 32}
	o := bytesOut("x", []uint64{4}, TypeF32, make([]byte, 16))
	o.Size = 12
	err := Write(io.Discard, src, []Out{o})
	if err == nil || !strings.Contains(err.Error(), "wrote 16 bytes, declared 12") {
		t.Errorf("err = %v", err)
	}
}

func TestParse_refuses(t *testing.T) {
	raw, n := kvs(48)
	var buf bytes.Buffer
	_ = Write(&buf, &File{Version: 3, KVCount: n, KVRaw: raw, Alignment: 32}, nil)
	for _, tc := range []struct {
		name string
		b    []byte
		sub  string
	}{
		{"not gguf", []byte("GGML0000"), "not a GGUF file"},
		{"empty", nil, "EOF"},
		{"version 1", append([]byte("GGUF"), 1, 0, 0, 0), "version 1"},
		{"alignment 48", buf.Bytes(), "want a power of two"},
		{"truncated", buf.Bytes()[:30], "metadata"},
	} {
		_, err := Parse(bytes.NewReader(tc.b), int64(len(tc.b)))
		if err == nil || !strings.Contains(err.Error(), tc.sub) {
			t.Errorf("%s: err = %v, want %q", tc.name, err, tc.sub)
		}
	}
}
