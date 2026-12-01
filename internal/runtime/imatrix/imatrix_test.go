package imatrix

import (
	"bytes"
	"encoding/binary"
	"errors"
	"math"
	"reflect"
	"sort"
	"testing"
)

func sample() *File {
	return &File{
		Datasets:    []string{"calib.txt"},
		ChunkCount:  4,
		ChunkSize:   256,
		NextNLayers: 1,
		StatsSchema: []string{"sum_sq", "mean"},
		Extra:       []KV{{Key: "custom.note", Type: tString, Raw: strBytes("kept")}},
		Entries: []*Entry{
			{Name: "blk.1.ffn_down.weight", NPerRow: 3, NMat: 1, Sum2: []float32{4, 8, 12}, Counts: []float32{4}},
			{Name: "blk.0.attn_qkv.weight", NPerRow: 2, NMat: 2, Sum2: []float32{1, 2, 30, 40}, Counts: []float32{1, 10},
				Sum: []float32{1, -1, 3, 4}, Stats: []float32{73, 9.25}},
		},
	}
}

func TestRoundTrip(t *testing.T) {
	var buf bytes.Buffer
	if err := Write(&buf, sample()); err != nil {
		t.Fatal(err)
	}
	got, err := Parse(buf.Bytes())
	if err != nil {
		t.Fatal(err)
	}
	want := sample()
	sort.Slice(want.Entries, func(i, j int) bool { return want.Entries[i].Name < want.Entries[j].Name })
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("round trip changed the file:\n got %+v\nwant %+v", got, want)
	}
	var again bytes.Buffer
	if err := Write(&again, got); err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(again.Bytes(), buf.Bytes()) {
		t.Fatal("a second write is not byte-identical to the first")
	}
}

// TestLayout pins the bytes a reader other than this package depends on: the header, a tensor's name, dimensions,
// type and offset, and the data starting on the 32-byte boundary.
func TestLayout(t *testing.T) {
	f := &File{Entries: []*Entry{{Name: "w", NPerRow: 2, NMat: 1, Sum2: []float32{1.5, 2}, Counts: []float32{3}}}}
	var buf bytes.Buffer
	if err := Write(&buf, f); err != nil {
		t.Fatal(err)
	}
	b := buf.Bytes()
	if string(b[:4]) != "GGUF" || binary.LittleEndian.Uint32(b[4:]) != 3 {
		t.Fatalf("header % x", b[:8])
	}
	if nt, nkv := binary.LittleEndian.Uint64(b[8:]), binary.LittleEndian.Uint64(b[16:]); nt != 2 || nkv != 4 {
		t.Fatalf("%d tensors and %d keys, want 2 and 4", nt, nkv)
	}
	name := strBytes("w.in_sum2")
	i := bytes.Index(b, name)
	if i < 0 {
		t.Fatal("no w.in_sum2 tensor info")
	}
	p := b[i+len(name):]
	// One matrix: [2, 1] is stored as [2], as ggml does.
	if nd := binary.LittleEndian.Uint32(p); nd != 1 {
		t.Fatalf("w.in_sum2 has %d dimensions, want 1", nd)
	}
	if d0 := binary.LittleEndian.Uint64(p[4:]); d0 != 2 {
		t.Fatalf("w.in_sum2 is [%d], want [2]", d0)
	}
	if typ, off := binary.LittleEndian.Uint32(p[12:]), binary.LittleEndian.Uint64(p[16:]); typ != 0 || off != 0 {
		t.Fatalf("w.in_sum2 type %d offset %d, want F32 at 0", typ, off)
	}
	data := len(b) - 64 // two tensors, each padded to 32 bytes
	if data%32 != 0 || math.Float32frombits(binary.LittleEndian.Uint32(b[data:])) != 1.5 {
		t.Fatalf("data section at %d does not start with in_sum2", data)
	}
}

func TestParseRejects(t *testing.T) {
	var good bytes.Buffer
	if err := Write(&good, sample()); err != nil {
		t.Fatal(err)
	}
	// Every cut that loses a byte of content fails; the last 32 bytes may be only the final tensor's padding.
	for n := 0; n < good.Len()-32; n += 7 {
		if _, err := Parse(good.Bytes()[:n]); err == nil {
			t.Fatalf("a file cut to %d of %d bytes parsed", n, good.Len())
		}
	}
	// The length-prefixed value "imatrix" occurs once: the keys that start with "imatrix." carry longer prefixes.
	notImatrix := bytes.Replace(good.Bytes(), strBytes("imatrix"), strBytes("imatriy"), 1)
	if _, err := Parse(notImatrix); !errors.Is(err, ErrNotImatrix) {
		t.Fatalf("general.type other than imatrix: %v, want ErrNotImatrix", err)
	}
	bad := &File{Entries: []*Entry{{Name: "w", NPerRow: 2, NMat: 1, Sum2: []float32{1}, Counts: []float32{1}}}}
	if err := Write(&bytes.Buffer{}, bad); err == nil {
		t.Fatal("an entry whose in_sum2 does not match its shape was written")
	}
}

func TestSummaries(t *testing.T) {
	f := sample()
	qkv := f.Entries[1]
	if got := qkv.Mean(1); !reflect.DeepEqual(got, []float32{3, 4}) {
		t.Fatalf("Mean(1) = %v, want [3 4]", got)
	}
	// Pooled by rows: (1+30)/11 and (2+40)/11.
	if got := qkv.Profile(); math.Abs(got[0]-31.0/11) > 1e-12 || math.Abs(got[1]-42.0/11) > 1e-12 {
		t.Fatalf("Profile = %v", got)
	}
	s := f.Entries[0].Summarize() // per-column means 1, 2, 3
	if s.Rows != 4 || s.Mean != 2 || s.Max != 3 || math.Abs(s.Top1-0.5) > 1e-12 {
		t.Fatalf("Summarize = %+v", s)
	}
	if got := Bins([]float64{1, 3, 5, 7, 9, 11}, 3); !reflect.DeepEqual(got, []float64{2, 6, 10}) {
		t.Fatalf("Bins = %v", got)
	}
	none := &Entry{Name: "idle", NPerRow: 2, NMat: 1, Sum2: []float32{0, 0}, Counts: []float32{0}}
	if none.Profile() != nil || none.Summarize().Mean != 0 {
		t.Fatal("a weight that saw no rows has a profile")
	}
}

func TestCompare(t *testing.T) {
	a := &File{Entries: []*Entry{
		{Name: "same", NPerRow: 2, NMat: 1, Sum2: []float32{2, 4}, Counts: []float32{2}},
		{Name: "only-a", NPerRow: 1, NMat: 1, Sum2: []float32{1}, Counts: []float32{1}},
	}}
	b := &File{Entries: []*Entry{{Name: "same", NPerRow: 2, NMat: 1, Sum2: []float32{6, 12}, Counts: []float32{2}}}}
	got := Compare(a, b)
	if len(got) != 1 || got[0].Name != "same" || math.Abs(got[0].Cosine-1) > 1e-12 || math.Abs(got[0].Ratio-3) > 1e-12 {
		t.Fatalf("Compare = %+v, want one pair with cosine 1 and ratio 3", got)
	}
}

func TestPartialSortDesc(t *testing.T) {
	v := []float64{5, 1, 9, 3, 7, 9, 2, 8}
	for k := 1; k <= len(v); k++ {
		w := append([]float64(nil), v...)
		partialSortDesc(w, k)
		top := append([]float64(nil), w[:k]...)
		sort.Sort(sort.Reverse(sort.Float64Slice(top)))
		all := append([]float64(nil), v...)
		sort.Sort(sort.Reverse(sort.Float64Slice(all)))
		if !reflect.DeepEqual(top, all[:k]) {
			t.Fatalf("k=%d: front %v, want %v", k, top, all[:k])
		}
	}
}
