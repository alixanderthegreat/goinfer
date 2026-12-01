// Package imatrix reads and writes importance matrices in llama.cpp's GGUF imatrix format, the file `llama-imatrix`
// writes and `llama-quantize --imatrix` reads.
//
// An importance matrix records, for each weight matrix a calibration run multiplied, how large every input channel was:
// the sum over the rows the matrix saw of x² per input column (in_sum2), the number of those rows (counts), and in newer
// files the plain sum of x (in_sum). A quantizer divides in_sum2 by counts to weight each column's rounding error by the
// energy that column carries. The file is a GGUF whose metadata names it (general.type = "imatrix") and whose tensors
// come in groups named after the weight they describe:
//
//	<weight>.in_sum2  F32 [n_per_row, n_mat]  per-column sum of x² (n_mat > 1 only for stacked experts)
//	<weight>.counts   F32 [1, n_mat]          rows accumulated, per matrix
//	<weight>.in_sum   F32 [n_per_row, n_mat]  per-column sum of x (optional)
//	<weight>.stats    F32 [k]                 per-tensor summary statistics, named by imatrix.stats_schema (optional)
//
// Weight names are the GGUF model's tensor names (blk.12.ffn_down.weight). This package reads and writes exactly that
// shape, keeping any other metadata key it does not interpret so a read-then-write keeps the file's meaning.
package imatrix

import (
	"bufio"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"sort"
	"strings"
)

// Metadata keys llama.cpp writes.
const (
	KeyType        = "general.type"
	KeyDatasets    = "imatrix.datasets"
	KeyChunkCount  = "imatrix.chunk_count"
	KeyChunkSize   = "imatrix.chunk_size"
	KeyNextNLayers = "imatrix.n_layer_nextn"
	KeyStatsSchema = "imatrix.stats_schema"
)

// Entry is one weight's statistics.
type Entry struct {
	Name    string    // the weight's GGUF tensor name, without a suffix
	NPerRow int       // input columns per matrix
	NMat    int       // matrices (1, or the expert count for a stacked expert tensor)
	Sum2    []float32 // in_sum2, NPerRow*NMat, matrix-major
	Counts  []float32 // rows per matrix, NMat
	Sum     []float32 // in_sum, NPerRow*NMat, or nil
	Stats   []float32 // the per-tensor statistics vector, or nil
}

// Mean returns matrix m's per-column mean of x² (in_sum2/counts), the importance a quantizer weights by. It is nil when
// the matrix saw no rows.
func (e *Entry) Mean(m int) []float32 {
	c := e.Counts[m]
	if c <= 0 {
		return nil
	}
	out := make([]float32, e.NPerRow)
	for j, v := range e.Sum2[m*e.NPerRow : (m+1)*e.NPerRow] {
		out[j] = v / c
	}
	return out
}

// File is a whole importance matrix: its entries, sorted by name, and its metadata.
type File struct {
	Datasets    []string
	ChunkCount  uint32
	ChunkSize   uint32
	NextNLayers uint32   // how many of the top blocks are NextN/MTP layers (0 when none or unrecorded)
	StatsSchema []string // the names of each Stats element
	Extra       []KV     // metadata keys this package does not interpret, in file order
	Entries     []*Entry
}

// Lookup returns the entry for a weight name, or nil.
func (f *File) Lookup(name string) *Entry {
	i := sort.Search(len(f.Entries), func(i int) bool { return f.Entries[i].Name >= name })
	if i < len(f.Entries) && f.Entries[i].Name == name {
		return f.Entries[i]
	}
	return nil
}

// KV is one metadata pair kept verbatim: its GGUF value type and the value's encoded bytes.
type KV struct {
	Key  string
	Type uint32
	Raw  []byte
}

// GGUF value and tensor types used here.
const (
	ggufMagic    = 0x46554747 // "GGUF", little-endian
	ggufVersion  = 3
	tU8, tI8     = 0, 1
	tU16, tI16   = 2, 3
	tU32, tI32   = 4, 5
	tF32, tBool  = 6, 7
	tString      = 8
	tArray       = 9
	tU64, tI64   = 10, 11
	tF64         = 12
	ggmlF32      = 0
	defaultAlign = 32
)

// ErrNotImatrix reports a GGUF whose general.type is something other than "imatrix".
var ErrNotImatrix = errors.New("imatrix: not an imatrix file")

// ReadFile reads an importance matrix from path.
func ReadFile(path string) (*File, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	return Parse(raw)
}

// Parse reads an importance matrix from a whole GGUF file's bytes.
func Parse(raw []byte) (*File, error) {
	r := &reader{b: raw}
	if r.u32() != ggufMagic {
		return nil, errors.New("imatrix: not a GGUF file")
	}
	if v := r.u32(); v != 2 && v != 3 {
		return nil, fmt.Errorf("imatrix: GGUF version %d not supported", v)
	}
	nTensors, nKV := r.u64(), r.u64()
	if r.err != nil || nTensors > uint64(len(raw)) || nKV > uint64(len(raw)) {
		return nil, errors.New("imatrix: truncated header")
	}
	f := &File{}
	align := uint64(defaultAlign)
	isImatrix := false
	for i := uint64(0); i < nKV && r.err == nil; i++ {
		key, typ := r.str(), r.u32()
		start := r.off
		r.skipValue(typ, 0)
		val := raw[start:r.off]
		switch {
		case r.err != nil:
		case key == KeyType && typ == tString:
			isImatrix = strVal(val) == "imatrix"
		case key == KeyDatasets && typ == tArray:
			f.Datasets = strArray(val)
		case key == KeyStatsSchema && typ == tArray:
			f.StatsSchema = strArray(val)
		case key == KeyChunkCount && typ == tU32:
			f.ChunkCount = binary.LittleEndian.Uint32(val)
		case key == KeyChunkSize && typ == tU32:
			f.ChunkSize = binary.LittleEndian.Uint32(val)
		case key == KeyNextNLayers && typ == tU32:
			f.NextNLayers = binary.LittleEndian.Uint32(val)
		case key == "general.alignment" && typ == tU32:
			align = uint64(binary.LittleEndian.Uint32(val))
		default:
			f.Extra = append(f.Extra, KV{Key: key, Type: typ, Raw: append([]byte(nil), val...)})
		}
	}
	if r.err != nil {
		return nil, fmt.Errorf("imatrix: metadata: %w", r.err)
	}
	if !isImatrix {
		return nil, ErrNotImatrix
	}
	if align == 0 || align&(align-1) != 0 {
		return nil, fmt.Errorf("imatrix: alignment %d is not a power of two", align)
	}
	type info struct {
		name string
		dims []uint64
		off  uint64
	}
	infos := make([]info, 0, nTensors)
	for i := uint64(0); i < nTensors && r.err == nil; i++ {
		in := info{name: r.str()}
		nd := r.u32()
		if nd > 4 {
			return nil, fmt.Errorf("imatrix: tensor %q has %d dimensions", in.name, nd)
		}
		for d := uint32(0); d < nd; d++ {
			in.dims = append(in.dims, r.u64())
		}
		if typ := r.u32(); typ != ggmlF32 && r.err == nil {
			return nil, fmt.Errorf("imatrix: tensor %q has type %d, want F32", in.name, typ)
		}
		in.off = r.u64()
		infos = append(infos, in)
	}
	if r.err != nil {
		return nil, fmt.Errorf("imatrix: tensor table: %w", r.err)
	}
	data := (uint64(r.off) + align - 1) / align * align
	byName := map[string]*Entry{}
	entry := func(name string) *Entry {
		e := byName[name]
		if e == nil {
			e = &Entry{Name: name}
			byName[name] = e
		}
		return e
	}
	for _, in := range infos {
		n := uint64(1)
		for _, d := range in.dims {
			if d == 0 || n > math.MaxInt32/d {
				return nil, fmt.Errorf("imatrix: tensor %q has a bad shape %v", in.name, in.dims)
			}
			n *= d
		}
		lo := data + in.off
		if lo < data || lo+4*n > uint64(len(raw)) {
			return nil, fmt.Errorf("imatrix: tensor %q runs past the end of the file", in.name)
		}
		vals := make([]float32, n)
		for j := range vals {
			vals[j] = math.Float32frombits(binary.LittleEndian.Uint32(raw[lo+4*uint64(j):]))
		}
		cols := int(in.dims[0])
		switch base, suffix := splitSuffix(in.name); suffix {
		case ".in_sum2":
			e := entry(base)
			e.Sum2, e.NPerRow = vals, cols
		case ".in_sum":
			entry(base).Sum = vals
		case ".counts":
			entry(base).Counts = vals
		case ".stats":
			entry(base).Stats = vals
		default:
			return nil, fmt.Errorf("imatrix: tensor %q has no known suffix", in.name)
		}
	}
	for _, e := range byName {
		if e.Sum2 == nil || e.Counts == nil {
			return nil, fmt.Errorf("imatrix: %s lacks in_sum2 or counts", e.Name)
		}
		e.NMat = len(e.Counts)
		if e.NPerRow*e.NMat != len(e.Sum2) || (e.Sum != nil && len(e.Sum) != len(e.Sum2)) {
			return nil, fmt.Errorf("imatrix: %s: in_sum2 has %d values for %d matrices", e.Name, len(e.Sum2), e.NMat)
		}
		f.Entries = append(f.Entries, e)
	}
	sort.Slice(f.Entries, func(i, j int) bool { return f.Entries[i].Name < f.Entries[j].Name })
	return f, nil
}

// splitSuffix splits "blk.0.ffn_down.weight.in_sum2" into the weight name and ".in_sum2".
func splitSuffix(name string) (string, string) {
	for _, s := range []string{".in_sum2", ".in_sum", ".counts", ".stats"} {
		if strings.HasSuffix(name, s) {
			return strings.TrimSuffix(name, s), s
		}
	}
	return name, ""
}

// WriteFile writes f to path in llama.cpp's layout.
func WriteFile(path string, f *File) error {
	out, err := os.Create(path)
	if err != nil {
		return err
	}
	w := bufio.NewWriter(out)
	if err := Write(w, f); err != nil {
		out.Close()
		return err
	}
	if err := w.Flush(); err != nil {
		out.Close()
		return err
	}
	return out.Close()
}

// Write encodes f as a GGUF v3 imatrix: the interpreted keys first, then Extra in order, then each entry's tensors in
// the order llama.cpp writes them (in_sum2, counts, in_sum, stats), entries sorted by name.
func Write(w io.Writer, f *File) error {
	var kv []KV
	kv = append(kv, KV{KeyType, tString, strBytes("imatrix")})
	kv = append(kv, KV{KeyDatasets, tArray, strArrayBytes(f.Datasets)})
	kv = append(kv, KV{KeyChunkCount, tU32, u32Bytes(f.ChunkCount)})
	kv = append(kv, KV{KeyChunkSize, tU32, u32Bytes(f.ChunkSize)})
	if f.NextNLayers > 0 {
		kv = append(kv, KV{KeyNextNLayers, tU32, u32Bytes(f.NextNLayers)})
	}
	if f.StatsSchema != nil {
		kv = append(kv, KV{KeyStatsSchema, tArray, strArrayBytes(f.StatsSchema)})
	}
	kv = append(kv, f.Extra...)

	type tensor struct {
		name string
		dims []uint64
		vals []float32
	}
	entries := append([]*Entry(nil), f.Entries...)
	sort.Slice(entries, func(i, j int) bool { return entries[i].Name < entries[j].Name })
	var ts []tensor
	for _, e := range entries {
		if e.NPerRow <= 0 || e.NMat <= 0 || len(e.Sum2) != e.NPerRow*e.NMat || len(e.Counts) != e.NMat ||
			(e.Sum != nil && len(e.Sum) != len(e.Sum2)) {
			return fmt.Errorf("imatrix: %s: inconsistent shape", e.Name)
		}
		ts = append(ts, tensor{e.Name + ".in_sum2", []uint64{uint64(e.NPerRow), uint64(e.NMat)}, e.Sum2})
		ts = append(ts, tensor{e.Name + ".counts", []uint64{1, uint64(e.NMat)}, e.Counts})
		if e.Sum != nil {
			ts = append(ts, tensor{e.Name + ".in_sum", []uint64{uint64(e.NPerRow), uint64(e.NMat)}, e.Sum})
		}
		if e.Stats != nil {
			ts = append(ts, tensor{e.Name + ".stats", []uint64{uint64(len(e.Stats))}, e.Stats})
		}
	}

	var b []byte
	b = binary.LittleEndian.AppendUint32(b, ggufMagic)
	b = binary.LittleEndian.AppendUint32(b, ggufVersion)
	b = binary.LittleEndian.AppendUint64(b, uint64(len(ts)))
	b = binary.LittleEndian.AppendUint64(b, uint64(len(kv)))
	for _, p := range kv {
		b = append(b, strBytes(p.Key)...)
		b = binary.LittleEndian.AppendUint32(b, p.Type)
		b = append(b, p.Raw...)
	}
	off := uint64(0)
	for _, t := range ts {
		// ggml records a tensor's dimensions without trailing ones (ggml_n_dims, at least one): [n, 1] is stored as [n].
		dims := t.dims
		for len(dims) > 1 && dims[len(dims)-1] == 1 {
			dims = dims[:len(dims)-1]
		}
		b = append(b, strBytes(t.name)...)
		b = binary.LittleEndian.AppendUint32(b, uint32(len(dims)))
		for _, d := range dims {
			b = binary.LittleEndian.AppendUint64(b, d)
		}
		b = binary.LittleEndian.AppendUint32(b, ggmlF32)
		b = binary.LittleEndian.AppendUint64(b, off)
		off += padded(4 * uint64(len(t.vals)))
	}
	b = append(b, make([]byte, padded(uint64(len(b)))-uint64(len(b)))...)
	for _, t := range ts {
		n := len(b)
		for _, v := range t.vals {
			b = binary.LittleEndian.AppendUint32(b, math.Float32bits(v))
		}
		b = append(b, make([]byte, padded(uint64(len(b)-n))-uint64(len(b)-n))...)
	}
	_, err := w.Write(b)
	return err
}

func padded(n uint64) uint64 { return (n + defaultAlign - 1) / defaultAlign * defaultAlign }

func u32Bytes(v uint32) []byte { return binary.LittleEndian.AppendUint32(nil, v) }

func strBytes(s string) []byte {
	return append(binary.LittleEndian.AppendUint64(nil, uint64(len(s))), s...)
}

func strArrayBytes(ss []string) []byte {
	b := binary.LittleEndian.AppendUint32(nil, tString)
	b = binary.LittleEndian.AppendUint64(b, uint64(len(ss)))
	for _, s := range ss {
		b = append(b, strBytes(s)...)
	}
	return b
}

func strVal(raw []byte) string { return string(raw[8:]) }

func strArray(raw []byte) []string {
	r := &reader{b: raw}
	if r.u32() != tString {
		return nil
	}
	n := r.u64()
	var out []string
	for i := uint64(0); i < n && r.err == nil; i++ {
		out = append(out, r.str())
	}
	return out
}

// reader walks a GGUF's bytes, latching the first out-of-bounds read as err.
type reader struct {
	b   []byte
	off int
	err error
}

func (r *reader) take(n uint64) []byte {
	if r.err != nil {
		return nil
	}
	if n > uint64(len(r.b)-r.off) {
		r.err = io.ErrUnexpectedEOF
		return nil
	}
	s := r.b[r.off : r.off+int(n)]
	r.off += int(n)
	return s
}

func (r *reader) u32() uint32 {
	if s := r.take(4); s != nil {
		return binary.LittleEndian.Uint32(s)
	}
	return 0
}

func (r *reader) u64() uint64 {
	if s := r.take(8); s != nil {
		return binary.LittleEndian.Uint64(s)
	}
	return 0
}

func (r *reader) str() string { return string(r.take(r.u64())) }

// skipValue steps over one value of type typ; depth bounds nested arrays.
func (r *reader) skipValue(typ uint32, depth int) {
	switch typ {
	case tU8, tI8, tBool:
		r.take(1)
	case tU16, tI16:
		r.take(2)
	case tU32, tI32, tF32:
		r.take(4)
	case tU64, tI64, tF64:
		r.take(8)
	case tString:
		r.take(r.u64())
	case tArray:
		if depth > 4 {
			r.err = errors.New("arrays nested too deep")
			return
		}
		et, n := r.u32(), r.u64()
		for i := uint64(0); i < n && r.err == nil; i++ {
			r.skipValue(et, depth+1)
		}
	default:
		if r.err == nil {
			r.err = fmt.Errorf("unknown value type %d", typ)
		}
	}
}
