// Package ggufrw rewrites GGUF files: it reads a file's header (metadata kept as raw bytes, tensor infos) and writes a
// new file with the same metadata and a new list of tensors, each streamed in by its caller. It reads versions 2 and 3
// and writes the version it read. Standard library only.
package ggufrw

import (
	"bufio"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"os"
	"sort"
)

const (
	magic            = "GGUF"
	defaultAlignment = 32
	alignmentKey     = "general.alignment"
)

// GGUF metadata value types.
const (
	typeUint8 uint32 = iota
	typeInt8
	typeUint16
	typeInt16
	typeUint32
	typeInt32
	typeFloat32
	typeBool
	typeString
	typeArray
	typeUint64
	typeInt64
	typeFloat64
)

// ggml tensor types this package names; others are carried as numbers.
const (
	TypeF32   uint32 = 0
	TypeF16   uint32 = 1
	TypeIQ3S  uint32 = 21
	TypeBF16  uint32 = 30
	TypeNVFP4 uint32 = 40
)

// Tensor is one tensor of a source file. Dims are GGUF order: Dims[0] is the row width (contiguous).
type Tensor struct {
	Name   string
	Dims   []uint64
	Type   uint32
	Offset uint64 // from the start of the data section
	Span   uint64 // bytes to the next tensor (or the end of the file); at least the tensor's size
}

// Elems is the tensor's element count.
func (t Tensor) Elems() uint64 {
	n := uint64(1)
	for _, d := range t.Dims {
		n *= d
	}
	return n
}

// File is a source GGUF opened for rewriting.
type File struct {
	Version   uint32
	KVCount   uint64
	KVRaw     []byte // the metadata section as it is on disk
	Alignment uint64
	Tensors   []Tensor // in header order
	dataStart int64
	r         io.ReaderAt
	closer    io.Closer
}

// Open opens a GGUF file for rewriting. Close it when done.
func Open(path string) (*File, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	st, err := f.Stat()
	if err != nil {
		f.Close()
		return nil, err
	}
	g, err := Parse(f, st.Size())
	if err != nil {
		f.Close()
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	g.closer = f
	return g, nil
}

// Close closes the file Open opened.
func (g *File) Close() error {
	if g.closer == nil {
		return nil
	}
	return g.closer.Close()
}

// Data returns a reader over a tensor's bytes, n of them from its start.
func (g *File) Data(t Tensor, n uint64) io.Reader {
	return io.NewSectionReader(g.r, g.dataStart+int64(t.Offset), int64(n))
}

// Offset is the byte offset of a tensor's data from the start of the file.
func (g *File) Offset(t Tensor) int64 { return g.dataStart + int64(t.Offset) }

// Located is where a tensor's data sits: its file and the byte offset from that file's start.
type Located struct {
	File   string
	Offset int64
}

// Locate reads the headers of paths (a model's files, a split set's shards in order) and returns where every tensor of type
// typ starts.
func Locate(paths []string, typ uint32) (map[string]Located, error) {
	out := map[string]Located{}
	for _, p := range paths {
		f, err := Open(p)
		if err != nil {
			return nil, err
		}
		for _, t := range f.Tensors {
			if t.Type == typ {
				out[t.Name] = Located{p, f.Offset(t)}
			}
		}
		if err := f.Close(); err != nil {
			return nil, err
		}
	}
	return out, nil
}

// Finder is Locate as a lookup: name's file and offset when it is of type typ in paths. An unreadable header finds nothing.
func Finder(paths []string, typ uint32) func(name string) (file string, offset int64, ok bool) {
	found, err := Locate(paths, typ)
	if err != nil {
		found = nil
	}
	return func(name string) (string, int64, bool) { l, ok := found[name]; return l.File, l.Offset, ok }
}

// Lookup returns the tensor of that name.
func (g *File) Lookup(name string) (Tensor, bool) {
	for _, t := range g.Tensors {
		if t.Name == name {
			return t, true
		}
	}
	return Tensor{}, false
}

type reader struct {
	r   *bufio.Reader
	n   int64
	rec []byte // when non-nil, every byte read is appended here
	err error
}

func (r *reader) take(n uint64) []byte {
	if r.err != nil {
		return nil
	}
	if n > 1<<30 {
		r.err = fmt.Errorf("a field of %d bytes", n)
		return nil
	}
	b := make([]byte, n)
	if _, err := io.ReadFull(r.r, b); err != nil {
		r.err = err
		return nil
	}
	r.n += int64(n)
	if r.rec != nil {
		r.rec = append(r.rec, b...)
	}
	return b
}

func (r *reader) u32() uint32 {
	b := r.take(4)
	if b == nil {
		return 0
	}
	return binary.LittleEndian.Uint32(b)
}

func (r *reader) u64() uint64 {
	b := r.take(8)
	if b == nil {
		return 0
	}
	return binary.LittleEndian.Uint64(b)
}

func (r *reader) str() string { return string(r.take(r.u64())) }

var scalarSize = map[uint32]uint64{
	typeUint8: 1, typeInt8: 1, typeBool: 1, typeUint16: 2, typeInt16: 2,
	typeUint32: 4, typeInt32: 4, typeFloat32: 4, typeUint64: 8, typeInt64: 8, typeFloat64: 8,
}

// value reads one value of type typ and returns it as a uint64 when it is an unsigned integer scalar.
func (r *reader) value(typ uint32, depth int) (uint64, bool) {
	if depth > 4 {
		r.err = errors.New("arrays nested too deep")
		return 0, false
	}
	switch typ {
	case typeString:
		r.str()
	case typeArray:
		et, n := r.u32(), r.u64()
		if sz, ok := scalarSize[et]; ok {
			if n > 1<<30/sz {
				r.err = fmt.Errorf("an array of %d values", n)
				return 0, false
			}
			r.take(sz * n)
			return 0, false
		}
		for i := uint64(0); i < n && r.err == nil; i++ {
			r.value(et, depth+1)
		}
	case typeUint8:
		b := r.take(1)
		if b != nil {
			return uint64(b[0]), true
		}
	case typeUint16:
		b := r.take(2)
		if b != nil {
			return uint64(binary.LittleEndian.Uint16(b)), true
		}
	case typeUint32:
		return uint64(r.u32()), r.err == nil
	case typeUint64:
		return r.u64(), r.err == nil
	default:
		sz, ok := scalarSize[typ]
		if !ok {
			r.err = fmt.Errorf("metadata value type %d", typ)
			return 0, false
		}
		r.take(sz)
	}
	return 0, false
}

// Parse reads a GGUF header from r, a file of size bytes.
func Parse(ra io.ReaderAt, size int64) (*File, error) {
	r := &reader{r: bufio.NewReaderSize(io.NewSectionReader(ra, 0, size), 1<<20)}
	if string(r.take(4)) != magic {
		if r.err != nil {
			return nil, r.err
		}
		return nil, errors.New("not a GGUF file")
	}
	g := &File{Version: r.u32(), r: ra, Alignment: defaultAlignment}
	if g.Version != 2 && g.Version != 3 {
		return nil, fmt.Errorf("GGUF version %d, want 2 or 3", g.Version)
	}
	nTensors, nKV := r.u64(), r.u64()
	if r.err != nil {
		return nil, r.err
	}
	if nTensors > 1<<20 || nKV > 1<<20 {
		return nil, fmt.Errorf("%d tensors and %d metadata keys", nTensors, nKV)
	}
	g.KVCount = nKV
	r.rec = []byte{}
	for range nKV {
		key := r.str()
		typ := r.u32()
		v, isUint := r.value(typ, 0)
		if key == alignmentKey && isUint {
			if v == 0 || v&(v-1) != 0 {
				return nil, fmt.Errorf("%s = %d, want a power of two", alignmentKey, v)
			}
			g.Alignment = v
		}
		if r.err != nil {
			return nil, fmt.Errorf("metadata %q: %w", key, r.err)
		}
	}
	g.KVRaw, r.rec = r.rec, nil
	for range nTensors {
		t := Tensor{Name: r.str()}
		nd := r.u32()
		if nd == 0 || nd > 4 {
			return nil, fmt.Errorf("tensor %q has %d dimensions", t.Name, nd)
		}
		for range nd {
			t.Dims = append(t.Dims, r.u64())
		}
		t.Type, t.Offset = r.u32(), r.u64()
		if r.err != nil {
			return nil, fmt.Errorf("tensor info %q: %w", t.Name, r.err)
		}
		g.Tensors = append(g.Tensors, t)
	}
	g.dataStart = int64(pad(uint64(r.n), g.Alignment))
	if g.dataStart > size {
		return nil, errors.New("truncated before the data section")
	}
	dataLen := uint64(size - g.dataStart)
	byOffset := make([]int, len(g.Tensors))
	for i := range byOffset {
		byOffset[i] = i
	}
	sort.Slice(byOffset, func(a, b int) bool { return g.Tensors[byOffset[a]].Offset < g.Tensors[byOffset[b]].Offset })
	for k, i := range byOffset {
		end := dataLen
		if k+1 < len(byOffset) {
			end = g.Tensors[byOffset[k+1]].Offset
		}
		if g.Tensors[i].Offset > end {
			return nil, fmt.Errorf("tensor %q starts past the end of the data", g.Tensors[i].Name)
		}
		g.Tensors[i].Span = end - g.Tensors[i].Offset
	}
	return g, nil
}

func pad(n, align uint64) uint64 { return (n + align - 1) / align * align }

// Out is one tensor of the file being written: its info, its exact size in bytes, and a function that writes exactly
// that many bytes.
type Out struct {
	Name  string
	Dims  []uint64
	Type  uint32
	Size  uint64
	Write func(w io.Writer) error
}

// Write writes a GGUF file with src's version, metadata and alignment and the tensors in tensors, in order. Each
// tensor's data starts aligned; Write pads between them.
func Write(w io.Writer, src *File, tensors []Out) error {
	bw := bufio.NewWriterSize(w, 1<<20)
	var n uint64
	put := func(b []byte) {
		bw.Write(b) //nolint:errcheck // bufio keeps the first error; Flush reports it
		n += uint64(len(b))
	}
	le := binary.LittleEndian
	put([]byte(magic))
	put(le.AppendUint32(nil, src.Version))
	put(le.AppendUint64(nil, uint64(len(tensors))))
	put(le.AppendUint64(nil, src.KVCount))
	put(src.KVRaw)
	var off uint64
	for _, t := range tensors {
		put(le.AppendUint64(nil, uint64(len(t.Name))))
		put([]byte(t.Name))
		put(le.AppendUint32(nil, uint32(len(t.Dims))))
		for _, d := range t.Dims {
			put(le.AppendUint64(nil, d))
		}
		put(le.AppendUint32(nil, t.Type))
		put(le.AppendUint64(nil, off))
		off = pad(off+t.Size, src.Alignment)
	}
	put(make([]byte, pad(n, src.Alignment)-n))
	for _, t := range tensors {
		cw := &countWriter{w: bw}
		if err := t.Write(cw); err != nil {
			return fmt.Errorf("tensor %q: %w", t.Name, err)
		}
		if cw.n != t.Size {
			return fmt.Errorf("tensor %q: wrote %d bytes, declared %d", t.Name, cw.n, t.Size)
		}
		put(make([]byte, pad(t.Size, src.Alignment)-t.Size))
	}
	return bw.Flush()
}

type countWriter struct {
	w io.Writer
	n uint64
}

func (c *countWriter) Write(b []byte) (int, error) {
	k, err := c.w.Write(b)
	c.n += uint64(k)
	return k, err
}
