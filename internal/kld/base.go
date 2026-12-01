// Package kld reads and writes llama.cpp's KL-divergence base files (`llama-perplexity --kl-divergence-base`) and
// scores a model's next-token logits against them with llama.cpp's own statistics (`--kl-divergence`), so one BF16
// reference serves both runtimes and their numbers compare directly (#31).
//
// The file: "_logits_", n_ctx, n_vocab and n_chunk as int32, the n_chunk*n_ctx tokens as int32, then for every chunk
// the rows of positions n_ctx/2 .. n_ctx-2 (each scores the token after it). A row is nv = 2*((n_vocab+1)/2)+4
// uint16s: two float32s (scale, min_log_prob), then each token's log-probability as min_log_prob + scale*q, with
// log-probabilities more than 16 below the top stored as 0.
package kld

import (
	"bufio"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
)

const magic = "_logits_"

// Header describes a base file.
type Header struct {
	NCtx, NVocab, NChunk int
}

// First is the first scored position of a chunk; Scored is how many positions of each chunk are scored.
func (h Header) First() int  { return h.NCtx / 2 }
func (h Header) Scored() int { return h.NCtx - 1 - h.First() }

// RowLen is a stored row's length in uint16s.
func (h Header) RowLen() int { return 2*((h.NVocab+1)/2) + 4 }

// Reader streams a base file chunk by chunk.
type Reader struct {
	Header
	Tokens []int32 // all chunks' tokens, n_chunk*n_ctx
	r      *bufio.Reader
	next   int
	row    []uint16
}

// NewReader reads the header and the tokens; the rows are read by Chunk.
func NewReader(r io.Reader) (*Reader, error) {
	br := bufio.NewReaderSize(r, 1<<20)
	var m [8]byte
	if _, err := io.ReadFull(br, m[:]); err != nil {
		return nil, fmt.Errorf("kld: reading magic: %w", err)
	}
	if string(m[:]) != magic {
		return nil, fmt.Errorf("kld: not a llama.cpp logits file (magic %q)", m[:])
	}
	var hdr [3]int32
	if err := binary.Read(br, binary.LittleEndian, &hdr); err != nil {
		return nil, fmt.Errorf("kld: reading header: %w", err)
	}
	h := Header{NCtx: int(hdr[0]), NVocab: int(hdr[1]), NChunk: int(hdr[2])}
	if h.NCtx < 4 || h.NVocab < 1 || h.NChunk < 1 || h.NCtx > 1<<24 || h.NVocab > 1<<24 || h.NChunk > 1<<24 {
		return nil, fmt.Errorf("kld: implausible header %+v", h)
	}
	toks := make([]int32, h.NChunk*h.NCtx)
	if err := binary.Read(br, binary.LittleEndian, toks); err != nil {
		return nil, fmt.Errorf("kld: reading %d tokens: %w", len(toks), err)
	}
	for i, t := range toks {
		if t < 0 || int(t) >= h.NVocab {
			return nil, fmt.Errorf("kld: token %d at %d outside the vocabulary of %d", t, i, h.NVocab)
		}
	}
	return &Reader{Header: h, Tokens: toks, r: br, row: make([]uint16, h.RowLen())}, nil
}

// ChunkTokens is chunk c's n_ctx tokens.
func (r *Reader) ChunkTokens(c int) []int32 { return r.Tokens[c*r.NCtx : (c+1)*r.NCtx] }

// Chunk calls fn for each scored row of the next chunk in order: i from 0 is position First()+i. The Row is valid only
// during the call. It returns io.EOF after the last chunk.
func (r *Reader) Chunk(fn func(i int, row Row) error) (int, error) {
	if r.next >= r.NChunk {
		return 0, io.EOF
	}
	c := r.next
	for i := range r.Scored() {
		if err := binary.Read(r.r, binary.LittleEndian, r.row); err != nil {
			if errors.Is(err, io.EOF) {
				err = io.ErrUnexpectedEOF
			}
			return c, fmt.Errorf("kld: chunk %d row %d: %w", c, i, err)
		}
		if err := fn(i, Row{r.row[:r.RowLen()], r.NVocab}); err != nil {
			return c, err
		}
	}
	r.next++
	return c, nil
}

// Row is one stored position: the base model's log-probabilities over the vocabulary.
type Row struct {
	raw    []uint16
	nVocab int
}

// Scale and MinLogProb decode the row's header.
func (w Row) Scale() float32 { return math.Float32frombits(uint32(w.raw[0]) | uint32(w.raw[1])<<16) }
func (w Row) MinLogProb() float32 {
	return math.Float32frombits(uint32(w.raw[2]) | uint32(w.raw[3])<<16)
}

// LogProb is token i's stored log-probability, as llama.cpp decodes it.
func (w Row) LogProb(i int) float32 { return w.Scale()*float32(w.raw[4+i]) + w.MinLogProb() }

// Floored reports whether token i was stored at the floor: more than 16 below the top (or exactly at it), so the row
// keeps no value for it beyond "at most MinLogProb".
func (w Row) Floored(i int) bool { return w.raw[4+i] == 0 }

// Writer writes a base file, as llama-perplexity --kl-divergence-base does: for fixtures, and for a goinfer reference.
type Writer struct {
	Header
	w   *bufio.Writer
	row []uint16
}

// NewWriter writes the header and the tokens (n_chunk*n_ctx).
func NewWriter(w io.Writer, h Header, tokens []int32) (*Writer, error) {
	if len(tokens) != h.NChunk*h.NCtx {
		return nil, fmt.Errorf("kld: %d tokens for %d chunks of %d", len(tokens), h.NChunk, h.NCtx)
	}
	bw := bufio.NewWriterSize(w, 1<<20)
	bw.WriteString(magic)
	if err := binary.Write(bw, binary.LittleEndian, [3]int32{int32(h.NCtx), int32(h.NVocab), int32(h.NChunk)}); err != nil {
		return nil, err
	}
	if err := binary.Write(bw, binary.LittleEndian, tokens); err != nil {
		return nil, err
	}
	return &Writer{Header: h, w: bw, row: make([]uint16, h.RowLen())}, nil
}

// WriteRow encodes one position's logits (n_vocab) the way llama.cpp does and writes it.
func (w *Writer) WriteRow(logits []float32) error {
	if len(logits) != w.NVocab {
		return fmt.Errorf("kld: %d logits, vocabulary %d", len(logits), w.NVocab)
	}
	EncodeRow(logits, w.row)
	return binary.Write(w.w, binary.LittleEndian, w.row)
}

// Flush writes out what is buffered.
func (w *Writer) Flush() error { return w.w.Flush() }

// EncodeRow is llama.cpp's log_softmax into a stored row (dst: RowLen uint16s): log-probabilities quantized to 16 bits
// over [max-16, max] of the logits, lower ones stored as 0, the vocabulary padded to even with zeros.
func EncodeRow(logits []float32, dst []uint16) {
	maxL, minL := logits[0], logits[0]
	for _, v := range logits[1:] {
		maxL = max(maxL, v)
		minL = min(minL, v)
	}
	minL = max(minL, maxL-16)
	var sumExp float64
	for _, v := range logits {
		sumExp += float64(expf(v - maxL))
	}
	logSumExp := float32(math.Log(sumExp))
	minLogProb := minL - maxL - logSumExp
	scale := (maxL - minL) / 65535
	s, m := math.Float32bits(scale), math.Float32bits(minLogProb)
	dst[0], dst[1], dst[2], dst[3] = uint16(s), uint16(s>>16), uint16(m), uint16(m>>16)
	q := dst[4:]
	clear(q)
	if scale == 0 {
		return
	}
	inv := 1 / scale
	for i, v := range logits {
		if v > minL {
			q[i] = uint16(nearestInt(inv * (v - minL)))
		}
	}
}

// nearestInt is llama.cpp's: round half to even through the float32 magic-number trick, valid below 2^22.
func nearestInt(f float32) int32 {
	v := math.Float32bits(f + 12582912)
	return int32(v&0x007fffff) - 0x00400000
}

func expf(x float32) float32 { return float32(math.Exp(float64(x))) }
