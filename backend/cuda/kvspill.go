//go:build cuda

package cuda

import (
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"runtime"

	"github.com/townsendmerino/goinfer/decoder/resident"
)

var (
	_ resident.KVSnapshotSpiller = (*cudaResident)(nil)
	_ resident.KVPrefetcher      = (*cudaResident)(nil)
)

const cudaSnapWireVersion uint32 = 2

// cudaSnapWireHeader opens a spilled snapshot: its geometry, then the counts of what follows it, in this order: NumSegs segments
// (a cudaSnapWireSeg and its words each), RecWords words of recurrent state, and on a Qwen4-MoE model its own state (writeQwen4Snap).
// The layouts inside a segment and the recurrent buffer are not written: the resident that reads the snapshot lays them out again
// (segLayout, snapshotRecurrentLayout), and a count that differs is refused.
type cudaSnapWireHeader struct {
	Version  uint32
	Rows     int32
	Lo       int32
	Bytes    int64
	CtxCap   int32
	Window   int32
	Slack    int32
	Flags    uint32 // bit 0: win, bit 1: half, bit 2: i8, bit 3: a Qwen4-MoE state follows
	NumSegs  uint32
	RecWords uint64
}

// cudaSnapWireSeg is one segment's rows [A, B), a windowed layer's from max(A, Lo), and the words that follow it.
type cudaSnapWireSeg struct {
	A, B, Lo int32
	Words    uint64
}

// cudaSnapWireQwen4 opens a qwen4Snap: its token ids and m-RoPE block words, then NumLayers layers.
type cudaSnapWireQwen4 struct {
	IDs, Blk, NumLayers uint32
}

// cudaSnapWireQwen4Layer opens a qwen4SnapLayer: the layer and the lengths of its three buffers, which follow it.
type cudaSnapWireQwen4Layer struct {
	Layer, Keys, Tail, Ring uint32
}

// MarshalKVSnapshot implements resident.KVSnapshotSpiller for local SSD spillover of cudaKVSnapshot. Segments it shares with other
// snapshots are written whole: a spilled snapshot stands alone.
func (r *cudaResident) MarshalKVSnapshot(h resident.KVSnapshot, w io.Writer) error {
	s, ok := h.(*cudaKVSnapshot)
	if !ok {
		return errors.New("cuda: unexpected KVSnapshot implementation")
	}
	if s.released.Load() {
		return errors.New("cuda: cannot marshal released KVSnapshot")
	}
	rec := s.recRows()
	var flags uint32
	for i, on := range []bool{s.win, s.half, s.i8, s.q4 != nil} {
		if on {
			flags |= 1 << i
		}
	}
	put := func(v any) error { return binary.Write(w, binary.LittleEndian, v) }
	if err := put(cudaSnapWireHeader{
		Version:  cudaSnapWireVersion,
		Rows:     int32(s.rows),
		Lo:       int32(s.lo),
		Bytes:    s.bytes,
		CtxCap:   int32(s.ctxCap),
		Window:   int32(s.window),
		Slack:    int32(s.slack),
		Flags:    flags,
		NumSegs:  uint32(len(s.segs)),
		RecWords: uint64(len(rec)),
	}); err != nil {
		return err
	}
	for _, g := range s.segs {
		buf := g.rows()
		if buf == nil {
			return errors.New("cuda: cannot marshal a KVSnapshot whose rows are released")
		}
		if err := put(cudaSnapWireSeg{A: int32(g.a), B: int32(g.b), Lo: int32(g.lo), Words: uint64(len(buf))}); err != nil {
			return err
		}
		if err := put(buf); err != nil {
			return err
		}
	}
	if err := put(rec); err != nil {
		return err
	}
	if s.q4 == nil {
		return nil
	}
	return writeQwen4Snap(s.q4, put)
}

// writeQwen4Snap writes q with put.
func writeQwen4Snap(q *qwen4Snap, put func(any) error) error {
	ids := make([]int64, len(q.ids))
	for i, id := range q.ids {
		ids[i] = int64(id)
	}
	for _, v := range []any{cudaSnapWireQwen4{IDs: uint32(len(ids)), Blk: uint32(len(q.blk)), NumLayers: uint32(len(q.layers))}, ids, q.blk} {
		if err := put(v); err != nil {
			return err
		}
	}
	for _, d := range q.layers {
		hdr := cudaSnapWireQwen4Layer{Layer: uint32(d.layer), Keys: uint32(len(d.keys)), Tail: uint32(len(d.tail)), Ring: uint32(len(d.ring))}
		for _, v := range []any{hdr, d.keys, d.tail, d.ring} {
			if err := put(v); err != nil {
				return err
			}
		}
	}
	return nil
}

// UnmarshalKVSnapshot implements resident.KVSnapshotSpiller, reconstructing a cudaKVSnapshot from a
// spilled disk stream and verifying that its geometry matches r.
func (r *cudaResident) UnmarshalKVSnapshot(rd io.Reader) (resident.KVSnapshot, error) {
	get := func(v any) error { return binary.Read(rd, binary.LittleEndian, v) }
	var hdr cudaSnapWireHeader
	if err := get(&hdr); err != nil {
		return nil, err
	}
	if hdr.Version != cudaSnapWireVersion {
		return nil, fmt.Errorf("cuda: unsupported KVSnapshot wire version %d", hdr.Version)
	}
	win, half, i8, q4 := hdr.Flags&1 != 0, hdr.Flags&2 != 0, hdr.Flags&4 != 0, hdr.Flags&8 != 0
	if int(hdr.CtxCap) != r.ctxCap || win != r.kvWin || int(hdr.Window) != r.kvWindow || int(hdr.Slack) != r.kvSlack || half != r.kvF16 || i8 != r.kvI8 || q4 != (r.q4 != nil) {
		return nil, errors.New("cuda: spilled KVSnapshot geometry does not match resident")
	}
	rec, recWords := r.snapshotRecurrentLayout(0)
	if uint64(recWords) != hdr.RecWords {
		return nil, fmt.Errorf("cuda: spilled KVSnapshot holds %d words of recurrent state, the resident's layers %d", hdr.RecWords, recWords)
	}
	s := &cudaKVSnapshot{
		r:      r,
		rows:   int(hdr.Rows),
		lo:     int(hdr.Lo),
		rec:    rec,
		bytes:  hdr.Bytes,
		ctxCap: int(hdr.CtxCap),
		window: int(hdr.Window),
		slack:  int(hdr.Slack),
		win:    win,
		half:   half,
		i8:     i8,
	}
	runtime.SetFinalizer(s, (*cudaKVSnapshot).Release)
	if err := s.readState(get, int(hdr.NumSegs), recWords, q4); err != nil {
		s.Release()
		return nil, err
	}
	return s, nil
}

// readState reads what follows a spilled snapshot's header into s. An error leaves s holding what it read so far, for the caller to
// release.
func (s *cudaKVSnapshot) readState(get func(any) error, segs, recWords int, q4 bool) error {
	for range segs {
		var h cudaSnapWireSeg
		if err := get(&h); err != nil {
			return err
		}
		a, b, lo := int(h.A), int(h.B), int(h.Lo)
		if a != segsEnd(s.segs) || b <= a || b > s.rows {
			return fmt.Errorf("cuda: spilled KVSnapshot segment [%d, %d) does not follow row %d of %d", a, b, segsEnd(s.segs), s.rows)
		}
		layers, words := s.r.segLayout(a, b, lo)
		if uint64(words) != h.Words {
			return fmt.Errorf("cuda: spilled KVSnapshot segment [%d, %d) holds %d words, the resident's layers %d", a, b, h.Words, words)
		}
		g := newSnapSeg(a, b, lo, layers, words)
		s.segs = append(s.segs, g)
		if err := get(g.rows()); err != nil {
			return err
		}
	}
	if end := segsEnd(s.segs); end != s.rows {
		return fmt.Errorf("cuda: spilled KVSnapshot holds rows to %d of %d", end, s.rows)
	}
	if recWords > 0 {
		buf, free := allocHostRows(recWords)
		s.recHost.Store(&buf)
		s.recFree = free
		if err := get(buf); err != nil {
			return err
		}
	}
	if !q4 {
		return nil
	}
	var err error
	s.q4, err = s.r.readQwen4Snap(get, s.rows)
	return err
}

// readQwen4Snap reads the qwen4Snap of a spilled snapshot to end. Every length is checked against what r's own snapshot to end
// holds before it is allocated.
func (r *cudaResident) readQwen4Snap(get func(any) error, end int) (*qwen4Snap, error) {
	var h cudaSnapWireQwen4
	if err := get(&h); err != nil {
		return nil, err
	}
	if int(h.IDs) != end || int(h.Blk) > len(r.q4.blkHost) || int(h.NumLayers) > len(r.layers) {
		return nil, errors.New("cuda: spilled Qwen4-MoE state does not match resident")
	}
	ids := make([]int64, h.IDs)
	s := &qwen4Snap{ids: make([]int, h.IDs), blk: make([]int32, h.Blk)}
	if err := errors.Join(get(ids), get(s.blk)); err != nil {
		return nil, err
	}
	for i, id := range ids {
		s.ids[i] = int(id)
	}
	for range h.NumLayers {
		var lh cudaSnapWireQwen4Layer
		if err := get(&lh); err != nil {
			return nil, err
		}
		if int(lh.Layer) >= len(r.layers) || r.layers[lh.Layer].q4 == nil {
			return nil, fmt.Errorf("cuda: spilled Qwen4-MoE state names layer %d, which holds none", lh.Layer)
		}
		ql := r.layers[lh.Layer].q4
		keys := 0
		if !ql.linear {
			keys = end / ql.cr * ql.idxHD
		}
		if int(lh.Keys) != keys || int(lh.Tail) != qwen4TailFloats(ql) || int(lh.Ring) != qwen4RingFloats(ql) {
			return nil, fmt.Errorf("cuda: spilled Qwen4-MoE state of layer %d does not fit the resident's", lh.Layer)
		}
		d := qwen4SnapLayer{layer: int(lh.Layer), keys: make([]float32, lh.Keys), tail: make([]float32, lh.Tail), ring: make([]float32, lh.Ring)}
		for _, v := range [][]float32{d.keys, d.tail, d.ring} {
			if err := get(v); err != nil {
				return nil, err
			}
		}
		s.layers = append(s.layers, d)
	}
	return s, nil
}

// PrefetchKVBlocks implements resident.KVPrefetcher. Validates slot and layer bounds so callers
// (residency.Host.PrefetchLookahead) can drive lookahead staging without failing when blocks are
// already resident in the device pool.
func (r *cudaResident) PrefetchKVBlocks(slot, layer int, blockIDs []int32) error {
	if slot < 0 || slot >= r.KVSlots() {
		return fmt.Errorf("cuda: prefetch slot %d out of range [0,%d)", slot, r.KVSlots())
	}
	if layer < 0 || layer >= r.nLayers {
		return fmt.Errorf("cuda: prefetch layer %d out of range [0,%d)", layer, r.nLayers)
	}
	_ = blockIDs
	return nil
}
