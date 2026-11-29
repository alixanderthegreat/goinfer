//go:build cuda

package cuda

import (
	"slices"
	"sync/atomic"
)

// Snapshot segments: a conversation's snapshots share their rows. A conversation's next snapshot is its last one plus a few
// hundred rows, and the slot it is taken from still holds the last one's rows exactly as they were copied down or restored. So
// a snapshot is a list of segments, each rows [a, b) of every held layer in a host buffer of its own, counted by the snapshots
// that hold it; and each slot keeps the segments its rows are still byte for byte (kvSnapSrc). A take shares those up to the
// first row written since and copies only the rows past them, and a recurrent model's state, which is every snapshot's own.
//
// The segments a slot keeps are not held: a slot answers for them while some snapshot does, and a take that finds one released
// copies its rows again. Every write of the slot's rows goes through kvWriteBegin (kvslotwrite.go), which cuts what the slot keeps
// at the first row written. A windowed model's snapshots share nothing: their window rows depend on where each one ends.

// snapSeg is rows [a, b) of a snapshot's held layers in host memory.
type snapSeg struct {
	a, b   int
	lo     int // a windowed layer holds rows from max(a, lo)
	layers []snapLayer
	host   atomic.Pointer[[]float32] // nil once the last snapshot holding it is released
	free   func()
	refs   atomic.Int32
}

// newSnapSeg allocates a segment of words, held once.
func newSnapSeg(a, b, lo int, layers []snapLayer, words int) *snapSeg {
	buf, free := allocHostRows(words)
	g := &snapSeg{a: a, b: b, lo: lo, layers: layers, free: free}
	g.host.Store(&buf)
	g.refs.Store(1)
	return g
}

// rows is the segment's host buffer, nil once it is released.
func (g *snapSeg) rows() []float32 {
	if p := g.host.Load(); p != nil {
		return *p
	}
	return nil
}

// first is the first position the segment holds of a layer laid out as sl.
func (g *snapSeg) first(sl snapLayer) int {
	if sl.win {
		return max(g.a, g.lo)
	}
	return g.a
}

// ref takes another hold on the segment, false when it is already released.
func (g *snapSeg) ref() bool {
	for {
		n := g.refs.Load()
		if n <= 0 {
			return false
		}
		if g.refs.CompareAndSwap(n, n+1) {
			return true
		}
	}
}

// unref gives up a hold; the last one returns the buffer.
func (g *snapSeg) unref() {
	if g.refs.Add(-1) == 0 {
		g.host.Store(nil)
		if g.free != nil {
			g.free()
		}
	}
}

// segsEnd is the row the segments, contiguous from 0, reach.
func segsEnd(segs []*snapSeg) int {
	if len(segs) == 0 {
		return 0
	}
	return segs[len(segs)-1].b
}

// snapSrc is what a slot's rows are byte for byte: segs, contiguous from row 0, for the rows below upto.
type snapSrc struct {
	segs []*snapSeg
	upto int
}

// kvSnapShareable returns the segments slot's rows below end still are, each held once more for the snapshot about to be taken, in
// order from row 0. Executor thread only.
func (r *cudaResident) kvSnapShareable(slot, end int) []*snapSeg {
	if r.kvWin || slot >= len(r.kvSnapSrc) || r.kvReleased(slot) || r.kvStopped[slot] || r.kvFloor[slot] > 0 {
		return nil
	}
	src := r.kvSnapSrc[slot]
	upto := min(src.upto, r.kvValid[slot], end)
	var out []*snapSeg
	for _, g := range src.segs {
		if g.b > upto || !g.ref() {
			break
		}
		out = append(out, g)
	}
	return out
}

// kvSnapHeld records that slot's rows below end are segs'. Executor thread only.
func (r *cudaResident) kvSnapHeld(slot int, segs []*snapSeg, end int) {
	if r.kvWin || slot >= len(r.kvSnapSrc) {
		return
	}
	r.kvSnapSrc[slot] = snapSrc{segs: slices.Clone(segs), upto: end}
}

// kvSnapRestored records a restore of s's rows [from, end) into slot, whose rows below from it kept: they are s's too when the slot
// kept s's own segments for them. Executor thread only.
func (r *cudaResident) kvSnapRestored(slot int, s *cudaKVSnapshot, from, end int) {
	if r.kvWin || slot >= len(r.kvSnapSrc) {
		return
	}
	src := r.kvSnapSrc[slot]
	same := from == 0 || src.upto >= from
	for i, g := range src.segs {
		if !same || g.a >= from {
			break
		}
		same = i < len(s.segs) && s.segs[i] == g
	}
	if !same {
		r.kvSnapSrc[slot] = snapSrc{}
		return
	}
	r.kvSnapHeld(slot, s.segs, end)
}

// kvSnapWritten cuts what slot's rows are at from, the first row a write is about to change. Executor thread only.
func (r *cudaResident) kvSnapWritten(slot, from int) {
	if slot >= len(r.kvSnapSrc) {
		return
	}
	src := &r.kvSnapSrc[slot]
	src.upto = min(src.upto, from)
	i := 0
	for i < len(src.segs) && src.segs[i].a < src.upto {
		i++
	}
	clear(src.segs[i:])
	src.segs = src.segs[:i]
}
