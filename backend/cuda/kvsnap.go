//go:build cuda

package cuda

import (
	"fmt"
	"runtime"
	"slices"
	"sync"
	"sync/atomic"

	gpu "github.com/townsendmerino/goinfer/backend/cuda/internal/gpudev"
	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/decoder/resident"
	"github.com/townsendmerino/goinfer/internal/runtime/kvmgr"
	"github.com/townsendmerino/goinfer/internal/runtime/residency"
)

// Prefix snapshots: a slot's KV rows in host memory, and back. It is CopyKV with
// a host buffer for the other slot, over the same slot storage:
//
//   - A full-attention or MLA latent layer holds rows [0, end) of each buffer it has.
//   - A layer that reads another layer's KV holds nothing: it aliases its source.
//   - A windowed layer holds the rows its window and the rollback need behind end: [lo, end) with
//     lo = max(base, end-(window-1)-rollback), as CopyKV copies them. A restore to position q <= end writes
//     [max(lo, q-(window-1)-rollback), q) and sets the slot's window base to that first row.
//
// Rows are read and written through the slot's tables (kvpool.go).
//
//   - A recurrent model's snapshot also holds every recurrent layer's conv ring and state as they stand after row end-1 (Gated-DeltaNet's
//     dnWin and dnState, Mamba-2's mbWin and mbSSM), and a Qwen4-MoE resident's own per-sequence state (qwen4Snap), so it restores to
//     exactly end. It is taken between two calls of a prefill (ResidentPrefillSubsystem, or the decoder's cut of a per-token one), when
//     the state belongs to that position.
//
// The host buffer is one allocation of ordinary (pageable) memory per snapshot (allocHostRows), made when the snapshot is taken and returned
// when it is released: nothing is held while no snapshot is. It is not page-locked: locking costs about 0.5 ms a MiB (a 275 MiB snapshot paid
// 139 ms to allocate and 49 ms to free against 22 ms to copy), where an ordinary buffer copies at 5 to 9 GB/s
// (docs/measurements/kv8-overlap-2026-11/README.md). Every device copy is an executor job that synchronises the stream, so a snapshot read after the prefill that
// wrote the rows and before the decode that would move the ring, and a restore is complete before the prefill that continues from it.

// cudaKVSnapshot is one prefix's KV in host memory: its rows in segments (snapSeg), each rows [a, b) of every held layer, and a recurrent
// model's state in a buffer of its own. A snapshot taken from a slot whose rows are still those of an earlier snapshot's segments shares them
// (kvsnapseg.go) and copies only the rows past them and the state.
type cudaKVSnapshot struct {
	r        *cudaResident
	rows     int // positions [0, rows) are held; for a windowed layer only [lo, rows)
	lo       int // the first row a windowed layer holds, 0 with none
	segs     []*snapSeg
	rec      []snapRecurrent           // a recurrent model's per-layer state, offsets in recHost; empty otherwise
	q4       *qwen4Snap                // a Qwen4-MoE resident's own per-sequence state; nil on any other model
	recHost  atomic.Pointer[[]float32] // nil once released
	recFree  func()
	released atomic.Bool
	bytes    int64
	// the geometry the rows were laid out for: a restore into another one is refused
	ctxCap, window, slack int
	win, half, i8         bool
	once                  sync.Once
}

// snapLayer is where one layer's K and V rows sit in the host buffer, in float32 words (a layer that holds f16 or int8 is copied as raw
// words), and on an int8 layer its K and V scale rows, scaleWords (one per KV head) a position.
type snapLayer struct {
	held         bool // false for a layer that aliases another's KV
	win          bool
	kOff, vOff   int
	hasV         bool
	rowWords     int // words a position takes
	ksOff, vsOff int
	scaleWords   int // 0 on a layer that holds no int8
}

// snapRecurrent is where one recurrent layer's conv ring and recurrent state sit in the host buffer, in float32 words.
type snapRecurrent struct {
	layer                        int
	winOff, winWords, stOff, stW int
}

// recRows is the snapshot's recurrent state buffer, nil once it is released or with no recurrent layer.
func (s *cudaKVSnapshot) recRows() []float32 {
	if p := s.recHost.Load(); p != nil {
		return *p
	}
	return nil
}

func (s *cudaKVSnapshot) Rows() int    { return s.rows }
func (s *cudaKVSnapshot) Bytes() int64 { return s.bytes }

// Serves implements decoder.ResidentKVSnapshot.
func (s *cudaKVSnapshot) Serves(end int) bool {
	r := s.r
	if end <= 0 || end > s.rows || end%kvmgr.BlockRows != 0 || s.released.Load() {
		return false
	}
	if len(s.rec) > 0 && end != s.rows {
		return false // the state is the one after the last row
	}
	if s.ctxCap != r.ctxCap || s.win != r.kvWin || s.window != r.kvWindow || s.slack != r.kvSlack || s.half != r.kvF16 || s.i8 != r.kvI8 {
		return false
	}
	return !s.win || end-(s.window-1) >= s.lo
}

// Release implements decoder.ResidentKVSnapshot.
func (s *cudaKVSnapshot) Release() {
	s.once.Do(func() {
		s.released.Store(true)
		s.recHost.Store(nil)
		if s.recFree != nil {
			s.recFree()
		}
		for _, g := range s.segs {
			g.unref()
		}
	})
}

// snapshotDecline is the refusal that needs no slot: the same ones CopyKV makes.
func (r *cudaResident) snapshotDecline(end int) *residency.KVCopyDecline {
	switch {
	case end > r.ctxCap:
		return &residency.KVCopyDecline{Reason: fmt.Sprintf("rows up to %d are past the %d-position cache", end, r.ctxCap)}
	}
	return nil
}

// KVSnapshotRecurrent is decoder.ResidentKVSubsystem's: a recurrent model's snapshots carry its state.
func (r *cudaResident) KVSnapshotRecurrent() bool { return r.recurrent() }

// snapshotRecurrentLayout places every recurrent layer's conv ring and state after words, and returns them and the words in all.
func (r *cudaResident) snapshotRecurrentLayout(words int) ([]snapRecurrent, int) {
	if !r.recurrent() {
		return nil, words
	}
	var out []snapRecurrent
	for l := range r.layers {
		Ly := &r.layers[l]
		if !Ly.isRecurrent() {
			continue
		}
		live := Ly.recurrentLive()
		d := snapRecurrent{layer: l, winOff: words, winWords: live.win.Len()}
		words += d.winWords
		d.stOff, d.stW = words, live.state.Len()
		words += d.stW
		out = append(out, d)
	}
	return out, words
}

// snapshotLayout lays the held rows out in the host buffer for a snapshot to end whose windowed layers start at lo, and returns the
// layers and the words in all.
func (r *cudaResident) snapshotLayout(end, lo int) ([]snapLayer, int) { return r.segLayout(0, end, lo) }

// segLayout lays out a segment's rows [a, b), a windowed layer's from max(a, lo), and returns the layers and the words in all.
func (r *cudaResident) segLayout(a, b, lo int) ([]snapLayer, int) {
	out := make([]snapLayer, len(r.layers))
	words := 0
	for l := range r.layers {
		Ly := &r.layers[l]
		if Ly.kvShared || Ly.noKV() {
			continue // an alias holds its source's rows; a recurrent or feed-forward-only layer has no K/V (snapshotRecurrentLayout holds a recurrent layer's state)
		}
		sl := snapLayer{held: true, win: Ly.kvWin, rowWords: Ly.kvDim * r.kvElem(l) / 4, hasV: r.vc[l].Len() != 0}
		rows := b - a
		if Ly.kvWin {
			rows = b - max(a, lo)
		}
		sl.kOff = words
		words += rows * sl.rowWords
		if sl.hasV {
			sl.vOff = words
			words += rows * sl.rowWords
		}
		if Ly.kvI8 {
			sl.scaleWords = Ly.nKV
			sl.ksOff = words
			words += rows * sl.scaleWords
			if sl.hasV { // V's scales only beside a V
				sl.vsOff = words
				words += rows * sl.scaleWords
			}
		}
		out[l] = sl
	}
	return out, words
}

// KVSnapshotBytes implements decoder.ResidentKVSubsystem. A windowed layer's start is taken at its earliest, so it is an upper bound.
func (r *cudaResident) KVSnapshotBytes(end int) int64 {
	if end <= 0 || end%kvmgr.BlockRows != 0 || r.snapshotDecline(end) != nil {
		return 0
	}
	lo := 0
	if r.kvWin {
		lo = max(0, end-(r.kvWindow-1)-r.kvRollback())
	}
	_, words := r.snapshotLayout(end, lo)
	_, words = r.snapshotRecurrentLayout(words)
	return int64(words)*4 + r.qwen4SnapBytes(end)
}

// KVSnapshotRollback implements decoder.ResidentKVSubsystem.
func (r *cudaResident) KVSnapshotRollback() int {
	if !r.kvWin {
		return 0
	}
	return r.kvRollback()
}

// SnapshotKV implements decoder.ResidentKVSubsystem.
func (r *cudaResident) SnapshotKV(slot, end int) (resident.KVSnapshot, error) {
	switch {
	case slot < 0 || slot >= r.KVSlots():
		return nil, fmt.Errorf("cuda: SnapshotKV slot %d of %d", slot, r.KVSlots())
	case end <= 0 || end%kvmgr.BlockRows != 0:
		return nil, fmt.Errorf("cuda: SnapshotKV rows [0, %d) are not whole %d-row blocks", end, kvmgr.BlockRows)
	}
	if d := r.snapshotDecline(end); d != nil {
		return nil, d
	}
	var s *cudaKVSnapshot
	err := r.do(func() error {
		if r.kvFloor[slot] > 0 {
			return &residency.KVCopyDecline{Reason: fmt.Sprintf("slot %d's upload holds rows only for prefixes of at least %d", slot, r.kvFloor[slot])}
		}
		if d := r.qwen4SnapDecline(end); d != nil {
			return d
		}
		var e error
		s, e = r.snapshotKV(slot, end)
		return e
	})
	if err != nil {
		return nil, err
	}
	return s, nil
}

// snapshotKV is SnapshotKV's job: the rows the slot still holds as an earlier snapshot's segments are shared (kvSnapShareable), the rest
// and any recurrent state are copied down. Executor thread only.
func (r *cudaResident) snapshotKV(slot, end int) (*cudaKVSnapshot, error) {
	lo := 0
	if r.kvWin {
		if !decoder.KVWindowReusable(r.kvBases[slot], end, r.kvWindow) {
			return nil, &residency.KVCopyDecline{Reason: fmt.Sprintf("slot %d's windowed layers hold rows from %d; position %d needs them from %d; %s",
				slot, r.kvBases[slot], end, end-(r.kvWindow-1), r.kvBudgetText())}
		}
		lo = max(0, r.kvBases[slot], end-(r.kvWindow-1)-r.kvRollback())
	}
	_, words := r.snapshotLayout(end, lo)
	rec, recWords := r.snapshotRecurrentLayout(0)
	if err := r.stream.Sync(); err != nil { // the prefill that wrote the rows has finished
		return nil, err
	}
	s := &cudaKVSnapshot{r: r, rows: end, lo: lo, rec: rec, bytes: int64(words+recWords) * 4,
		ctxCap: r.ctxCap, window: r.kvWindow, slack: r.kvSlack, win: r.kvWin, half: r.kvF16, i8: r.kvI8}
	s.segs = r.kvSnapShareable(slot, end)
	runtime.SetFinalizer(s, (*cudaKVSnapshot).Release) // a backstop: the store releases every snapshot it drops
	if k := segsEnd(s.segs); k < end {
		g, err := r.downloadSeg(slot, k, end, lo)
		if err != nil {
			s.Release()
			return nil, err
		}
		s.segs = append(s.segs, g)
	}
	if recWords > 0 {
		buf, free := allocHostRows(recWords)
		s.recHost.Store(&buf)
		s.recFree = free
		for _, d := range rec {
			pair := r.layers[d.layer].recurrentOf(slot)
			if err := gpu.Download(pair.win, buf[d.winOff:d.winOff+d.winWords]); err != nil {
				s.Release()
				return nil, err
			}
			if d.stW == 0 {
				continue
			}
			if err := gpu.Download(pair.state, buf[d.stOff:d.stOff+d.stW]); err != nil {
				s.Release()
				return nil, err
			}
		}
	}
	q4, err := r.snapshotQwen4(end)
	if err != nil {
		s.Release()
		return nil, err
	}
	s.q4 = q4
	s.bytes += r.qwen4SnapBytes(end)
	r.kvSnapHeld(slot, s.segs, end)
	return s, nil
}

// downloadSeg copies slot's rows [a, b) (a windowed layer's from max(a, lo)) into a new segment. Executor thread only.
func (r *cudaResident) downloadSeg(slot, a, b, lo int) (*snapSeg, error) {
	layers, words := r.segLayout(a, b, lo)
	g := newSnapSeg(a, b, lo, layers, words)
	buf := g.rows()
	for l := range r.layers {
		sl := layers[l]
		if !sl.held {
			continue
		}
		from := g.first(sl)
		err := r.kvRowRuns(slot, r.kvGroupOf(l), from, b, func(p, n, row int) error {
			h, words := (p-from)*sl.rowWords, n*sl.rowWords
			if err := gpu.Download(r.kc[l].At(row*sl.rowWords*4), buf[sl.kOff+h:sl.kOff+h+words]); err != nil {
				return err
			}
			if sl.scaleWords > 0 {
				hs, sw := (p-from)*sl.scaleWords, n*sl.scaleWords
				if err := gpu.Download(r.ksc[l].At(row*sl.scaleWords*4), buf[sl.ksOff+hs:sl.ksOff+hs+sw]); err != nil {
					return err
				}
				if sl.hasV {
					if err := gpu.Download(r.vsc[l].At(row*sl.scaleWords*4), buf[sl.vsOff+hs:sl.vsOff+hs+sw]); err != nil {
						return err
					}
				}
			}
			if !sl.hasV {
				return nil
			}
			return gpu.Download(r.vc[l].At(row*sl.rowWords*4), buf[sl.vOff+h:sl.vOff+h+words])
		})
		if err != nil {
			g.unref()
			return nil, err
		}
	}
	return g, nil
}

// RestoreKV implements decoder.ResidentKVSubsystem.
func (r *cudaResident) RestoreKV(h resident.KVSnapshot, slot, end int) error {
	return r.RestoreKVTail(h, slot, 0, end)
}

// RestoreKVTail implements resident.KVTailRestorer: RestoreKV for a slot that holds the snapshot's rows [0, start) already. The rows
// below start stay when the slot answers for them, as CopyDemotedKV keeps its destination's: a live slot that wrote at least that far.
func (r *cudaResident) RestoreKVTail(h resident.KVSnapshot, slot, start, end int) error {
	s, ok := h.(*cudaKVSnapshot)
	switch {
	case start < 0 || start > end || start%kvBlock != 0:
		return fmt.Errorf("cuda: RestoreKVTail from row %d to %d is not a whole number of %d-row blocks below the end", start, end, kvBlock)
	case !ok || s == nil || s.r != r:
		return fmt.Errorf("cuda: RestoreKV of a snapshot another resident took")
	case slot < 0 || slot >= r.KVSlots():
		return fmt.Errorf("cuda: RestoreKV slot %d of %d", slot, r.KVSlots())
	case end <= 0 || end%kvmgr.BlockRows != 0:
		return fmt.Errorf("cuda: RestoreKV rows [0, %d) are not whole %d-row blocks", end, kvmgr.BlockRows)
	case !s.Serves(end):
		return &residency.KVCopyDecline{Reason: fmt.Sprintf("the snapshot's %d rows (windowed layers from %d) cannot serve a restore to %d, or the geometry changed", s.rows, s.lo, end)}
	}
	return r.do(func() error {
		from := min(start, r.kvValid[slot]/kvBlock*kvBlock)
		if r.kvReleased(slot) || r.kvStopped[slot] || r.kvFloor[slot] > 0 {
			from = 0
		}
		return r.restoreKV(s, slot, from, end)
	})
}

// restoreKV is RestoreKV's job, for rows [from, end): rows below from are the slot's own, and stay. A failure on a released or stopped slot leaves it
// as it was, and so does one on a live slot that gave up no row it answers for: a *decoder.KVCopyDecline, and the caller may go on with whatever else
// it had. Executor thread only.
func (r *cudaResident) restoreKV(s *cudaKVSnapshot, slot, from, end int) error {
	w := r.kvWriteBegin(slot, from)
	held := slices.Clone(r.kvTabs[slot].ids[kvGroupFull])
	valid := r.kvValid[slot]
	mapped, err := r.restoreKVRows(s, slot, w.from, end)
	if err != nil {
		lost := w.from
		if !mapped && !r.kvWin { // no row was written: only a block a copy on write replaced is lost, and they go in order. A window's map also drops its old rows
			lost = end
			for b, id := range held {
				if id != 0 && id != r.kvTabs[slot].ids[kvGroupFull][b] {
					lost = b * kvBlock
					break
				}
			}
		}
		r.kvWriteFailed(w, lost)
		if w.fresh || r.kvValid[slot] == valid {
			return &residency.KVCopyDecline{Reason: err.Error()}
		}
		return err
	}
	r.kvUseTick++
	r.kvSlotUse[slot] = r.kvUseTick
	r.kvWriteDone(w, end)
	r.kvSnapRestored(slot, s, w.from, end)
	return nil
}

// restoreKVRows maps slot's blocks and writes the snapshot's rows [from, end), and returns once they are on the device; mapped says whether it got as
// far as writing. Executor thread only.
func (r *cudaResident) restoreKVRows(s *cudaKVSnapshot, slot, from, end int) (mapped bool, err error) {
	lo := 0
	if r.kvWin {
		lo = max(s.lo, end-(r.kvWindow-1)-r.kvRollback())
	}
	if err := r.stream.Sync(); err != nil {
		return false, err
	}
	if err := r.kvMap(slot, kvGroupFull, from, end); err != nil {
		return false, err
	}
	if r.kvWin {
		if err := r.kvMap(slot, kvGroupWin, lo, end); err != nil {
			return false, err
		}
	}
	if err := r.kvFlushTabs(slot); err != nil {
		return false, err
	}
	if s.released.Load() {
		return false, fmt.Errorf("cuda: RestoreKV of a released snapshot")
	}
	for _, g := range s.segs {
		if g.a >= end {
			break
		}
		buf := g.rows()
		if buf == nil {
			return false, fmt.Errorf("cuda: RestoreKV of a released snapshot")
		}
		for l := range r.layers {
			sl := g.layers[l]
			if !sl.held {
				continue
			}
			first := g.first(sl) // the first position the segment holds
			start := max(from, first)
			if sl.win {
				start = max(lo, first)
			}
			stop := min(end, g.b)
			if start >= stop {
				continue
			}
			err := r.kvRowRuns(slot, r.kvGroupOf(l), start, stop, func(p, n, row int) error {
				h, words := (p-first)*sl.rowWords, n*sl.rowWords
				if err := gpu.Upload(r.kc[l].At(row*sl.rowWords*4), buf[sl.kOff+h:sl.kOff+h+words]); err != nil {
					return err
				}
				if sl.scaleWords > 0 {
					hs, sw := (p-first)*sl.scaleWords, n*sl.scaleWords
					if err := gpu.Upload(r.ksc[l].At(row*sl.scaleWords*4), buf[sl.ksOff+hs:sl.ksOff+hs+sw]); err != nil {
						return err
					}
					if sl.hasV {
						if err := gpu.Upload(r.vsc[l].At(row*sl.scaleWords*4), buf[sl.vsOff+hs:sl.vsOff+hs+sw]); err != nil {
							return err
						}
					}
				}
				if !sl.hasV {
					return nil
				}
				return gpu.Upload(r.vc[l].At(row*sl.rowWords*4), buf[sl.vOff+h:sl.vOff+h+words])
			})
			if err != nil {
				return true, err
			}
		}
	}
	buf := s.recRows()
	if len(s.rec) > 0 && buf == nil {
		return true, fmt.Errorf("cuda: RestoreKV of a released snapshot")
	}
	for _, d := range s.rec {
		Ly := &r.layers[d.layer]
		pair := Ly.recurrentOf(slot)
		if pair.win.Len() != d.winWords || pair.state.Len() != d.stW {
			return true, fmt.Errorf("cuda: RestoreKV: layer %d's recurrent state is %d+%d words, the snapshot's %d+%d", d.layer, pair.win.Len(), pair.state.Len(), d.winWords, d.stW)
		}
		if err := gpu.Upload(pair.win, buf[d.winOff:d.winOff+d.winWords]); err != nil {
			return true, err
		}
		if d.stW == 0 {
			continue
		}
		if err := gpu.Upload(pair.state, buf[d.stOff:d.stOff+d.stW]); err != nil {
			return true, err
		}
	}
	if err := r.restoreQwen4(s.q4); err != nil {
		return true, err
	}
	if r.kvWin {
		r.kvBases[slot] = lo
	}
	return true, r.stream.Sync()
}
