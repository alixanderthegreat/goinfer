//go:build cuda

package cuda

import (
	"slices"

	"github.com/townsendmerino/goinfer/decoder/resident"
	"github.com/townsendmerino/goinfer/internal/runtime/kvmgr"
)

// The MTP head's own context snapshots (resident.DrafterSnapshotter). The head's K/V over a conversation lives in its slot alone, so a
// generation for another request refills it with that request's rows; the target's snapshot of the conversation then restores the
// target but not the head, and on a model with recurrent state the conversation's next turn had to prefill the whole prompt cold. The
// drafter now keeps its context as it stood at the end of each prompt it was fed (its K/V rows through the prompt's last whole block,
// and the target's hidden state at the row before, which the next row pairs with), and puts it back when the target restores the same
// prompt's rows.

// mtpCtxSnapBytes is the host memory the drafter's context snapshots may hold, newest kept first. The head is one attention layer, about
// 2 KB a position at int8, so 512 MiB keeps three of an 80k-token conversation's.
const mtpCtxSnapBytes = 512 << 20

// mtpCtxSnapRows is the grain a kept context ends on: the KV manager's block.
const mtpCtxSnapRows = kvmgr.BlockRows

// mtpCtxSnap is one kept context: the head's K/V rows [0, len(ids)) and the hidden state at position len(ids)-1.
type mtpCtxSnap struct {
	ids    []int
	kv     resident.KVSnapshot
	hidden []float32
}

var _ resident.DrafterSnapshotter = (*mtpDrafter)(nil)

// KeepContext snapshots the head's context through the last whole block of ids, which it has just been fed, when the hidden state at that
// block's last row is still among those it keeps and the head's resident can hold the rows. A context already kept is not taken again.
func (d *mtpDrafter) KeepContext(ids []int) {
	end := len(ids) / mtpCtxSnapRows * mtpCtxSnapRows
	if end == 0 || end > d.ctxLen {
		return
	}
	hid := d.hiddenAt(end - 1)
	if hid == nil {
		return
	}
	for _, s := range d.ctxSnaps {
		if len(s.ids) == end && slices.Equal(s.ids, ids[:end]) {
			return
		}
	}
	kv, err := d.h.r.SnapshotKV(0, end)
	if err != nil {
		return
	}
	d.ctxSnaps = append([]mtpCtxSnap{{ids: slices.Clone(ids[:end]), kv: kv, hidden: slices.Clone(hid)}}, d.ctxSnaps...)
	var held int64
	for i, s := range d.ctxSnaps {
		if held += s.kv.Bytes(); held > mtpCtxSnapBytes && i > 0 {
			for _, old := range d.ctxSnaps[i:] {
				old.kv.Release()
			}
			d.ctxSnaps = d.ctxSnaps[:i]
			break
		}
	}
}

// RestoreContext puts back a kept context of exactly prompt[:end]: the head's K/V rows [0, end), its context length, and the hidden state
// at end-1 that the next row pairs with. False, with the head unchanged, when none is kept or the restore declines.
func (d *mtpDrafter) RestoreContext(prompt []int, end int) bool {
	if end <= 0 || end > len(prompt) {
		return false
	}
	for _, s := range d.ctxSnaps {
		if len(s.ids) != end || !slices.Equal(s.ids, prompt[:end]) {
			continue
		}
		if d.h.r.RestoreKV(s.kv, 0, end) != nil {
			return false
		}
		d.ctxLen = end
		for i := range d.histPos {
			d.histPos[i] = -1
		}
		p := end - 1
		d.hist[p%mtpHist], d.histPos[p%mtpHist] = slices.Clone(s.hidden), p
		return true
	}
	return false
}
