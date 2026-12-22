//go:build cuda

package cuda

import (
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
)

// A Qwen4-MoE resident keeps, beside each KV slot's K/V rows and DeltaNet state (recSlots), the sequence state its own blocks read
// and write: the token history the n-gram hashes read, the m-RoPE triples of its indexer blocks' first rows, and in each layer the
// indexer's compressed keys and unfinished block, and the n-gram block's conv ring (resetQwen4State and qwen4Snap name the same
// state). The hyper-connection streams are not on the list: each token computes them afresh. Every KV slot past the first holds its
// own copy, and UseKVSlot points the resident at the bound slot's, as it does the DeltaNet windows and states.

// qwen4Slot is one KV slot's Qwen4-MoE sequence state, held while another slot is bound. Its layers are indexed as r.layers; a layer
// without a buffer holds the zero Buffer.
type qwen4Slot struct {
	tok     int
	ids     []int
	blkRope Buffer
	blkHost []int32
	blkN    int
	layers  []qwen4SlotLayer
}

// qwen4SlotLayer is one layer's share of a qwen4Slot.
type qwen4SlotLayer struct{ keys, tail, ring Buffer }

// allocQwen4Slots gives every KV slot past the first its own zeroed Qwen4-MoE sequence state, the first keeping what the upload and
// allocQwen4Scratch allocated. Called after allocQwen4Scratch, when the slot count and the context are decided; kvChargedBytes
// prices each slot's compressed keys and block triples, and qwen4SlotStateCharged its tails and rings.
func (r *cudaResident) allocQwen4Slots() {
	q := r.q4
	slots := r.KVSlots()
	if q == nil || slots < 2 {
		return
	}
	q.slots = make([]qwen4Slot, slots)
	q.slots[0] = r.qwen4LiveSlot()
	for s := 1; s < slots; s++ {
		d := qwen4Slot{tok: -1, blkHost: make([]int32, len(q.blkHost)), layers: make([]qwen4SlotLayer, len(r.layers))}
		func() {
			defer r.onLine(mem.LineKV)() // as allocQwen4Scratch charges the first slot's keys
			d.blkRope = r.ai(3 * q.maxBlocks)
			for l := range r.layers {
				if ql := r.layers[l].q4; ql != nil && !ql.linear {
					d.layers[l].keys = r.af(ql.keyBlocks * ql.idxHD)
				}
			}
		}()
		func() {
			defer r.onLine(mem.LineState)() // as the upload charges the first slot's tails and rings
			for l := range r.layers {
				ql := r.layers[l].q4
				if ql == nil {
					continue
				}
				if ql.tail != (Buffer{}) {
					d.layers[l].tail = r.up32(make([]float32, ql.tailFloats))
				}
				if ql.ple != nil {
					d.layers[l].ring = r.up32(make([]float32, max(ql.ple.ringFloats, 1)))
				}
			}
		}()
		q.slots[s] = d
	}
	q.bound = 0
}

// qwen4SlotPlant is a test's fault in bindQwen4Slot (qwen4Resident.slotPlant), the plants of
// TestQwen4Slots_conversationsKeepTheirOwnState; production leaves it qwen4SlotPlantNone.
type qwen4SlotPlant int

const (
	qwen4SlotPlantNone qwen4SlotPlant = iota
	// qwen4SlotPlantNoSwitch leaves the Qwen4-MoE state bound when UseKVSlot switches slots, as a resident without it would.
	qwen4SlotPlantNoSwitch
	// qwen4SlotPlantSharedBuffers switches the token history and block triples but leaves every layer's keys, tails and rings bound,
	// as a resident that kept those once would.
	qwen4SlotPlantSharedBuffers
)

// qwen4LiveSlot is the state the resident reads now, the bound slot's.
func (r *cudaResident) qwen4LiveSlot() qwen4Slot {
	q := r.q4
	d := qwen4Slot{tok: q.tok, ids: q.ids, blkRope: q.blkRope, blkHost: q.blkHost, blkN: q.blkN, layers: make([]qwen4SlotLayer, len(r.layers))}
	for l := range r.layers {
		if ql := r.layers[l].q4; ql != nil {
			d.layers[l] = qwen4SlotLayer{keys: ql.keys, tail: ql.tail}
			if ql.ple != nil {
				d.layers[l].ring = ql.ple.ring
			}
		}
	}
	return d
}

// bindQwen4Slot keeps the bound slot's state, whose host history may have grown or moved since it was bound, and points the
// resident at slot i's. A resident with one slot holds nothing to switch.
func (r *cudaResident) bindQwen4Slot(i int) {
	q := r.q4
	if q == nil || i >= len(q.slots) || i == q.bound || q.slotPlant == qwen4SlotPlantNoSwitch {
		return
	}
	q.slots[q.bound] = r.qwen4LiveSlot()
	d := q.slots[i]
	q.tok, q.ids, q.blkRope, q.blkHost, q.blkN = d.tok, d.ids, d.blkRope, d.blkHost, d.blkN
	q.bound = i
	if q.slotPlant == qwen4SlotPlantSharedBuffers {
		return
	}
	for l := range r.layers {
		if ql := r.layers[l].q4; ql != nil {
			ql.keys, ql.tail = d.layers[l].keys, d.layers[l].tail
			if ql.ple != nil {
				ql.ple.ring = d.layers[l].ring
			}
		}
	}
}

// qwen4SlotStateCharged is what one KV slot past the first costs in Qwen4-MoE state that does not grow with the context: each layer's
// indexer tail and n-gram ring, as the device charges them. 0 on any other model.
func (r *cudaResident) qwen4SlotStateCharged() int64 {
	var n int64
	for l := range r.layers {
		ql := r.layers[l].q4
		if ql == nil {
			continue
		}
		if ql.tailFloats > 0 && !ql.linear {
			n += chargedBytes(int64(ql.tailFloats) * 4)
		}
		if ql.ple != nil {
			n += chargedBytes(int64(max(ql.ple.ringFloats, 1)) * 4)
		}
	}
	return n
}

// slotStateCharged is what each KV slot past the first costs in state beside its K/V pools: the recurrent windows and states, and a
// Qwen4-MoE model's tails and rings.
func (r *cudaResident) slotStateCharged() int64 {
	return r.recurrentStateCharged() + r.qwen4SlotStateCharged()
}
