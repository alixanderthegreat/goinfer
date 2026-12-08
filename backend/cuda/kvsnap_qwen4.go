//go:build cuda

package cuda

import (
	"fmt"
	"slices"

	gpu "github.com/townsendmerino/goinfer/backend/cuda/internal/gpudev"
	"github.com/townsendmerino/goinfer/internal/runtime/residency"
)

// qwen4Snap is the per-sequence state a Qwen4-MoE resident keeps outside the KV rows and the DeltaNet state, as it stood after a
// snapshot's last row: the token history the n-gram hashes read, and per layer the QSA indexer's compressed keys of the complete blocks,
// its tail of the unfinished block's raw keys, and the n-gram block's conv ring. A snapshot of a Qwen4-MoE resident carries one, and a
// restore puts it back with the rows, so the slot continues at the snapshot's end as the sequence that wrote it would. It is ordinary
// host memory, read only after it is taken; the garbage collector frees it with the snapshot. An image turn's snapshot also carries
// the m-RoPE triples of its blocks' first rows (blk, qwen4Resident.blkRope's), which a key compressed after the restore rotates at.
type qwen4Snap struct {
	ids    []int
	blk    []int32
	layers []qwen4SnapLayer
}

// qwen4SnapLayer is one Qwen4-MoE layer's share of a qwen4Snap: keys holds the complete blocks' rows, tail and ring the whole buffers.
// A linear layer has no keys or tail, and a layer without the n-gram block no ring.
type qwen4SnapLayer struct {
	layer            int
	keys, tail, ring []float32
}

// qwen4SnapBytes is the host memory the qwen4Snap of a snapshot to end takes, 0 on any other model.
func (r *cudaResident) qwen4SnapBytes(end int) int64 {
	if r.q4 == nil {
		return 0
	}
	floats := 0
	for l := range r.layers {
		ql := r.layers[l].q4
		if ql == nil {
			continue
		}
		if !ql.linear {
			floats += end / ql.cr * ql.idxHD
		}
		floats += qwen4TailFloats(ql) + qwen4RingFloats(ql)
	}
	return int64(floats)*4 + int64(end)*8 + int64(3*((end+r.q4.p.cr-1)/r.q4.p.cr))*4
}

// qwen4SnapDecline refuses a snapshot to end of a Qwen4-MoE resident whose state is not the state after position end-1: its token
// history must have exactly end ids, or the conv rings and the indexer tails belong to another position. Executor thread only.
func (r *cudaResident) qwen4SnapDecline(end int) *residency.KVCopyDecline {
	if q := r.q4; q != nil && len(q.ids) != end {
		return &residency.KVCopyDecline{Reason: fmt.Sprintf("the Qwen4-MoE state stands after %d tokens, not the snapshot's %d", len(q.ids), end)}
	}
	return nil
}

// snapshotQwen4 copies the Qwen4-MoE state for a snapshot to end into host memory, nil on any other model. Executor thread only, after
// the stream has finished the prefill that wrote it.
func (r *cudaResident) snapshotQwen4(end int) (*qwen4Snap, error) {
	q := r.q4
	if q == nil {
		return nil, nil
	}
	s := &qwen4Snap{ids: slices.Clone(q.ids[:end]), blk: slices.Clone(q.blkHost[:3*min(q.blkN, (end+q.p.cr-1)/q.p.cr)])}
	for l := range r.layers {
		ql := r.layers[l].q4
		if ql == nil {
			continue
		}
		d := qwen4SnapLayer{layer: l, tail: make([]float32, qwen4TailFloats(ql)), ring: make([]float32, qwen4RingFloats(ql))}
		if !ql.linear {
			d.keys = make([]float32, end/ql.cr*ql.idxHD)
		}
		for _, c := range []struct {
			b   Buffer
			dst []float32
		}{{ql.keys, d.keys}, {ql.tail, d.tail}, {qwen4Ring(ql), d.ring}} {
			if len(c.dst) == 0 {
				continue
			}
			if err := gpu.Download(c.b, c.dst); err != nil {
				return nil, err
			}
		}
		s.layers = append(s.layers, d)
	}
	return s, nil
}

// qwen4TailFloats is the floats of ql's indexer tail a snapshot holds, 0 on a linear layer.
func qwen4TailFloats(ql *qwen4Layer) int {
	if ql.linear {
		return 0
	}
	return ql.tailFloats
}

// qwen4RingFloats is the floats of ql's n-gram conv ring a snapshot holds, 0 on a layer without the n-gram block.
func qwen4RingFloats(ql *qwen4Layer) int {
	if ql.ple == nil {
		return 0
	}
	return ql.ple.ringFloats
}

// qwen4Ring is ql's n-gram conv ring, the zero Buffer on a layer without the n-gram block.
func qwen4Ring(ql *qwen4Layer) Buffer {
	if ql.ple == nil {
		return Buffer{}
	}
	return ql.ple.ring
}

// restoreQwen4 writes s back: the indexer keys of the complete blocks, every tail and ring, and the token history. Executor thread only;
// the uploads are synchronous.
func (r *cudaResident) restoreQwen4(s *qwen4Snap) error {
	q := r.q4
	switch {
	case q == nil && s == nil:
		return nil
	case q == nil || s == nil:
		return fmt.Errorf("cuda: RestoreKV: a Qwen4-MoE snapshot and resident must go together")
	}
	for _, d := range s.layers {
		ql := r.layers[d.layer].q4
		if ql == nil || len(d.tail) != qwen4TailFloats(ql) || len(d.ring) != qwen4RingFloats(ql) || len(d.keys) > ql.keyBlocks*ql.idxHD {
			return fmt.Errorf("cuda: RestoreKV: layer %d's Qwen4-MoE state does not fit the snapshot's", d.layer)
		}
		for _, c := range []struct {
			b   Buffer
			src []float32
		}{{ql.keys, d.keys}, {ql.tail, d.tail}, {qwen4Ring(ql), d.ring}} {
			if len(c.src) == 0 {
				continue
			}
			if err := gpu.Upload(c.b, c.src); err != nil {
				return err
			}
		}
	}
	if len(s.blk) > len(q.blkHost) {
		return fmt.Errorf("cuda: RestoreKV: the snapshot's %d m-RoPE block rows do not fit the resident's %d", len(s.blk)/3, len(q.blkHost)/3)
	}
	copy(q.blkHost, s.blk)
	if len(s.blk) > 0 {
		if err := gpu.Upload(q.blkRope, s.blk); err != nil {
			return err
		}
	}
	q.blkN = len(s.blk) / 3
	q.ids = append(q.ids[:0], s.ids...)
	return nil
}
