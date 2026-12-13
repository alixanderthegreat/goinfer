//go:build cuda

package cuda

import (
	"errors"
	"fmt"
	"os"
	"sync"
	"sync/atomic"
	"time"
	"unsafe"

	"github.com/townsendmerino/aikit/v2/mmap"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
)

// A released Qwen4-MoE checkpoint's n-gram table is tens of GB that the load leaves mapped from the file (DiskShards), and a token
// reads one row from each of its hash heads: rows a page apart, so on a cold page cache a prompt's rows are a page fault each,
// taken one at a time on the thread that gathers them. A prompt's prefill therefore asks the kernel for its rows ahead of the
// passes (qwen4Prefetch: MADV_WILLNEED, which queues the reads and returns), and a pass gathers its rows on qwen4GatherWorkers
// goroutines. A decode step asks for its one token's rows together before reading them (qwen4NgramRows). None of it changes a value:
// the rows are the table's, read by the gather as before.

// qwen4GatherWorkers is how many goroutines a pass's gather of mapped n-gram rows takes (qwen4GatherRows).
const qwen4GatherWorkers = 8

// qwen4PrefetchAhead bounds how far the prefetch runs ahead of the gather, in positions, so a long prompt's early rows are not
// evicted by its later ones before a pass reads them.
const qwen4PrefetchAhead = 8192

// qwen4NgramState is the n-gram rows' prefill bookkeeping on qwen4Resident.
type qwen4NgramState struct {
	// gathered is the first position no pass has gathered yet; the prefetch waits while it is qwen4PrefetchAhead behind.
	gathered atomic.Int64
	// serial gathers every row on the pass's thread and prefetches nothing: a test's comparison arm.
	serial bool
}

// qwen4NgramRowIDs appends to rows the table row of each hash head for the token at pos: the hashes of the 2..n-grams ending at the
// token, each earlier token replaced by EOS when an EOS or the sequence's start lies between, heads in order.
func qwen4NgramRowIDs(rows []int64, ids []int, pos int, p *qwen4Params, w *archparts.Qwen4PLEWeights) ([]int64, error) {
	var shifted [16]int64
	if p.ngram > len(shifted) {
		return rows, fmt.Errorf("cuda qwen4: n-gram size %d", p.ngram)
	}
	shifted[0] = int64(ids[pos])
	for s := 1; s < p.ngram; s++ {
		shifted[s] = int64(p.eos)
		if pos-s < 0 {
			continue
		}
		cut := false
		for j := pos - s; j < pos; j++ {
			cut = cut || ids[j] == p.eos
		}
		if !cut {
			shifted[s] = int64(ids[pos-s])
		}
	}
	for n := 2; n <= p.ngram; n++ {
		mixed := shifted[0] * w.LayerMultipliers[0]
		for k := 1; k < n; k++ {
			mixed ^= shifted[k] * w.LayerMultipliers[k]
		}
		for h := range p.perNgram {
			hi := (n-2)*p.perNgram + h
			row := mixed % w.HeadVocabSizes[hi]
			if row < 0 {
				row += w.HeadVocabSizes[hi]
			}
			rows = append(rows, row+w.HeadOffsets[hi])
		}
	}
	return rows, nil
}

// qwen4GatherRows is qwen4NgramRows for the M tokens from start into dst (pleEmbed floats a token), on qwen4GatherWorkers goroutines
// when the table is mapped and serial is false; each token's rows land in its own slice of dst, so the result is the serial gather's.
func qwen4GatherRows(dst []float32, ids []int, start, M int, p *qwen4Params, w *archparts.Qwen4PLEWeights, serial bool) error {
	E := p.pleEmbed
	if serial || len(w.DiskShards) == 0 || M < 2*qwen4GatherWorkers {
		for m := range M {
			if e := qwen4NgramRows(dst[m*E:(m+1)*E], ids, start+m, p, w, nil); e != nil {
				return e
			}
		}
		return nil
	}
	var next atomic.Int64
	errs := make([]error, qwen4GatherWorkers)
	var wg sync.WaitGroup
	for k := range qwen4GatherWorkers {
		wg.Go(func() {
			for m := int(next.Add(1) - 1); m < M; m = int(next.Add(1) - 1) {
				if e := qwen4NgramRows(dst[m*E:(m+1)*E], ids, start+m, p, w, nil); e != nil {
					errs[k] = e
					return
				}
			}
		})
	}
	wg.Wait()
	return errors.Join(errs...)
}

// qwen4Prefetch starts, on the range r, the read-ahead of every mapped n-gram row the prompt rows from startPos will gather (each row's
// token id is its last float, as qwen4Inputs reads it), and returns the function that stops it and waits for it to end: the caller
// calls it before the prefill returns, while the table is still mapped. It does nothing on a model or range without a mapped table.
func (r *cudaResident) qwen4Prefetch(rows [][]float32, startPos int) (stop func()) {
	q := r.q4
	nop := func() {}
	if q == nil || q.ngram.serial || len(rows) == 0 || startPos > len(q.ids) {
		return nop
	}
	var tables []*archparts.Qwen4PLEWeights
	for l := range r.layers {
		if ql := r.layers[l].q4; ql != nil && ql.ple != nil && len(ql.ple.w.DiskShards) > 0 {
			tables = append(tables, ql.ple.w)
		}
	}
	if len(tables) == 0 {
		return nop
	}
	spans := make([][][]byte, len(tables))
	for i, w := range tables {
		if spans[i] = qwen4ShardBytes(w); spans[i] == nil {
			return nop
		}
	}
	// ids holds the tokens from base: the history the first rows' n-grams reach back into, then the prompt's.
	base := max(0, startPos-(q.p.ngram-1))
	ids := make([]int, 0, startPos-base+len(rows))
	ids = append(ids, q.ids[base:startPos]...)
	for _, e := range rows {
		ids = append(ids, int(e[len(e)-1]))
	}
	q.ngram.gathered.Store(int64(startPos))
	var halt atomic.Bool
	done := make(chan struct{})
	go func() {
		defer close(done)
		pg := os.Getpagesize()
		var buf [64]int64
		for m := range rows {
			pos := startPos + m
			for !halt.Load() && pos >= int(q.ngram.gathered.Load())+qwen4PrefetchAhead {
				time.Sleep(time.Millisecond)
			}
			if halt.Load() {
				return
			}
			for i, w := range tables {
				rs, err := qwen4NgramRowIDs(buf[:0], ids, pos-base, q.p, w)
				if err != nil {
					return
				}
				for _, row := range rs {
					qwen4WillNeed(spans[i], w, row, pg)
				}
			}
		}
	}()
	return func() {
		halt.Store(true)
		<-done
	}
}

// qwen4ShardBytes is each of w's shards' mapped bytes, or nil when a shard is not a 16-bit tensor viewed in place (Uint16s).
func qwen4ShardBytes(w *archparts.Qwen4PLEWeights) [][]byte {
	if len(w.DiskShards) == 0 {
		return nil
	}
	out := make([][]byte, len(w.DiskShards))
	for i := range w.DiskShards {
		u, err := w.DiskShards[i].Tensor.Uint16s()
		if err != nil || len(u) == 0 {
			return nil
		}
		out[i] = unsafe.Slice((*byte)(unsafe.Pointer(&u[0])), 2*len(u))
	}
	return out
}

// qwen4WillNeed asks the kernel to read in the pages of row of w's table (MADV_WILLNEED over the row's pages): a hint, so a row it
// cannot place or advise is left to the gather's fault.
func qwen4WillNeed(spans [][]byte, w *archparts.Qwen4PLEWeights, row int64, pg int) {
	for i := range w.DiskShards {
		sh := &w.DiskShards[i]
		if row < sh.RowStart || row >= sh.RowStart+sh.Rows {
			continue
		}
		raw := spans[i]
		rowBytes := 2 * w.HeadDim
		off := int(row-sh.RowStart) * rowBytes
		lo := off - int((uintptr(unsafe.Pointer(&raw[0]))+uintptr(off))%uintptr(pg))
		if lo < 0 || off+rowBytes > len(raw) {
			return
		}
		_ = mmap.Advise(raw[lo:off+rowBytes], true)
		return
	}
}
