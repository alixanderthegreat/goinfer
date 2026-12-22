//go:build cuda

package cuda

import (
	"context"
	"errors"
	"fmt"
	"math"
	"sync"

	"github.com/townsendmerino/goinfer/decoder"
)

// A split's prefill, pipelined. Each range owns its device and its own executor, so while range i runs the prompt's chunk k, range
// i-1 can already run chunk k+1: the devices work at once instead of in turn, and a long prompt takes about one range's time
// rather than every range's added up.
//
// It runs only where the chunking cannot show. Every range must take the exact kernels on every pass (a recurrent model always
// does, choosePassKernels), whose rows do not depend on where their pass starts (TestB35SplitPrefill), and every range must pass
// the same width, so a chunk is one pass in each. A range capturing rows for a drafter (an MTP head's taps) records each chunk's,
// and its capture holds the prompt's rows in order when the prefill returns, as prefillChunkedRows joins its passes'. The chunks are
// cut at pipelineChunk, finer than the pass width for a short prompt so that the ranges overlap on it too, with the tail cut
// prefillChunkedRows makes (pipelineBounds).

// pipelineWidth is the pass width a pipelined prefill chunks the prompt at, or 0 when the split does not pipeline: a range on the
// fast kernels, or ranges of different widths.
func (s *splitResident) pipelineWidth() int {
	if s.pipelineOff || len(s.parts) < 2 {
		return 0
	}
	w := 0
	for i, p := range s.parts {
		if !p.recurrent() {
			return 0
		}
		pw := p.prefillPassRows()
		if i > 0 && pw != w {
			return 0
		}
		w = pw
	}
	return w
}

// pipelinePassRows is about what a chunk's pass costs a range on top of its rows, in rows: launches, syncs, the hand-off and the
// attention's fixed share. On a 27B split over two devices a warm turn's 128 rows took 643 ms as one pass, 507 ms in chunks of 64,
// 450 ms in chunks of 32 and 468 ms in chunks of 16, about (chunks + 1) * (5 + rows a chunk) row-times.
const pipelinePassRows = 5

// qwen4PipelinePassRows is pipelinePassRows for a range of Qwen4-MoE layers: each layer's pass streams every routed expert's weights
// once and syncs the host for the expert grouping, whatever its rows, so a pass costs about a hundred rows' worth more than its rows
// on the released shapes (docs/code-notes/cuda.md, "Qwen4-MoE split prefill").
const qwen4PipelinePassRows = 128

// pipelinePassCost is the per-pass cost pipelineChunk weighs for this split: qwen4PipelinePassRows when a range holds Qwen4-MoE
// layers (and passRowsDense is off), else pipelinePassRows.
func (s *splitResident) pipelinePassCost() int {
	for _, p := range s.parts {
		if p.q4 != nil && !s.passRowsDense {
			return qwen4PipelinePassRows
		}
	}
	return pipelinePassRows
}

// pipelineChunk is the chunk a pipelined prefill of n rows through np ranges cuts at, at most the pass width w, for a pass that costs
// a rows on top of its own (pipelinePassCost). Through np ranges k chunks of c rows take about (k + np - 1) passes of a + c row-times:
// the ranges fill and drain once, and a short prompt in one pass leaves every range but one idle. That is least at
// c = sqrt(a * n / (np - 1)), taken on a 16-row grid (attnFusedMinRows), or the 64-row one a pass start keeps (prefillAlignRows) once
// it is that wide. A row's result does not depend on where its pass starts on the exact kernels, so on them the chunking does not show.
func pipelineChunk(n, w, np, a int) int {
	if np < 2 {
		return w
	}
	c := int(math.Sqrt(float64(a*n) / float64(np-1)))
	grid := attnFusedMinRows
	if c >= prefillAlignRows {
		grid = prefillAlignRows
	}
	c = (c + grid/2) / grid * grid
	return min(max(c, attnFusedMinRows), w)
}

// pipelineBounds is prefillChunkedRows' pass plan for m rows at width w: passes of w, except that a prompt never ends in a pass under
// attnFusedMinRows rows, which takes its rows from the pass before (prefillTailCut). The chunk k is rows [b[k], b[k+1]).
func pipelineBounds(m, w int) []int {
	b := []int{0}
	for i := 0; i < m; {
		n := min(w, m-i)
		if rem := m - (i + n); rem > 0 && rem < attnFusedMinRows {
			n -= prefillTailCut(n, rem)
		}
		i += n
		b = append(b, i)
	}
	return b
}

// prefillPipelined is PrefillLast through the ranges at once, the prompt cut at pipelineBounds. Range 0 takes the chunks in order and
// hands each chunk's residual rows to range 1 as it finishes, and so on; the last range writes each chunk's K/V and state and returns
// the final chunk's last-row logits. ok is false when range 0 failed on the first chunk, before any range wrote a row: err is then
// that range's, and the caller treats it as a sequential prefill's range 0 failure. yield, when set, is asked before every chunk but the
// first: when it reports true range 0 takes no more, the ranges finish the chunks they hold, and err is a decoder.PrefillPartial wrapping
// decoder.ErrPrefillYielded at the first chunk not taken.
func (s *splitResident) prefillPipelined(ctx context.Context, embeddings [][]float32, startPos, w int, yield func() bool) (logits []float32, ok bool, err error) {
	b := pipelineBounds(len(embeddings), w)
	nc, np := len(b)-1, len(s.parts)
	type chunk struct {
		k    int
		rows [][]float32
	}
	// Every channel holds every chunk, so a stage that stops early never blocks the one before it.
	in := make(chan chunk, nc)
	for k := range nc {
		in <- chunk{k, embeddings[b[k]:b[k+1]]}
	}
	close(in)
	errs := make([]error, np)
	failedAt := make([]int, np)
	stopAt := 0 // the first chunk range 0 did not take after a yield; 0 for none (range 0's to write, read after wg.Wait)
	var wg sync.WaitGroup
	for i, p := range s.parts {
		var out chan chunk
		if i < np-1 {
			out = make(chan chunk, nc)
		}
		wg.Add(1)
		go func(i int, p *cudaResident, in <-chan chunk, out chan<- chunk) {
			defer wg.Done()
			if out != nil {
				defer close(out)
			}
			// capt joins this range's captured rows chunk by chunk; the range's capture holds them once every chunk ran.
			var capt [][]float32
			if len(p.capBTaps) > 0 {
				capt = make([][]float32, len(p.capBTaps))
				defer func() {
					if errs[i] == nil {
						p.capBOut = capt
					}
				}()
			}
			keep := func() {
				for slot := range capt {
					capt[slot] = append(capt[slot], p.capBOut[slot]...)
				}
			}
			for c := range in {
				if errs[i] != nil {
					continue // drain: the chunks after a failure are not run
				}
				if i == 0 && c.k > 0 && yield != nil && yield() {
					stopAt = c.k
					break // the ranges after this one end with the chunks they were handed
				}
				pos := startPos + b[c.k]
				if out != nil {
					rows, e := p.ResidualAll(ctx, c.rows, pos)
					if e != nil {
						errs[i], failedAt[i] = e, c.k
						continue
					}
					keep()
					out <- chunk{c.k, rows}
					continue
				}
				// The last range: each chunk but the final one only writes its K/V and state, as PrefillLast's non-final passes do.
				tail := tailKVOnly
				if c.k == nc-1 {
					tail = tailLastLogits
				}
				outs, _, e := p.prefillCore(ctx, c.rows, pos, tail, nil, nil, nil)
				if e != nil {
					errs[i], failedAt[i] = e, c.k
					continue
				}
				keep()
				if c.k == nc-1 {
					logits = outs[len(outs)-1]
				}
			}
		}(i, p, in, out)
		in = out
	}
	wg.Wait()
	for i, e := range errs {
		if e == nil {
			continue
		}
		if i == 0 && failedAt[0] == 0 {
			return nil, false, e // nothing committed in any range
		}
		p := s.parts[i]
		return nil, true, fmt.Errorf("layer split: range %d (layers %d-%d) prefill at rows %d-%d: %v", i, p.part.lo, p.part.hi-1,
			startPos+b[failedAt[i]], startPos+b[failedAt[i]+1], e)
	}
	if stopAt > 0 {
		return nil, true, &decoder.PrefillPartial{Next: startPos + b[stopAt], Err: decoder.ErrPrefillYielded}
	}
	if logits == nil {
		return nil, true, errors.New("layer split: the pipelined prefill's last range returned no logits")
	}
	return logits, true, nil
}
