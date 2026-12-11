//go:build cuda

package cuda

import (
	"fmt"

	gpu "github.com/townsendmerino/goinfer/backend/cuda/internal/gpudev"
	"github.com/townsendmerino/goinfer/internal/runtime/logs"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
)

// The speculative verify on a Gated-DeltaNet resident (decoder.ResidentRuntimeSubsystem). A verify pass runs the DeltaNet layers
// through the conv and scan twins that never store (delta_conv_rows_spec, delta_rule_rows_128_spec, delta_rule_rows_spec), and
// writes each row's recurrence inputs into dnSpecArena instead of the pass's scratch. FoldVerified marks the rows the loop
// commits; the next verify's twins fold them into the live window and state before scanning their own rows, and FlushFold folds
// them through prefill's own kernels when something other than a verify comes next. Either way the committed state is the bits a
// prefill of those rows would leave, and no copy of the state is ever made.

// dnSpecArena holds, per DeltaNet layer, a verify's rows in two banks: the conv input, the conv output, the normed q and k and the
// gates, at most rows of each, in one device allocation (Buffer.At slices it). A verify writes one bank while the twins fold the
// previous verify's committed rows from the other. bank is the bank the last verify wrote; avail is how many of its rows
// FoldVerified may still mark; pend is how many it marked, waiting to fold.
type dnSpecArena struct {
	buf   Buffer
	bytes int64
	rows  int
	slots [2]map[int]dnPrefillBufs // bank → layer index → that layer's slices (mix, conv, qn, kn, headP)
	core  Buffer                   // FlushFold's recurrence output, [rows × valueDim]: read by nothing
	// ple holds, on a Qwen4-MoE load, each n-gram block's normed rows per bank (layer index → [rows × streams·H]): what the block's conv
	// ring takes for a kept row (qwen4FoldRing). pos is the first position of the verify that wrote each bank.
	ple [2]map[int]Buffer
	// tail holds, on a Qwen4-MoE load, each QSA layer's indexer raw keys per bank (layer index → [rows × idxHD]): what the layer's tail
	// takes for a kept row (qwen4FoldTail).
	tail [2]map[int]Buffer
	// pos is where each bank's verify started: the position of its row 0, which a Qwen4-MoE fold writes from.
	pos   [2]int
	bank  int
	avail int
	pend  int
}

const (
	dnSpecPlantFoldSkipsConv     = iota + 1 // the fold replays the scan but leaves the conv window where it was
	dnSpecPlantVerifyWritesState            // the verify commits every row, and the fold does nothing
	dnSpecPlantVerifyWritesRing             // a Qwen4-MoE verify writes every row into the n-gram conv ring, as prefill does
	dnSpecPlantVerifyWritesTail             // a Qwen4-MoE verify writes the indexer tail as prefill does
)

// recurrentSpecFloats is the f32 count one bank keeps per row and DeltaNet layer: conv input and output (convDim each), normed q
// and k (keyDim each) and (beta, gt) per value head. decoder.RecurrentSpecArenaBytes prices the same formula, for both banks.
func recurrentSpecFloats(dp *dnetParams) int { return 2*dp.convDim + 2*dp.keyDim + 2*dp.nv }

// PrepareRecurrentSpec (decoder.ResidentRuntimeSubsystem) allocates the arena for verify passes of up to rows rows, once, before a
// block drafter attaches. It keeps none, and says why, for a model whose recurrent layers are not all Gated DeltaNet, whose heads are
// wider than the scan twins hold, or whose card has no room for it. An arena already holding rows rows is kept; a narrower one is
// released and replaced. Called on the caller's goroutine.
func (r *cudaResident) PrepareRecurrentSpec(rows int) error {
	if a := r.dnSpec; a != nil {
		if a.rows >= rows {
			return nil
		}
		r.dnSpec = nil
		if err := r.do(func() error { r.dev.ReleaseBuf(a.buf); return nil }); err != nil {
			return err
		}
	}
	if err := r.allocRecurrentSpec(rows); err != nil {
		return err
	}
	return nil
}

// allocRecurrentSpec is PrepareRecurrentSpec's allocation.
func (r *cudaResident) allocRecurrentSpec(rows int) error {
	defer r.onLine(mem.LineState)()
	dp := r.dnet
	switch {
	case dp == nil:
		return fmt.Errorf("no Gated-DeltaNet layer")
	case rows < 1:
		return fmt.Errorf("%d rows", rows)
	case r.mamba != nil:
		return fmt.Errorf("a Mamba-2 layer: the fold path covers Gated DeltaNet only")
	case r.ink != nil:
		return fmt.Errorf("an Inkling 2 layer: the fold path covers Gated DeltaNet only")
	case dp.hk > 128 || dp.hv > 128:
		return fmt.Errorf("head dims %d/%d past the scan twins' 128", dp.hk, dp.hv)
	case r.dnConvRowsSpec == (Pipeline{}) || r.dnRuleRowsSpec == (Pipeline{}) || r.dnRuleRows128Spec == (Pipeline{}):
		return fmt.Errorf("the verify kernels did not load")
	case r.q4 != nil && (r.q4.rows == nil || r.q4.rows.pleConvSpec == (Pipeline{})):
		return fmt.Errorf("the Qwen4-MoE n-gram conv's verify kernel did not load")
	}
	var pleLayers, qsaLayers []int
	pleFloats, tailFloats := 0, 0
	if r.q4 != nil {
		pleFloats, tailFloats = rows*r.q4.p.hc*r.hidden, rows*r.q4.p.idxHD
		for l := range r.layers {
			q := r.layers[l].q4
			if q != nil && q.ple != nil {
				pleLayers = append(pleLayers, l)
			}
			if q != nil && !q.linear {
				qsaLayers = append(qsaLayers, l)
			}
		}
	}
	var dnLayers []int
	for l := range r.layers {
		if r.layers[l].isDeltaNet() {
			dnLayers = append(dnLayers, l)
		}
	}
	per := rows * recurrentSpecFloats(dp)
	total := 2*len(dnLayers)*per + rows*dp.valueDim + 2*len(pleLayers)*pleFloats + 2*len(qsaLayers)*tailFloats
	a := &dnSpecArena{rows: rows}
	err := r.do(func() (err error) {
		defer func() {
			if v := recover(); v != nil {
				if !mem.DeviceAllocFailed(v) {
					panic(v)
				}
				err = fmt.Errorf("cuda: speculative recurrent rows (%d rows x %d DeltaNet layers, %.1f MiB): %v", rows, len(dnLayers),
					mib(int64(total)*4), v)
			}
		}()
		a.buf = r.af(total)
		return nil
	})
	if err != nil {
		return err
	}
	a.bytes = int64(total) * 4
	off := 0
	take := func(n int) Buffer {
		b := a.buf.At(off * 4)
		off += n
		return b
	}
	for bank := range a.slots {
		a.slots[bank] = make(map[int]dnPrefillBufs, len(dnLayers))
		for _, l := range dnLayers {
			a.slots[bank][l] = dnPrefillBufs{
				mix: take(rows * dp.convDim), conv: take(rows * dp.convDim),
				qn: take(rows * dp.keyDim), kn: take(rows * dp.keyDim), headP: take(rows * dp.nv * 2),
			}
		}
	}
	a.core = take(rows * dp.valueDim)
	for bank := range a.ple {
		a.ple[bank] = make(map[int]Buffer, len(pleLayers))
		for _, l := range pleLayers {
			// A Sub, not take's At: qwen4FoldRing addresses rows within the slot (At on an At-slice is from the allocation's base).
			a.ple[bank][l] = a.buf.Sub(off*4, pleFloats*4, pleFloats)
			off += pleFloats
		}
		a.tail[bank] = make(map[int]Buffer, len(qsaLayers))
		for _, l := range qsaLayers {
			a.tail[bank][l] = a.buf.Sub(off*4, tailFloats*4, tailFloats)
			off += tailFloats
		}
	}
	r.dnSpec = a
	logs.Infof("cuda: speculative recurrent rows: %.1f MiB on the device (%d rows x %d DeltaNet layers)",
		mib(a.bytes), rows, len(dnLayers))
	return nil
}

// specBufs is the DeltaNet buffers layer l's mixer uses in this pass: b itself, or in a verify pass b with the row inputs pointed
// at the bank this verify writes, so its committed rows can fold later.
func (r *cudaResident) specBufs(l int, b dnPrefillBufs) dnPrefillBufs {
	if !r.dnSpecOn {
		return b
	}
	s := r.dnSpec.slots[r.dnSpec.bank^1][l]
	b.mix, b.conv, b.qn, b.kn, b.headP = s.mix, s.conv, s.qn, s.kn, s.headP
	return b
}

// specPending is what layer l's twins fold before a verify's own rows: the previous verify's bank and the rows marked in it. pM
// is 0 outside a verify pass and when nothing is marked.
func (r *cudaResident) specPending(l int) (p dnPrefillBufs, pM int) {
	if !r.dnSpecOn {
		return dnPrefillBufs{}, 0
	}
	a := r.dnSpec
	return a.slots[a.bank][l], a.pend
}

// RecurrentSpecRows (decoder.ResidentRuntimeSubsystem) is the widest verify the arena holds, 0 when this load kept none.
func (r *cudaResident) RecurrentSpecRows() int {
	if r.dnSpec == nil {
		return 0
	}
	return r.dnSpec.rows
}

// RecurrentSpecBytes is the arena's device bytes, 0 when this load kept none.
func (r *cudaResident) RecurrentSpecBytes() int64 {
	if r.dnSpec == nil {
		return 0
	}
	return r.dnSpec.bytes
}

// VerifyLastNArgmax (decoder.ResidentRuntimeSubsystem) is PrefillLastNArgmax's pass with every DeltaNet layer's twins: the rows the
// last verify marked fold into the window and state first, then this pass's rows scan without writing them. Its rows wait in the
// other bank for FoldVerified. On an error the committed state is unknown, and the caller treats the sequence as lost.
func (r *cudaResident) VerifyLastNArgmax(embeddings [][]float32, startPos int) ([]int, error) {
	var ids []int
	err := r.verifyKept(embeddings, startPos, func() (e error) {
		ids, e = r.PrefillLastNArgmax(embeddings, startPos)
		return e
	})
	return ids, err
}

// VerifyLastNLogits is VerifyLastNArgmax returning every row's logits rather than its argmax: what a sampled verify reads
// (specdecode.LogitsVerifier).
func (r *cudaResident) VerifyLastNLogits(embeddings [][]float32, startPos int) ([][]float32, error) {
	var rows [][]float32
	err := r.verifyKept(embeddings, startPos, func() (e error) {
		rows, e = r.PrefillLastN(embeddings, startPos)
		return e
	})
	return rows, err
}

// verifyKept runs pass, a batched forward over embeddings, with this load's DeltaNet layers scanning the rows without writing their
// state: the rows wait in the arena for FoldVerified.
func (r *cudaResident) verifyKept(embeddings [][]float32, startPos int, pass func() error) error {
	a := r.dnSpec
	switch {
	case a == nil:
		return fmt.Errorf("cuda: no speculative recurrent rows kept on this load")
	case len(embeddings) < 1 || len(embeddings) > a.rows:
		return fmt.Errorf("cuda: a verify of %d rows; the arena holds 1 to %d", len(embeddings), a.rows)
	case startPos < 1:
		// A pass from position 0 restarts the recurrence (prefillCore's resetState): there is no committed state to keep.
		return fmt.Errorf("cuda: a speculative verify at position 0")
	}
	r.dnSpecOn = r.dnSpecPlantForTest != dnSpecPlantVerifyWritesState
	defer func() { r.dnSpecOn = false }()
	a.pos[a.bank^1] = startPos // where this verify's rows sit, for their fold (a Qwen4-MoE ring and indexer tail)
	err := pass()
	a.bank, a.avail, a.pend = a.bank^1, 0, 0
	if err == nil {
		a.avail = len(embeddings)
	}
	return err
}

// FoldVerified (decoder.ResidentRuntimeSubsystem) marks the last verify's first n rows committed. They fold at the next verify, or at
// FlushFold.
func (r *cudaResident) FoldVerified(n int) error {
	a := r.dnSpec
	if a == nil {
		return fmt.Errorf("cuda: no speculative recurrent rows kept on this load")
	}
	if n < 1 || n > a.avail {
		return fmt.Errorf("cuda: fold of %d rows; the last verify left %d", n, a.avail)
	}
	a.avail = 0
	if r.dnSpecPlantForTest != dnSpecPlantVerifyWritesState {
		a.pend = n
	}
	return nil
}

// DropFold (decoder.ResidentRuntimeSubsystem) forgets the marked rows and the last verify's rows without folding them.
func (r *cudaResident) DropFold() {
	if a := r.dnSpec; a != nil {
		a.avail, a.pend = 0, 0
	}
}

// FlushFold (decoder.ResidentRuntimeSubsystem) folds the marked rows now, through delta_conv_rows and the scan prefill runs: n rank-1
// updates per value head per layer, in place. Nothing marked is a no-op.
func (r *cudaResident) FlushFold() error {
	a := r.dnSpec
	if a == nil || a.pend == 0 {
		return nil
	}
	n := a.pend
	a.pend = 0
	dp := r.dnet
	return r.do(func() error {
		r.launchErr = nil
		for l := range r.layers {
			Ly := &r.layers[l]
			if q := Ly.q4; q != nil && q.ple != nil {
				if e := r.qwen4FoldRing(l, q.ple, a.bank, n); e != nil {
					return e
				}
			}
			if q := Ly.q4; q != nil && !q.linear {
				if e := r.qwen4FoldTail(l, q, a.bank, n); e != nil {
					return e
				}
			}
			if !Ly.isDeltaNet() {
				continue
			}
			s := a.slots[a.bank][l]
			// The conv output is written back over the row's own, with the same bits: the fold's window starts where the
			// verify's reads did.
			if r.dnSpecPlantForTest != dnSpecPlantFoldSkipsConv {
				if e := r.launch(r.dnConvRows, g1cfg(dp.convDim, 256),
					Arg(s.mix), Arg(Ly.dnConvW), Arg(Ly.dnWin), Arg(s.conv),
					gpu.ArgValue(int32(dp.convDim)), gpu.ArgValue(int32(dp.convK)), gpu.ArgValue(int32(n))); e != nil {
					return e
				}
			}
			if e := r.launchRuleRows(false, s.qn, s.kn, s.conv, s.headP, Ly.dnState, a.core, n, dnPrefillBufs{}, 0); e != nil {
				return e
			}
		}
		return r.launchErr
	})
}

// launchRuleRows launches the row scan for the model's geometry, the state-row-in-registers kernel for hk == hv == 128 and the
// generic one otherwise; spec takes their twins, which fold pM rows of p into the state first and never store their own.
func (r *cudaResident) launchRuleRows(spec bool, qn, kn, conv, headP, state, core Buffer, M int, p dnPrefillBufs, pM int) error {
	dp := r.dnet
	if dp.hk == 128 && dp.hv == 128 {
		cfg := LaunchConfig{GridX: uint32(dp.nv), GridY: 1, GridZ: 1, BlockX: 128, BlockY: 1, BlockZ: 1}
		args := []KernelArg{Arg(qn), Arg(kn), Arg(conv), Arg(headP), Arg(state), Arg(core),
			gpu.ArgValue(int32(dp.nv)), gpu.ArgValue(int32(dp.rep)), gpu.ArgValue(int32(2 * dp.keyDim)),
			gpu.ArgValue(int32(dp.keyDim)), gpu.ArgValue(int32(dp.convDim)), gpu.ArgValue(int32(M))}
		if spec {
			return r.launch(r.dnRuleRows128Spec, cfg, append(args, specPendArgs(p, kn, conv, headP, pM)...)...)
		}
		return r.launch(r.dnRuleRows128, cfg, args...)
	}
	cfg := g1cfg(dp.valueDim, 128)
	args := []KernelArg{Arg(qn), Arg(kn), Arg(conv), Arg(headP), Arg(state), Arg(core),
		gpu.ArgValue(int32(dp.nv)), gpu.ArgValue(int32(dp.hk)), gpu.ArgValue(int32(dp.hv)),
		gpu.ArgValue(int32(dp.rep)), gpu.ArgValue(int32(2 * dp.keyDim)), gpu.ArgValue(int32(dp.keyDim)),
		gpu.ArgValue(int32(dp.convDim)), gpu.ArgValue(int32(M))}
	if spec {
		return r.launch(r.dnRuleRowsSpec, cfg, append(args, specPendArgs(p, kn, conv, headP, pM)...)...)
	}
	return r.launch(r.dnRuleRows, cfg, args...)
}

// specPendArgs is the scan twins' trailing arguments: the pending rows' k, conv output (for v) and gates, and their count. With
// none pending the pass's own buffers stand in, unread.
func specPendArgs(p dnPrefillBufs, kn, conv, headP Buffer, pM int) []KernelArg {
	if pM == 0 {
		p.kn, p.conv, p.headP = kn, conv, headP
	}
	return []KernelArg{Arg(p.kn), Arg(p.conv), Arg(p.headP), gpu.ArgValue(int32(pM))}
}
