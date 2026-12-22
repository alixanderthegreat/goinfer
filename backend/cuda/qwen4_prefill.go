//go:build cuda

package cuda

import (
	"fmt"
	"slices"
	"time"

	gpu "github.com/townsendmerino/goinfer/backend/cuda/internal/gpudev"
	"github.com/townsendmerino/goinfer/backend/cuda/internal/launchgeom"
	"github.com/townsendmerino/goinfer/decoder/resident"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
	"github.com/townsendmerino/goinfer/internal/runtime/moecache"
)

// The Qwen4-MoE batched prefill (pstepQwen4) runs qwen4Visit over a pass's M rows: each row's four hyper-connection streams are a row
// of qwen4PassBufs.hyper, the mixers, norms and injects run on qwen4_rows.cu's twins of qwen4.cu, the projections on the batched
// GEMVs (bGemvB), the DeltaNet on prefillDeltaNetRows' recurrence, the routed experts on the expert-major grouped kernels
// (moe_rows.cu) folded in rank order (moe_fold.cu), and the n-gram rows are gathered on the host for the whole pass.
//
// QSA's indexer runs over the pass's rows (qsa.cu's kernels take M rows), and its attention takes one of two classes:
//   - exact (forceExactKernels, below the fast-prefill floor, or no tensor-core instance): attn_qsa_rows over one-row tiles, each run
//     of rows launched at the key splits decode takes at their positions, so every row's context is decode's, bit for bit;
//   - fast: the union at QSAMMATileRows rows a tile and attn_qsa_rows_mma, held to the exact class by tolerance.
// The exact class with the exact GEMVs reproduces the sequential prefill bit for bit (TestQwen4Prefill_matchesSequential).

// qwen4RowKernels is the batched prefill's pipelines: qwen4_rows.cu's, and qsa.cu's prefill-only ones (zero when they did not load,
// when qsa_idx_scores and the exact attention serve).
type qwen4RowKernels struct {
	pre, groupNorm, mix, gnormSig, pleGate, pleConv, gemm, sgemm, sgemmWide, gather, route, fold Pipeline
	scoresWide, attnMMA                                                                          Pipeline
	// pleConvSpec is q4_ple_conv_rows' verify twin (zero when it did not load, which keeps the verify arena off this load).
	pleConvSpec Pipeline
	// grouped32 and grouped64 are gemm_w4a8_tc80's grouped tiles, every routed expert's rows in one launch (sm_80 and newer; zero
	// elsewhere, where the routed experts keep the exact grouped kernels).
	grouped32, grouped64 Pipeline
}

// loadQwen4RowKernels compiles qwen4_rows.ptx and binds qsa.cu's prefill kernels from qmod, or returns nil when a required kernel
// did not load, which declines the batched prefill (qwen4StaticDecline).
func (r *cudaResident) loadQwen4RowKernels(qmod Library) *qwen4RowKernels {
	mod, err := r.dev.CompileLibrary(qwen4RowsPTX)
	if err != nil {
		return nil
	}
	k := &qwen4RowKernels{}
	for _, f := range []struct {
		dst  *Pipeline
		name string
	}{
		{&k.pre, "q4_hc_pre_rows"}, {&k.groupNorm, "q4_group_norm_rows"}, {&k.mix, "q4_hc_mix_rows"},
		{&k.gnormSig, "q4_gnorm_sig_rows"}, {&k.pleGate, "q4_ple_gate_rows"}, {&k.pleConv, "q4_ple_conv_rows"},
		{&k.gemm, "q4_gemm_f32_rows"}, {&k.sgemm, "q4_sgemm_f32"}, {&k.sgemmWide, "q4_sgemm_f32_wide"}, {&k.gather, "q4_gather_rows"}, {&k.route, "q4_route_rows"}, {&k.fold, "q4_moe_fold_rows"},
	} {
		if *f.dst, err = r.dev.NewComputePipeline(mod, f.name); err != nil {
			return nil
		}
	}
	if p, e := r.dev.NewComputePipeline(mod, "q4_ple_conv_rows_spec"); e == nil {
		k.pleConvSpec = p
	}
	if p, e := r.dev.NewComputePipeline(qmod, "qsa_idx_scores_wide"); e == nil {
		k.scoresWide = p
	}
	if p, e := r.dev.NewComputePipeline(qmod, "attn_qsa_rows_mma"); e == nil {
		k.attnMMA = p
	}
	if tmod, ok := r.tc80Module(); ok {
		g32, e32 := r.dev.NewComputePipeline(tmod, "gemm_w4a8_tc80_grouped_bm32")
		g64, e64 := r.dev.NewComputePipeline(tmod, "gemm_w4a8_tc80_grouped_bm64")
		if e32 == nil && e64 == nil {
			k.grouped32, k.grouped64 = g32, g64
		}
	}
	return k
}

// qwen4StaticDecline is prefillFlagsDecline's Qwen4-MoE guard: what the batched pass does not run for this model.
func (r *cudaResident) qwen4StaticDecline() error {
	q := r.q4
	if q == nil {
		return nil
	}
	why := ""
	switch {
	case q.rows == nil:
		why = "the batched Qwen4-MoE kernels did not load"
	case r.bMoeRows == (Pipeline{}) || r.bGluRows == (Pipeline{}):
		why = "the grouped expert kernels did not load"
	case r.nGroup > 1:
		why = "group-limited routing has no row-batched router"
	case q.p.hc > launchgeom.Qwen4PreMaxStreams:
		why = fmt.Sprintf("%d hyper-connection streams exceed q4_hc_pre_rows' %d", q.p.hc, launchgeom.Qwen4PreMaxStreams)
	case r.nE > launchgeom.Qwen4RouteMaxExperts:
		why = fmt.Sprintf("%d experts exceed q4_route_rows' %d", r.nE, launchgeom.Qwen4RouteMaxExperts)
	case r.actG32 || r.w16:
		why = "per-32 and W16A32 Qwen4-MoE loads are not built"
	}
	for l := range r.layers {
		if Ly := &r.layers[l]; why == "" && Ly.q4 != nil && Ly.q4.linear && Ly.dnOut.tiledCols {
			why = fmt.Sprintf("layer %d's DeltaNet output projection is column-tiled", l)
		}
	}
	if why != "" {
		return fmt.Errorf("cuda prefill: %s: %w", why, errPrefillDeclined)
	}
	return nil
}

// qwen4PassDecline is prefillCore's Qwen4-MoE guard on the call: a step's rows, bidirectional image blocks or a rope shift, a pass
// with no m-RoPE table after an image turn's rows, a tail other than the last row's logits or none (or, on a split range before the
// last, every row's streams for the next range), and an armed capture decline. An image turn's m-RoPE table is taken: the rows
// rotate at their triples (rope_kv_mrope_batched, and the indexer's own).
func (r *cudaResident) qwen4PassDecline(startPos, tail int, blocks [][2]int, mropePos [][3]int, rows []stepRow) error {
	if r.q4 == nil {
		return nil
	}
	why := ""
	switch {
	case rows != nil:
		why = "a batched step"
	case len(blocks) > 0 || r.ropeShift != 0 || r.spanPass:
		why = "bidirectional image blocks or a rope shift"
	case mropePos == nil && startPos > 0 && r.q4.blkN > 0:
		why = "a pass with no m-RoPE table after an image turn's rows"
	case tail == tailResidualAll && (!r.part.split() || r.q4.final.norm != (Buffer{})):
		why = "every row's hidden state outside a split range's handoff"
	case tail != tailLastLogits && tail != tailKVOnly && tail != tailResidualAll && tail != tailAllLogits && tail != tailAllArgmax:
		why = "a tail other than the last row's logits or every row's"
	case len(r.hidCapTaps) > 0 || r.layerCap:
		why = "a per-layer hidden-state capture"
	case slices.ContainsFunc(r.capBTaps, func(t int) bool { return t != resident.TapInput && t != len(r.layers)-1 }):
		// A layer's last injection waits for the next layer's first launch, so only the input and the load's last layer, whose
		// streams are whole when the pass ends them, are taps (the MTP head reads the last).
		why = "a block-drafter tap inside the load's layers"
	}
	if why != "" {
		return fmt.Errorf("cuda prefill: Qwen4-MoE: %s runs sequentially: %w", why, errPrefillDeclined)
	}
	return nil
}

// qwen4NonBatchableKind is nonBatchableKind for a Qwen4-MoE layer: the projections its batched step binds (the DeltaNet's five or
// QSA's four, and the shared expert's two). The routed experts run on the grouped kernels, which take decode's int4 stacks.
func qwen4NonBatchableKind(Ly *cudaLayer, actG32, w16 bool) string {
	ws := []cudaWQ{Ly.q, Ly.k, Ly.v, Ly.o}
	if Ly.q4.linear {
		ws = []cudaWQ{Ly.dnQKV, Ly.dnB, Ly.dnA, Ly.dnZ, Ly.dnOut}
	}
	if Ly.hasShared {
		ws = append(ws, Ly.shGU, Ly.shDown)
	}
	for _, w := range ws {
		if w.kind == "" {
			return "absent/unquantized"
		}
		if !batchableKind(w.kind, actG32, w16) {
			return w.kind
		}
	}
	return ""
}

// qwen4PassBufs is a Qwen4-MoE pass's M-row scratch and host staging, allocated by allocQwen4 and released with the pass.
type qwen4PassBufs struct {
	hyper, norm, down, up, inj, mixed, sub Buffer // the streams [M][hc*H] and a mixer's operands, per row
	injPending                             bool   // sub holds a layer's MoE output, which the next layer's first mixer injects
	pleEmb, pleKey, pleVal, pleGated       Buffer // the n-gram block's rows; its query and conv norms reuse norm and up
	idxOut, qo, scores, sel                Buffer // the indexer's projection, queries, block scores and selection bitmaps
	ent, emask, ecount, part               Buffer // the attention's tile unions and split partials
	logits, rIdx, rWgt, moeOut             Buffer // the router's rows, each row's experts and weights, and the rank-major expert outputs
	pairRow, pairDst, expIDs               Buffer // the grouped expert launches' pair rows, output rows and expert ids
	tmpGU, tq, tsc, tscr                   Buffer // one expert's gate||up rows and their quantized activation
	shGU, shQ, shSc, shScr, shDown, shGl   Buffer // the shared expert's rows
	hcW                                    Buffer // the fast class: an int4 mix matrix widened for the f32 GEMMs (qwen4MatF32)

	attn     qwen4AttnMode // the QSA attention's kernel and tiling (qwen4AttnModeFor)
	sgemm    bool          // the wide f32 GEMMs take q4_sgemm_f32 (the fast class's GEMM lever, useGemmMMA's conditions)
	fastExp  bool          // the routed experts take the grouped tensor-core GEMMs on gathered rows (qwen4ExpertsTC)
	pairs    bool          // the routed experts take gemv_w4a8_moe_pairs, the routing left on the device (qwen4ExpertsPairs)
	gA, gS   Buffer        // fastExp: every routed pair's activation row and scale, in expert order
	pairOut  Buffer        // fastExp: every pair's gate||up row
	tiles    Buffer        // fastExp: the grouped GEMMs' tiles, (expert, first pair, pairs) each
	pq, psc  Buffer        // fastExp: every pair's quantized GLU output and scale
	pscr     Buffer
	partRows int // the rows one exact-class attention launch takes: part holds their splits
	pleHost  []float32
	hostIdx  []uint32
}

// qwen4AttnMode is a pass's QSA attention: exact (attn_qsa_rows over one-row tiles at decode's key splits), tiled (attn_qsa_rows
// over QSATileRows tiles in one launch) or mma (attn_qsa_rows_mma over QSAMMATileRows tiles).
type qwen4AttnMode int

const (
	qwen4AttnExact qwen4AttnMode = iota
	qwen4AttnTiled
	qwen4AttnMMA
)

// qwen4AttnModeFor is this pass's attention: exact in the exact class (forceExactKernels, below the fast-prefill floor, or the fused
// attention lever off); else tiled, f32, whose rows keep their block selections; or when attnMMA is set (SetQwen4AttnMMAForTest),
// mma where every QSA layer's head dim and query group has an instance (f16 operands: faster at long prompts, and a near-tied
// selection can flip).
func (r *cudaResident) qwen4AttnModeFor() qwen4AttnMode {
	if r.forceExactKernels || !r.fastAttn || !r.aboveFastPrefillFloor() {
		return qwen4AttnExact
	}
	if r.q4.rows.attnMMA == (Pipeline{}) || !r.q4.attnMMA {
		return qwen4AttnTiled
	}
	for l := range r.layers {
		Ly := &r.layers[l]
		if Ly.isDeltaNet() {
			continue
		}
		if _, ok := launchgeom.QSAMMATileRows(r.nH / Ly.nKV); !ok || !launchgeom.QSAMMAHeadDim(Ly.hd) {
			return qwen4AttnTiled
		}
	}
	return qwen4AttnMMA
}

// qwen4Tiles is the QSA attention's tiling for a pass of M rows from startPos on layer Ly: rows a tile, tiles, and union entries a tile.
func (r *cudaResident) qwen4Tiles(Ly *cudaLayer, startPos, M int, mode qwen4AttnMode) (R, tiles, entCap int) {
	p := r.q4Plan.p
	switch R = 1; mode {
	case qwen4AttnTiled:
		R = launchgeom.QSATileRows(r.nH / Ly.nKV)
	case qwen4AttnMMA:
		R, _ = launchgeom.QSAMMATileRows(r.nH / Ly.nKV)
	}
	tiles = (M + R - 1) / R
	return R, tiles, launchgeom.QSAEntCap(R, p.budget/p.cr, (startPos+M)/p.cr)
}

// qwen4AttnShape is qwen4Tiles and a tiled or mma launch's key splits: decode's choice for the tiles (QSASplits), capped so the
// partials of M rows stay within qwen4PartFloats.
func (r *cudaResident) qwen4AttnShape(Ly *cudaLayer, startPos, M int, mode qwen4AttnMode) (R, tiles, entCap, splits int) {
	p, q := r.q4Plan.p, r.q4
	R, tiles, entCap = r.qwen4Tiles(Ly, startPos, M, mode)
	splits = min(launchgeom.QSASplits(tiles, Ly.nKV, entCap*p.cr, q.sms), q.maxSplits)
	splits = max(1, min(splits, qwen4PartFloats/(M*r.nH*(Ly.hd+2))))
	return R, tiles, entCap, splits
}

// qwen4ExactSplits is the key splits decode's attention takes at pos (qwen4PlanAt).
func (r *cudaResident) qwen4ExactSplits(Ly *cudaLayer, pos int) int {
	p := r.q4.p
	entCap := launchgeom.QSAEntCap(1, p.budget/p.cr, (pos+1)/p.cr)
	return min(launchgeom.QSASplits(1, Ly.nKV, entCap*p.cr, r.q4.sms), r.q4.maxSplits)
}

// qwen4PartFloats bounds the exact class's partials: its launches take at most partRows rows.
const qwen4PartFloats = 16 << 20

// allocQwen4 allocates the pass's Qwen4-MoE scratch: the class's choices, then qwen4Scratch's buffers.
func (p *prefillPass) allocQwen4() {
	r, M, b := p.r, p.M, &p.q4
	b.attn = r.qwen4AttnModeFor()
	b.sgemm = !r.forceExactKernels && r.fastGemm && r.aboveFastPrefillFloor()
	// Under the expert cache only the grouped path runs: it takes one expert at a time, so each can be put in a slot first
	// (qwen4ExpertsRows); the tensor-core and pairs paths read every routed expert in one launch.
	b.fastExp = !r.cacheExperts && r.useGemmMMA("int4", r.hidden, M) && r.qwen4ExpertsTCShape() && r.q4.rows.grouped64 != (Pipeline{})
	b.pairs = !r.cacheExperts && !b.fastExp && r.qwen4PairsFor(M)
	splits := func(Ly *cudaLayer) int { _, _, _, ns := r.qwen4AttnShape(Ly, p.startPos, M, b.attn); return ns }
	for _, a := range r.qwen4Scratch(b, M, p.startPos, splits) {
		if a.ints {
			*a.dst = p.ai(a.n)
		} else {
			*a.dst = p.af(a.n)
		}
	}
	if b.pleEmb != (Buffer{}) {
		b.pleHost = make([]float32, M*r.q4.p.pleEmbed)
	}
	if !b.pairs {
		b.hostIdx = make([]uint32, M*r.topK)
	}
}

// qwen4PairsMaxRows is the most rows a pass runs its routed experts on gemv_w4a8_moe_pairs. Under it a pass is short, and the grouped
// path's fixed cost (a stream sync and the routing read back to the host at every layer, then three launches per distinct expert)
// outweighs loading an expert's weights once per pair rather than once per eight: 59 ms for 8 rows on Qwen4-35B-A3B's split,
// against a 10.5 ms decode step (goinfer #156). The pairs' values are the grouped path's, bit for bit.
const qwen4PairsMaxRows = 16

// qwen4PairsFor reports whether a pass of M rows runs its routed experts on gemv_w4a8_moe_pairs (qwen4ExpertsPairs).
func (r *cudaResident) qwen4PairsFor(M int) bool {
	return M <= qwen4PairsMaxRows && r.q4 != nil && r.q4.pPairs != (Pipeline{}) && r.moeInter%8 == 0 && r.hidden%8 == 0
}

// qwen4ExpertsTCShape reports whether the routed experts' widths suit the tensor-core GEMMs (whole groups of 32 in both K).
func (r *cudaResident) qwen4ExpertsTCShape() bool { return r.hidden%32 == 0 && r.moeInter%32 == 0 }

// qwen4Alloc is one scratch buffer of a Qwen4-MoE pass: n 4-byte elements, int32 or f32.
type qwen4Alloc struct {
	dst  *Buffer
	n    int
	ints bool
}

// qwen4ScratchPlan is what a Qwen4-MoE pass's scratch depends on beyond the planned layer geometry: the family's widths and whether
// this build's layers hold the n-gram block.
type qwen4ScratchPlan struct {
	p      *qwen4Params
	hasPLE bool
	hcInt4 bool // a mixer matrix is held as int4 (qwen4HCInt4), so a pass widens it into hcW
}

// qwen4ScratchPlan is this build's qwen4ScratchPlan, or nil on another model.
func (s *buildState) qwen4ScratchPlan() *qwen4ScratchPlan {
	if s.q4P == nil {
		return nil
	}
	pl := &qwen4ScratchPlan{p: s.q4P}
	hd := s.w.Arch.Qwen4Head
	int4 := func(g *archparts.Qwen4GatedResidualWeights) bool {
		return qwen4HCInt4(&g.InputMixDown) || qwen4HCInt4(&g.InputMixUp)
	}
	for l := range s.nLayers {
		ql := hd.Layers[s.ml(l)]
		pl.hasPLE = pl.hasPLE || ql.PLE != nil
		pl.hcInt4 = pl.hcInt4 || int4(&ql.AttnHC) || int4(&ql.MLPHC)
	}
	return pl
}

// qwen4Scratch is a Qwen4-MoE pass's buffers for M rows from startPos in b's class (b.attn, b.fastExp), in allocation order, from the
// planned geometry alone, so the build prices a pass before its kernels load (qwen4ScratchBytes). It sets b.partRows. The fast
// attention's partials are priced at their bound, qwen4PartFloats (qwen4AttnShape caps its key splits to it); splits, which
// need the device's SM count, are asked only when splits is non-nil, on the pass.
func (r *cudaResident) qwen4Scratch(b *qwen4PassBufs, M, startPos int, splits func(Ly *cudaLayer) int) []qwen4Alloc {
	pp, H := r.q4Plan.p, r.hidden
	hcH := pp.hc * H
	var out []qwen4Alloc
	f := func(dst *Buffer, n int) { out = append(out, qwen4Alloc{dst, n, false}) }
	i := func(dst *Buffer, n int) { out = append(out, qwen4Alloc{dst, n, true}) }
	f(&b.hyper, M*hcH)
	f(&b.norm, M*hcH)
	f(&b.up, M*hcH)
	f(&b.down, M*pp.lowrank)
	f(&b.inj, M*pp.hc)
	f(&b.mixed, M*H)
	f(&b.sub, M*H)
	if r.q4Plan.hcInt4 && b.attn != qwen4AttnExact {
		f(&b.hcW, pp.lowrank*hcH)
	}
	if r.q4Plan.hasPLE {
		f(&b.pleEmb, M*pp.pleEmbed)
		f(&b.pleKey, M*hcH)
		f(&b.pleVal, M*H)
		f(&b.pleGated, M*hcH)
	}
	maxHd, ents, tilesMax, part := 0, 0, 0, 0
	for l := range r.layers {
		Ly := &r.layers[l]
		if Ly.isDeltaNet() {
			continue
		}
		maxHd = max(maxHd, Ly.hd)
		_, tiles, entCap := r.qwen4Tiles(Ly, startPos, M, b.attn)
		ents, tilesMax = max(ents, tiles*entCap), max(tilesMax, tiles)
	}
	if maxHd > 0 {
		nBlk := (startPos + M) / pp.cr
		f(&b.idxOut, M*(pp.idxNH+1)*pp.idxHD)
		f(&b.qo, M*pp.idxNH*pp.idxHD)
		f(&b.scores, M*max(nBlk, 1))
		i(&b.sel, M*launchgeom.QSASelWords(nBlk))
		perRow := r.nH * (maxHd + 2)
		b.partRows = max(1, min(M, qwen4PartFloats/(perRow*launchgeom.QSAMaxSplits)))
		switch {
		case b.attn == qwen4AttnExact:
			part = b.partRows * launchgeom.QSAMaxSplits * perRow
		case splits == nil:
			part = qwen4PartFloats
		default:
			for l := range r.layers {
				if Ly := &r.layers[l]; !Ly.isDeltaNet() {
					if ns := splits(Ly); ns > 1 {
						part = max(part, M*ns*perRow)
					}
				}
			}
		}
		i(&b.ent, ents)
		i(&b.emask, ents)
		i(&b.ecount, tilesMax)
		f(&b.part, part)
	}
	gu, inter, P := 2*r.moeInter, r.moeInter, M*r.topK
	f(&b.logits, M*r.nE)
	i(&b.rIdx, P)
	f(&b.rWgt, P)
	f(&b.moeOut, P*H)
	i(&b.pairRow, P)
	i(&b.pairDst, P)
	i(&b.expIDs, r.nE)
	if b.fastExp {
		i(&b.gA, P*H/4)
		f(&b.gS, P)
		f(&b.pairOut, P*gu)
		i(&b.tiles, 3*launchgeom.Qwen4GroupedTilesMax(P, r.nE))
		i(&b.pq, P*inter/4)
		f(&b.psc, P)
		f(&b.pscr, P*inter)
	} else {
		n := M // the grouped path runs one expert's pairs at a time, at most M; the pairs path holds every pair
		if b.pairs {
			n = P
		}
		f(&b.tmpGU, n*gu)
		i(&b.tq, n*inter/4+1)
		f(&b.tsc, n)
		f(&b.tscr, n*inter)
	}
	if si := r.sharedInter; si > 0 {
		f(&b.shGU, M*2*si)
		i(&b.shQ, M*si/4+1)
		f(&b.shSc, M)
		f(&b.shScr, M*si)
		f(&b.shDown, M*H)
		f(&b.shGl, M)
	}
	return out
}

// qwen4ScratchBytes is a Qwen4-MoE pass's scratch for rows rows whose last row attends keys keys: qwen4Scratch's buffers in the wider
// of the classes. PrefillScratchBytes takes it at keys = rows; PrefillSpanScratchBytes adds what the indexer's per-block buffers
// grow by at the context.
func (r *cudaResident) qwen4ScratchBytes(rows, keys int) int64 {
	var most int64
	fastExp := r.fastGemm && r.qwen4ExpertsTCShape()
	for _, c := range []struct {
		attn           qwen4AttnMode
		fastExp, pairs bool
	}{{qwen4AttnExact, false, false}, {qwen4AttnExact, false, rows <= qwen4PairsMaxRows}, {qwen4AttnTiled, fastExp, false}, {qwen4AttnMMA, fastExp, false}} {
		b := qwen4PassBufs{attn: c.attn, fastExp: c.fastExp, pairs: c.pairs}
		var sum int64
		for _, a := range r.qwen4Scratch(&b, rows, max(keys-rows, 0), nil) {
			sum += scratchBufBytes(a.n)
		}
		most = max(most, sum)
	}
	return most
}

// qwen4Inputs takes the pass's token ids into the token history the n-gram hashes read. The model's first range reads them from
// its embedding rows (each carries its id after the hidden width); a later split range's rows are the streams the range before
// handed on (qwen4TailHandoff) with the id after them, which it uploads into the pass's streams.
func (p *prefillPass) qwen4Inputs() error {
	r, b := p.r, &p.q4
	q, H := r.q4, p.hidden
	if p.startPos > len(q.ids) {
		return fmt.Errorf("cuda qwen4: a pass at position %d after a history of %d tokens", p.startPos, len(q.ids))
	}
	w, what := H, "the hidden width"
	if r.qwen4StreamsIn() {
		w, what = q.p.hc*H, "the four streams"
	}
	var streams []float32
	if r.qwen4StreamsIn() {
		streams = make([]float32, 0, p.M*w)
	}
	if e := p.qwen4RopeBlocks(); e != nil {
		return e
	}
	q.ids = q.ids[:p.startPos]
	for m, e := range p.embeddings {
		if len(e) != w+1 {
			return fmt.Errorf("cuda qwen4: prompt row %d has %d floats, want %s (%d) and its token id", m, len(e), what, w)
		}
		q.ids = append(q.ids, int(e[w]))
		if streams != nil {
			streams = append(streams, e[:w]...)
		}
	}
	if streams == nil {
		return nil
	}
	return gpu.UploadPageableAsync(r.stream, b.hyper, streams)
}

// stepQwen4 is qwen4Visit over the pass's rows. The streams' update before each mixer runs in the mixer's q4_hc_pre_rows: the
// embedding rows on the model's first layer, the sublayer's output inject, and the MoE output's inject, which waits for the next
// layer's first mixer unless this is the range's last layer or the next one opens with the n-gram block.
func (p *prefillPass) stepQwen4(l int, Ly *cudaLayer, g *prefillLayerGeom) error {
	r, b, ql := p.r, &p.q4, Ly.q4
	// timed runs one part of the step under a profile category (profTic: a no-op unless a test profiles the prefill). The mixers, the
	// n-gram block and the injects count as glue, the DeltaNet and QSA as their projections (gemv), recurrence (rec) and indexer and
	// attention (attn), and the routed and shared experts as moe.
	timed := func(cat profCat, f func() error) error {
		t := r.profTic()
		e := f()
		r.profToc(cat, t)
		return e
	}
	pend := qwen4PendNone
	switch {
	case l == 0 && !r.qwen4StreamsIn():
		pend = qwen4PendRep
	case b.injPending:
		pend = qwen4PendInject
	}
	b.injPending = false
	if ql.ple != nil {
		if e := timed(glueCat, func() error {
			if e := p.qwen4PreRows(pend, nil); e != nil {
				return e
			}
			return p.qwen4PLERows(l, ql.ple)
		}); e != nil {
			return e
		}
		pend = qwen4PendNone
	}
	if e := timed(glueCat, func() error { return p.qwen4MixRows(&ql.attn, pend, b.mixed) }); e != nil {
		return e
	}
	var e error
	if ql.linear {
		e = p.qwen4DeltaNetRows(l, Ly, timed)
	} else {
		e = p.qwen4QSARows(l, Ly, g)
	}
	if e != nil {
		return e
	}
	if e := timed(glueCat, func() error { return p.qwen4MixRows(&ql.mlp, qwen4PendInject, b.mixed) }); e != nil {
		return e
	}
	if e := timed(moeCat, func() error { return p.qwen4MoERows(Ly) }); e != nil {
		return e
	}
	if l+1 < len(r.layers) && r.layers[l+1].q4.ple == nil {
		b.injPending = true
		return nil
	}
	return timed(glueCat, func() error { return p.qwen4PreRows(qwen4PendInject, nil) })
}

// qwen4Pend is the update q4_hc_pre_rows makes to the streams before a mixer reads them.
type qwen4Pend int

const (
	qwen4PendNone   qwen4Pend = iota
	qwen4PendRep              // the embedding rows replicated into every stream (q4_rep)
	qwen4PendInject           // the sublayer output b.sub injected by the gates in b.inj (q4_hc_inject)
)

// qwen4PreRows applies pend to the pass's streams and, for a mixer hc, its norm into b.norm and its inject logits into b.inj: one
// q4_hc_pre_rows launch. With pend none and no mixer it launches nothing.
func (p *prefillPass) qwen4PreRows(pend qwen4Pend, hc *qwen4HC) error {
	r, b := p.r, &p.q4
	if pend == qwen4PendNone && hc == nil {
		return nil
	}
	pp := r.q4.p
	rep, sub, inj, normW, injW := ArgNull(), ArgNull(), ArgNull(), ArgNull(), ArgNull()
	switch pend {
	case qwen4PendRep:
		rep = Arg(p.xB)
	case qwen4PendInject:
		sub, inj = Arg(b.sub), Arg(b.inj)
	}
	if hc != nil {
		normW = Arg(hc.norm)
		if hc.hasInject {
			injW = Arg(hc.inject)
		}
	}
	return r.launch(r.q4.rows.pre, LaunchConfig{GridX: uint32(p.M), GridY: 1, GridZ: 1, BlockX: launchgeom.Qwen4PreThreads, BlockY: 1, BlockZ: 1},
		Arg(b.hyper), rep, sub, inj, normW, injW, Arg(b.norm), Arg(b.inj), i32(p.hidden), i32(pp.hc), gpu.ArgValue(float32(1/float64(pp.hc))),
		gpu.ArgValue(pp.eps))
}

func i32(v int) KernelArg { return gpu.ArgValue(int32(v)) }

// qwen4GemmRows is dst[M][N] = a[M][K]·W[N][K]ᵀ, all f32, each value gemv_f32_f32's (qwen4Gemv) for its row.
func (r *cudaResident) qwen4GemmRows(w, a Buffer, N, K, M int, dst Buffer) error {
	gx, gy := launchgeom.Qwen4GemmGrid(N, M)
	return r.launch(r.q4.rows.gemm, LaunchConfig{GridX: gx, GridY: gy, GridZ: 1, BlockX: launchgeom.Qwen4GemmThreads, BlockY: 1, BlockZ: 1},
		Arg(w), Arg(a), i32(N), i32(K), i32(M), Arg(dst))
}

// qwen4Gemm is qwen4GemmRows, or in the fast class for at least Qwen4SgemmMinN weight rows, q4_sgemm_f32 or, on a GEMM wide enough
// to fill the device with its blocks, q4_sgemm_f32_wide: the same sums in another order, the two kernels' alike. The router keeps
// qwen4GemmRows in both classes, so a row's experts are decode's.
func (p *prefillPass) qwen4Gemm(w, a Buffer, N, K, M int, dst Buffer) error {
	r := p.r
	if !p.q4.sgemm || N < launchgeom.Qwen4SgemmMinN {
		return r.qwen4GemmRows(w, a, N, K, M, dst)
	}
	if gx, gy, ok := launchgeom.Qwen4SgemmWideGrid(N, M, r.q4.sms); ok {
		return r.launch(r.q4.rows.sgemmWide, LaunchConfig{GridX: gx, GridY: gy, GridZ: 1, BlockX: launchgeom.Qwen4SgemmThreads, BlockY: 1, BlockZ: 1},
			Arg(w), Arg(a), i32(N), i32(K), i32(M), Arg(dst))
	}
	gx, gy := launchgeom.Qwen4SgemmGrid(N, M)
	return r.launch(r.q4.rows.sgemm, LaunchConfig{GridX: gx, GridY: gy, GridZ: 1, BlockX: launchgeom.Qwen4SgemmThreads, BlockY: 1, BlockZ: 1},
		Arg(w), Arg(a), i32(N), i32(K), i32(M), Arg(dst))
}

// qwen4MixGemm is qwen4Gemm for a hyper-connection mix matrix over the pass's rows. An f32 one goes to qwen4Gemm. An int4 one, in the
// exact class, goes to gemv_w4f32_rows, each row decode's gemv_w4f32 (qwen4MatGemv) bit for bit; in the fast class it is widened into
// b.hcW (q4_dequant_w4) for qwen4Gemm. The launches run in order, so the up mix's widening lands after the down mix's GEMM read b.hcW.
func (p *prefillPass) qwen4MixGemm(m qwen4Mat, a Buffer, N, K int, dst Buffer) error {
	r, M := p.r, p.M
	if !m.int4() {
		return p.qwen4Gemm(m.f, a, N, K, M, dst)
	}
	if p.q4.attn == qwen4AttnExact {
		return r.launch(r.q4.pW4F32Rows, LaunchConfig{GridX: uint32((N + 7) / 8), GridY: uint32(M), GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
			Arg(m.q.W), Arg(a), Arg(m.q.ws16), i32(N), i32(K/8), i32(K/32), i32(M), Arg(dst))
	}
	w, e := r.qwen4MatF32(m, p.q4.hcW)
	if e != nil {
		return e
	}
	return p.qwen4Gemm(w, a, N, K, M, dst)
}

// qwen4NormRows is q4_group_norm over M rows of groups groups of H values: dst = src's groups normed by w (dst may be src).
func (r *cudaResident) qwen4NormRows(src, w, dst Buffer, groups, M int) error {
	return r.launch(r.q4.rows.groupNorm, LaunchConfig{GridX: uint32(groups), GridY: uint32(M), GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1, SharedMemBytes: 256 * 8},
		Arg(src), Arg(w), Arg(dst), i32(r.hidden), gpu.ArgValue(r.q4.p.eps))
}

// qwen4QuantRows quantizes M rows of n floats into the int8 activation rows the batched GEMVs read (decode: qwen4Quant).
func (r *cudaResident) qwen4QuantRows(src Buffer, n, M int, dq, dsc Buffer) error {
	return r.launch(r.bQuant, LaunchConfig{GridX: uint32(M), GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1, SharedMemBytes: 256 * 4},
		Arg(src), i32(n), Arg(dq), Arg(dsc), i32(M))
}

// qwen4MixRows is qwen4Mix over the pass's rows after pend (qwen4PreRows): the streams' norm into b.norm and the inject logits, then
// the low-rank mix into dst.
func (p *prefillPass) qwen4MixRows(hc *qwen4HC, pend qwen4Pend, dst Buffer) error {
	r, M, b := p.r, p.M, &p.q4
	q := r.q4
	pp, H := q.p, p.hidden
	hcH := pp.hc * H
	invHC := float32(1 / float64(pp.hc))
	if e := p.qwen4PreRows(pend, hc); e != nil {
		return e
	}
	if e := p.qwen4MixGemm(hc.down, b.norm, pp.lowrank, hcH, b.down); e != nil {
		return e
	}
	if e := r.launch(q.pDownAct, g1cfg(M*pp.lowrank, 256), Arg(b.down), i32(M*pp.lowrank), gpu.ArgValue(invHC)); e != nil {
		return e
	}
	if e := p.qwen4MixGemm(hc.up, b.down, hcH, pp.lowrank, b.up); e != nil {
		return e
	}
	return r.launch(q.rows.mix, LaunchConfig{GridX: uint32((H + 255) / 256), GridY: uint32(M), GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
		Arg(b.up), Arg(b.norm), Arg(dst), i32(H), i32(pp.hc), gpu.ArgValue(invHC))
}

// qwen4PLERows is the n-gram block over the pass's rows (qwen4PLE): every row's table rows gathered on the host and uploaded once,
// then the projections, norms and gate batched, and the dilated conv walking the rows in order.
func (p *prefillPass) qwen4PLERows(l int, pw *qwen4PLE) error {
	r, M, b := p.r, p.M, &p.q4
	q := r.q4
	pp, H := q.p, p.hidden
	hcH, E := pp.hc*H, pp.pleEmbed
	t := time.Now()
	if e := qwen4GatherRows(b.pleHost, q.ids, p.startPos, M, pp, pw.w, q.ngram.serial); e != nil {
		return e
	}
	q.ngram.gathered.Store(int64(p.startPos + M))
	if r.prof != nil {
		r.prof.ngram += time.Since(t)
	}
	if e := gpu.UploadPageableAsync(r.stream, b.pleEmb, b.pleHost); e != nil {
		return e
	}
	pleQuery, pleGNorm := b.norm, b.up
	if e := p.qwen4Gemm(pw.key, b.pleEmb, hcH, E, M, b.pleKey); e != nil {
		return e
	}
	if e := r.qwen4NormRows(b.pleKey, pw.normKey, b.pleKey, pp.hc, M); e != nil {
		return e
	}
	if e := p.qwen4Gemm(pw.val, b.pleEmb, H, E, M, b.pleVal); e != nil {
		return e
	}
	if e := r.qwen4NormRows(b.hyper, pw.normQuery, pleQuery, pp.hc, M); e != nil {
		return e
	}
	if e := r.launch(q.rows.pleGate, LaunchConfig{GridX: uint32(pp.hc), GridY: uint32(M), GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1, SharedMemBytes: 256 * 4},
		Arg(b.pleKey), Arg(pleQuery), Arg(b.pleVal), Arg(b.pleGated), i32(H), gpu.ArgValue(qwen4InvSqrt(H))); e != nil {
		return e
	}
	if e := r.qwen4NormRows(b.pleGated, pw.normConv, pleGNorm, pp.hc, M); e != nil {
		return e
	}
	if r.dnSpecOn && r.dnSpecPlantForTest != dnSpecPlantVerifyWritesRing {
		// A speculative verify: the previous verify's kept rows into the ring first, then the twin, which reads the ring and this
		// pass's rows and writes nothing; this pass's rows wait in the arena for FoldVerified.
		a := r.dnSpec
		if e := r.qwen4FoldRing(l, pw, a.bank, a.pend); e != nil {
			return e
		}
		if e := r.launch(q.rows.pleConvSpec, g1cfg(hcH, 256), Arg(pleGNorm), Arg(b.pleGated), Arg(pw.conv), Arg(pw.ring), Arg(b.hyper),
			i32(hcH), i32(pp.pleK), i32(pp.ngram), i32(p.startPos), i32(M)); e != nil {
			return e
		}
		return r.copyF32(pleGNorm, a.ple[a.bank^1][l], M*hcH)
	}
	return r.launch(q.rows.pleConv, g1cfg(hcH, 256), Arg(pleGNorm), Arg(b.pleGated), Arg(pw.conv), Arg(pw.ring), Arg(b.hyper), i32(hcH),
		i32(pp.pleK), i32(pp.ngram), i32(p.startPos), i32(M))
}

// qwen4FoldTail writes the first n rows a verify kept in bank into QSA layer l's indexer tail at their positions (a.pos[bank] on), in
// position order, so a later position of the same slot wins: what qsa_idx_tail would have stored for them.
func (r *cudaResident) qwen4FoldTail(l int, ql *qwen4Layer, bank, n int) error {
	a, pp := r.dnSpec, r.q4.p
	for i := range n {
		pos := a.pos[bank] + i
		if e := r.copyF32(a.tail[bank][l].At(i*pp.idxHD*4), ql.tail.At((pos%pp.cr)*pp.idxHD*4), pp.idxHD); e != nil {
			return e
		}
	}
	return nil
}

// qwen4FoldRing writes the first n rows a verify kept in bank into layer l's n-gram conv ring at their positions (a.pos[bank] on): what
// q4_ple_conv_rows would have stored for them.
func (r *cudaResident) qwen4FoldRing(l int, pw *qwen4PLE, bank, n int) error {
	a, pp := r.dnSpec, r.q4.p
	hist, hcH := (pp.pleK-1)*pp.ngram, pp.hc*r.hidden
	if n == 0 || hist == 0 {
		return nil
	}
	for i := range n {
		pos := a.pos[bank] + i
		if e := r.copyF32(a.ple[bank][l].At(i*hcH*4), pw.ring.At((pos%hist)*hcH*4), hcH); e != nil {
			return e
		}
	}
	return nil
}

// qwen4DeltaNetRows is qwen4DeltaNet over the pass's rows: the projections batched, the recurrence through deltaNetRecurRows, the
// gated output norm and the output projection into sub. In a speculative verify (recurrent_spec.go) layer l's row inputs go to the
// arena's bank (specBufs) and the scan twins fold the previous verify's committed rows first (specPending), as stepDeltaNet does.
func (p *prefillPass) qwen4DeltaNetRows(l int, Ly *cudaLayer, timed func(profCat, func() error) error) error {
	r, M, b := p.r, p.M, &p.q4
	dnB := r.specBufs(l, p.dnB)
	dp := r.dnet
	if e := timed(gemvCat, func() error {
		if e := r.qwen4QuantRows(b.mixed, p.hidden, M, p.aqB, p.aScB); e != nil {
			return e
		}
		for _, pr := range []struct {
			w   cudaWQ
			dst Buffer
		}{{Ly.dnQKV, dnB.mix}, {Ly.dnB, dnB.bt}, {Ly.dnA, dnB.at}, {Ly.dnZ, dnB.z}} {
			if e := r.bGemvB(pr.w, p.aqB, p.aScB, ArgNull(), pr.dst, M, 0); e != nil {
				return e
			}
		}
		return nil
	}); e != nil {
		return e
	}
	t := r.profTic()
	pend, pM := r.specPending(l)
	if e := r.deltaNetRecurRows(Ly, M, dnB, pend, pM); e != nil {
		return e
	}
	gn, sh := r.dnGNormRows, uint32(128*4)
	if r.q4.p.sigmoidGate {
		gn, sh = r.q4.rows.gnormSig, 128*8
	}
	if e := r.launch(gn, LaunchConfig{GridX: uint32(dp.nv), GridY: uint32(M), GridZ: 1, BlockX: 128, BlockY: 1, BlockZ: 1, SharedMemBytes: sh},
		Arg(dnB.core), Arg(dnB.z), Arg(Ly.dnNormW), Arg(dnB.g), i32(dp.nv), i32(dp.hv), gpu.ArgValue(Ly.dnGNormEps)); e != nil {
		return e
	}
	r.profToc(recCat, t)
	return timed(gemvCat, func() error {
		if e := r.qwen4QuantRows(dnB.g, dp.valueDim, M, dnB.gq, dnB.gsc); e != nil {
			return e
		}
		return r.bGemvB(Ly.dnOut, dnB.gq, dnB.gsc, ArgNull(), b.sub, M, 0)
	})
}

// qwen4QSARows is qwen4QSA over the pass's rows: q with its gate, k and v, the QK norms, the rotation and the cache store, the indexer
// and the sparse attention, then the gate and the output projection into sub.
func (p *prefillPass) qwen4QSARows(l int, Ly *cudaLayer, g *prefillLayerGeom) error {
	r, M, b, dnB := p.r, p.M, &p.q4, p.dnB
	q := r.q4
	pp := q.p
	t := r.profTic()
	if e := r.qwen4QuantRows(b.mixed, p.hidden, M, p.aqB, p.aScB); e != nil {
		return e
	}
	if e := r.bGemvB(Ly.q, p.aqB, p.aScB, ArgNull(), dnB.qg, M, 0); e != nil {
		return e
	}
	if e := r.launch(r.dnQSplit, g1cfg(M*Ly.qDim, 256), Arg(dnB.qg), Arg(p.qBb), Arg(dnB.gate), i32(M*Ly.qDim), i32(Ly.hd)); e != nil {
		return e
	}
	if e := r.bGemvB(Ly.k, p.aqB, p.aScB, ArgNull(), p.kBb, M, 0); e != nil {
		return e
	}
	if e := r.bGemvB(Ly.v, p.aqB, p.aScB, ArgNull(), p.vBb, M, 0); e != nil {
		return e
	}
	if e := r.launch(r.bQKN, LaunchConfig{GridX: uint32(r.nH + Ly.nKV), GridY: uint32(M), GridZ: 1, BlockX: 128, BlockY: 1, BlockZ: 1, SharedMemBytes: 128 * 8},
		Arg(p.qBb), Arg(p.kBb), Arg(Ly.qNorm), Arg(Ly.kNorm), i32(r.nH), i32(Ly.nKV), i32(Ly.hd), gpu.ArgValue(r.eps), i32(1), i32(M)); e != nil {
		return e
	}
	r.profToc(gemvCat, t)
	if e := p.ropeStore(l, Ly, g, p.startPos, M); e != nil {
		return e
	}
	t = r.profTic()
	if e := p.qwen4Gemm(Ly.q4.idxQK, b.mixed, (pp.idxNH+1)*pp.idxHD, p.hidden, M, b.idxOut); e != nil {
		return e
	}
	if e := p.qwen4IndexerRows(l, Ly); e != nil {
		return e
	}
	if e := p.qwen4AttnRows(l, Ly); e != nil {
		return e
	}
	r.profToc(attnCat, t)
	t = r.profTic()
	defer r.profToc(gemvCat, t)
	if e := r.launch(r.dnAttnGate, g1cfg(M*Ly.qDim, 256), Arg(p.cctxB), Arg(dnB.gate), i32(M*Ly.qDim)); e != nil {
		return e
	}
	if e := r.qwen4QuantRows(p.cctxB, Ly.qDim, M, p.cqB, p.cScB); e != nil {
		return e
	}
	return r.bGemvB(Ly.o, p.cqB, p.cScB, ArgNull(), b.sub, M, 0)
}

// qwen4IndexerRows is qwen4Indexer over the pass's rows: every row's query, the blocks the pass completes compressed into the
// layer's keys, the unfinished block's raw keys into its tail, each row's block scores and its selection. In a speculative verify the
// tail is left as it was: the previous verify's kept rows go into it first (qwen4FoldTail), and this pass's raw keys go to the arena
// for FoldVerified, since a rejected row's slot is one an accepted position of the same block still needs. A block the verify completes
// with a rejected row leaves a key no selection reads: a row scores only the blocks before its own, and decode compresses the block
// again when it completes it.
func (p *prefillPass) qwen4IndexerRows(l int, Ly *cudaLayer) error {
	r, M, b, s := p.r, p.M, &p.q4, p.startPos
	q, ql := r.q4, Ly.q4
	pp := q.p
	spec := r.dnSpecOn && r.dnSpecPlantForTest != dnSpecPlantVerifyWritesTail
	if spec {
		if e := r.qwen4FoldTail(l, ql, r.dnSpec.bank, r.dnSpec.pend); e != nil {
			return e
		}
	}
	ldqk := (pp.idxNH + 1) * pp.idxHD
	nBlk := (s + M) / pp.cr
	ldS, W := max(nBlk, 1), launchgeom.QSASelWords(nBlk)
	bFirst, bEnd := s/pp.cr, nBlk
	if bEnd > ql.keyBlocks {
		return fmt.Errorf("cuda qwen4: position %d needs %d indexer key blocks, the cache holds %d", s+M-1, bEnd, ql.keyBlocks)
	}
	if e := r.launch(q.pIdxQuery, LaunchConfig{GridX: uint32(M), GridY: 1, GridZ: 1, BlockX: uint32(pp.idxNH * pp.idxHD), BlockY: 1, BlockZ: 1},
		append([]KernelArg{Arg(b.idxOut), i32(ldqk), Arg(ql.idxQN), Arg(q.invF), i32(pp.idxNH), i32(pp.idxHD), i32(pp.idxHalf), i32(s),
			gpu.ArgValue(pp.eps), i32(1), gpu.ArgValue(1.0), Arg(b.qo)}, p.qwen4RowRope()...)...); e != nil {
		return e
	}
	if bEnd > bFirst {
		if e := r.launch(q.pIdxCompress, LaunchConfig{GridX: uint32(bEnd - bFirst), GridY: 1, GridZ: 1, BlockX: uint32(pp.idxHD), BlockY: 1, BlockZ: 1},
			append([]KernelArg{Arg(b.idxOut), i32(ldqk), i32(pp.idxNH * pp.idxHD), Arg(ql.tail), Arg(ql.idxKN), Arg(q.invF), i32(pp.idxHD),
				i32(pp.idxHalf), i32(pp.cr), i32(s), i32(bFirst), gpu.ArgValue(pp.eps), i32(1), gpu.ArgValue(1.0), Arg(ql.keys)}, r.qwen4BlockRope(0)...)...); e != nil {
			return e
		}
	}
	if spec {
		// Every row's raw key into the arena, row m at row m (its "block" the arena's width, from position 0).
		a := r.dnSpec
		if e := r.launch(q.pIdxTail, LaunchConfig{GridX: uint32(M), GridY: 1, GridZ: 1, BlockX: uint32(pp.idxHD), BlockY: 1, BlockZ: 1},
			Arg(b.idxOut), i32(ldqk), i32(pp.idxNH*pp.idxHD), i32(pp.idxHD), i32(a.rows), i32(0), i32(0), Arg(a.tail[a.bank^1][l])); e != nil {
			return e
		}
	} else if row0 := max(bEnd*pp.cr-s, 0); row0 < M {
		if e := r.launch(q.pIdxTail, LaunchConfig{GridX: uint32(M - row0), GridY: 1, GridZ: 1, BlockX: uint32(pp.idxHD), BlockY: 1, BlockZ: 1},
			Arg(b.idxOut), i32(ldqk), i32(pp.idxNH*pp.idxHD), i32(pp.idxHD), i32(pp.cr), i32(s), i32(row0), Arg(ql.tail)); e != nil {
			return e
		}
	}
	if nBlk > 0 {
		scale := gpu.ArgValue(qwen4InvSqrt(pp.idxHD))
		args := []KernelArg{Arg(b.qo), Arg(ql.keys), i32(pp.idxNH), i32(pp.idxHD), i32(pp.cr), i32(s), i32(M), scale, i32(ldS), Arg(b.scores)}
		var e error
		if M >= launchgeom.QSAScoreWideMinRows && q.rows.scoresWide != (Pipeline{}) {
			e = r.launch(q.rows.scoresWide, LaunchConfig{GridX: uint32((nBlk + launchgeom.QSAScoreWideBlocks - 1) / launchgeom.QSAScoreWideBlocks),
				GridY: uint32((M + launchgeom.QSAScoreWideRows - 1) / launchgeom.QSAScoreWideRows), GridZ: 1, BlockX: launchgeom.QSAThreads, BlockY: 1, BlockZ: 1}, args...)
		} else {
			e = r.launch(q.pIdxScores, LaunchConfig{GridX: uint32((nBlk + launchgeom.QSAScoreBlocks - 1) / launchgeom.QSAScoreBlocks),
				GridY: uint32((M + launchgeom.QSAScoreRows - 1) / launchgeom.QSAScoreRows), GridZ: 1, BlockX: launchgeom.QSAThreads, BlockY: 1, BlockZ: 1}, args...)
		}
		if e != nil {
			return e
		}
	}
	if e := r.launch(q.pTopK, LaunchConfig{GridX: uint32(M), GridY: 1, GridZ: 1, BlockX: launchgeom.QSAThreads, BlockY: 1, BlockZ: 1},
		Arg(b.scores), i32(ldS), i32(s), i32(pp.cr), i32(pp.budget/pp.cr), i32(W), Arg(b.sel)); e != nil {
		return e
	}
	return r.qwen4TapBlocks(Ly.idx, s, M, b.sel, W)
}

// qwen4AttnRows attends every row over the blocks its bitmap chose and its unfinished block, from layer l's cache, into cctxB: the
// tile unions, then the fast class's one tensor-core launch, or the exact class's attn_qsa_rows launches over runs of rows that take
// decode's key splits.
func (p *prefillPass) qwen4AttnRows(l int, Ly *cudaLayer) error {
	r, M, b, s := p.r, p.M, &p.q4, p.startPos
	q := r.q4
	pp := q.p
	W := launchgeom.QSASelWords((s + M) / pp.cr)
	R, tiles, entCap, splits := r.qwen4AttnShape(Ly, s, M, b.attn)
	if e := r.launch(q.pUnion, LaunchConfig{GridX: uint32(tiles), GridY: 1, GridZ: 1, BlockX: launchgeom.QSAThreads, BlockY: 1, BlockZ: 1},
		Arg(b.sel), i32(W), i32(M), i32(R), i32(entCap), Arg(b.ent), Arg(b.emask), Arg(b.ecount)); e != nil {
		return e
	}
	// attn launches rows [m0, m0+n) at ns splits: their tiles' unions start at tile m0/R.
	attn := func(pipe Pipeline, cfg LaunchConfig, m0, n, ns int) error {
		t0 := m0 / R
		qd := r.nH * Ly.hd
		if e := r.launch(pipe, cfg, Arg(p.qBb.At(m0*qd*4)), Arg(r.kvK(l)), Arg(r.kvV(l)), Arg(r.kvT(l)), Arg(b.ent.At(t0*entCap*4)),
			Arg(b.emask.At(t0*entCap*4)), Arg(b.ecount.At(t0*4)), i32(entCap), i32(r.nH), i32(Ly.nKV), i32(Ly.hd), i32(s+m0), i32(n), i32(R),
			i32(pp.cr), gpu.ArgValue(r.attnScale), Arg(p.cctxB.At(m0*qd*4)), Arg(b.part)); e != nil {
			return e
		}
		if ns <= 1 {
			return nil
		}
		return r.launch(q.pCombine, LaunchConfig{GridX: uint32(r.nH), GridY: uint32(n), GridZ: 1, BlockX: uint32(Ly.hd), BlockY: 1, BlockZ: 1},
			Arg(b.part), i32(ns), i32(r.nH), i32(Ly.hd), Arg(p.cctxB.At(m0*qd*4)))
	}
	switch b.attn {
	case qwen4AttnMMA:
		return attn(q.rows.attnMMA, LaunchConfig{GridX: uint32(Ly.nKV), GridY: uint32(launchgeom.QSAMMABlocks(tiles)), GridZ: uint32(splits),
			BlockX: launchgeom.QSAMMAThreads, BlockY: 1, BlockZ: 1}, 0, M, splits)
	case qwen4AttnTiled:
		return attn(q.pAttn, LaunchConfig{GridX: uint32(Ly.nKV), GridY: uint32(tiles), GridZ: uint32(splits), BlockX: launchgeom.QSAThreads,
			BlockY: 1, BlockZ: 1, SharedMemBytes: launchgeom.QSAAttnShmem(Ly.hd)}, 0, M, splits)
	}
	for m0 := 0; m0 < M; {
		ns := r.qwen4ExactSplits(Ly, s+m0)
		n := 1
		for n < b.partRows && m0+n < M && r.qwen4ExactSplits(Ly, s+m0+n) == ns {
			n++
		}
		cfg := LaunchConfig{GridX: uint32(Ly.nKV), GridY: uint32(n), GridZ: uint32(ns), BlockX: launchgeom.QSAThreads, BlockY: 1, BlockZ: 1,
			SharedMemBytes: launchgeom.QSAAttnShmem(Ly.hd)}
		if e := attn(q.pAttn, cfg, m0, n, ns); e != nil {
			return e
		}
		m0 += n
	}
	return nil
}

// qwen4MoERows is qwen4MoE over the pass's rows: the f32 router and the routing of every row, the rows bucketed by expert on the host,
// the routed experts into the rank-major outputs (qwen4ExpertsRows), the shared expert's rows, then one q4_moe_fold_rows: the fold
// into sub in rank order (decode's fused multiply-add per expert) and the gated shared expert after it.
func (p *prefillPass) qwen4MoERows(Ly *cudaLayer) error {
	r, M, b := p.r, p.M, &p.q4
	q, H := r.q4, p.hidden
	if e := r.qwen4QuantRows(b.mixed, H, M, p.mqB, p.mScB); e != nil {
		return e
	}
	if e := r.qwen4GemmRows(Ly.routerW, b.mixed, r.nE, H, M, b.logits); e != nil {
		return e
	}
	if e := r.launch(q.rows.route, LaunchConfig{GridX: uint32(M), GridY: 1, GridZ: 1, BlockX: routeThreads, BlockY: 1, BlockZ: 1},
		Arg(b.logits), Arg(Ly.routerB), Arg(b.rIdx), Arg(b.rWgt), i32(r.nE), i32(r.topK), gpu.ArgValue(r.moeSigmoid),
		gpu.ArgValue(r.moeNormTopK), gpu.ArgValue(r.moeScale)); e != nil {
		return e
	}
	if e := r.qwen4TapRoute(Ly.idx, p.startPos, M, b.rIdx); e != nil {
		return e
	}
	if b.pairs {
		if e := p.qwen4ExpertsPairs(Ly); e != nil {
			return e
		}
	} else {
		if e := r.stream.Sync(); e != nil {
			return e
		}
		if e := gpu.Download(b.rIdx, b.hostIdx); e != nil {
			return e
		}
		if e := p.qwen4ExpertsRows(Ly); e != nil {
			return e
		}
	}
	shDown, shGl := ArgNull(), ArgNull()
	if Ly.hasShared {
		si := r.sharedInter
		if e := r.bGemvB(Ly.shGU, p.mqB, p.mScB, ArgNull(), b.shGU, M, 0); e != nil {
			return e
		}
		if e := r.launch(r.bGluRows, LaunchConfig{GridX: uint32(M), GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1, SharedMemBytes: 32 * 4},
			Arg(b.shGU), i32(2*si), i32(0), i32(si), i32(si), gpu.ArgValue(r.act), Arg(b.shQ), Arg(b.shSc), Arg(b.shScr)); e != nil {
			return e
		}
		if e := r.bGemvB(Ly.shDown, b.shQ, b.shSc, ArgNull(), b.shDown, M, 0); e != nil {
			return e
		}
		if e := p.qwen4Gemm(Ly.q4.shGate, b.mixed, 1, H, M, b.shGl); e != nil {
			return e
		}
		shDown, shGl = Arg(b.shDown), Arg(b.shGl)
	}
	return r.launch(q.rows.fold, g1cfg(M*H, 256), Arg(b.sub), Arg(b.moeOut), Arg(b.rWgt), shDown, shGl, i32(r.topK), i32(H), i32(M))
}

// qwen4ExpertsRows runs every routed (row, rank) pair of b.hostIdx on the grouped kernels, one gate||up, GLU and down launch per
// distinct expert, each pair's unweighted output into moeOut's rank-major row rank*M + row. Under the expert cache each expert is
// admitted to a slot before its launches, which name the slot (qwen4AdmitExpert); the outputs are the same bits in any order.
func (p *prefillPass) qwen4ExpertsRows(Ly *cudaLayer) error {
	r, M, b := p.r, p.M, &p.q4
	H, inter, topK := p.hidden, r.moeInter, r.topK
	gu := 2 * inter
	experts, byExpert := moecache.GroupByExpert(b.hostIdx, M, topK)
	var admit func(e uint32) (KernelArg, error)
	if r.cacheExperts && Ly.expCache != nil {
		moecache.AdmissionOrder(experts, byExpert, Ly.expCache)
		var err error
		if admit, err = r.qwen4AdmitExpert(Ly); err != nil {
			return err
		}
	}
	pairRow := make([]uint32, 0, M*topK)
	pairDst := make([]uint32, 0, M*topK)
	start := make([]int, 0, len(experts)+1)
	for _, e := range experts {
		start = append(start, len(pairRow))
		for _, pr := range byExpert[e] {
			pairRow = append(pairRow, uint32(pr.Row))
			pairDst = append(pairDst, uint32(pr.Rank*M+pr.Row))
		}
	}
	start = append(start, len(pairRow))
	for _, up := range []struct {
		dst Buffer
		src []uint32
	}{{b.pairRow, pairRow}, {b.pairDst, pairDst}, {b.expIDs, slices.Clone(experts)}} {
		if e := gpu.Upload(up.dst, up.src); e != nil {
			return e
		}
	}
	if b.fastExp {
		return p.qwen4ExpertsTC(Ly, experts, start)
	}
	for i := range experts {
		p0, n := start[i], start[i+1]-start[i]
		tiles := uint32((n + moeRowsTile - 1) / moeRowsTile)
		slot := Arg(b.expIDs.At(i * 4))
		if admit != nil {
			var err error
			if slot, err = admit(experts[i]); err != nil {
				return err
			}
		}
		if e := r.launch(r.bMoeRows, LaunchConfig{GridX: uint32((gu + 7) / 8), GridY: tiles, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
			Arg(Ly.expGU.W), Arg(p.mqB), Arg(Ly.expGU.ws16), Arg(p.mScB), slot, i32(gu), i32(H/8), i32(H/32),
			Arg(b.pairRow.At(p0*4)), ArgNull(), i32(n), Arg(b.tmpGU)); e != nil {
			return e
		}
		if e := r.launch(r.bGluRows, LaunchConfig{GridX: uint32(n), GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1, SharedMemBytes: 32 * 4},
			Arg(b.tmpGU), i32(gu), i32(0), i32(inter), i32(inter), gpu.ArgValue(r.act), Arg(b.tq), Arg(b.tsc), Arg(b.tscr)); e != nil {
			return e
		}
		// A narrow expert (an inter not a multiple of 32) is one short group, as qwen4MoE's down launch reads it.
		if e := r.launch(r.bMoeRows, LaunchConfig{GridX: uint32((H + 7) / 8), GridY: tiles, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
			Arg(Ly.expDown.W), Arg(b.tq), Arg(Ly.expDown.ws16), Arg(b.tsc), slot, i32(H), i32(inter/8), i32((inter+31)/32),
			ArgNull(), Arg(b.pairDst.At(p0*4)), i32(n), Arg(b.moeOut)); e != nil {
			return e
		}
	}
	return nil
}

// qwen4AdmitExpert prepares a layer's prefill admissions under the expert cache and returns the admit step: expert e is made
// resident in a slot of Ly's cache (one copy if it missed) and its slot's entry in the identity table is returned for the launches
// to name. It is prefillMoEExpertMajorRun's admitExpert: with the overlap resources a miss is copied on dmaQ and the expert's
// launches wait for it on the device, and a slot is not copied over until the launches that read it last have run.
func (r *cudaResident) qwen4AdmitExpert(Ly *cudaLayer) (func(e uint32) (KernelArg, error), error) {
	if err := r.drainCPUCopies(); err != nil { // decode's CPU path may still be copying into the slots
		return nil, err
	}
	if r.q4.slotIdent == (Buffer{}) {
		ids := make([]uint32, r.nE)
		for i := range ids {
			ids[i] = uint32(i)
		}
		ident := r.au32(r.nE)
		if err := gpu.Upload(ident, ids); err != nil {
			r.dev.ReleaseBuf(ident)
			return nil, err
		}
		r.q4.slotIdent = ident
	}
	c := Ly.expCache
	dma := r.prefillDMABegin()
	prevSlot := -1
	return func(e uint32) (KernelArg, error) {
		if dma && prevSlot >= 0 {
			if err := r.stream.Record(r.pfUse[prevSlot]); err != nil {
				return KernelArg{}, err
			}
			r.pfUsed[prevSlot] = true
		}
		slot, hit := c.Admit(e)
		prevSlot = slot
		if !hit {
			var err error
			if dma {
				err = r.prefillDMAExpert(Ly, int(e), slot)
			} else {
				r.expBatch = r.expBatch[:0]
				r.appendExpertSlot(&Ly.expGU, int(e), slot)
				r.appendExpertSlot(&Ly.expDown, int(e), slot)
				err = gpu.UploadBatch(r.expBatch)
				if pe := r.permuteQueued(err != nil); err == nil {
					err = pe
				}
			}
			if err != nil {
				c.Unadmit(slot, e)
				return KernelArg{}, err
			}
		}
		return Arg(r.q4.slotIdent.At(slot * 4)), nil
	}, nil
}

// qwen4ExpertsPairs is qwen4ExpertsRows for a short pass (qwen4PairsFor): every (row, rank) pair in one gate||up launch, one GLU
// launch and one down launch on gemv_w4a8_moe_pairs, the routing read where the router wrote it, so the layer neither waits for the
// device nor launches per expert. Each pair's unweighted output lands in moeOut's rank-major row rank*M + row, as the grouped
// path's does, bit for bit, for q4_moe_fold_rows.
func (p *prefillPass) qwen4ExpertsPairs(Ly *cudaLayer) error {
	r, M, b := p.r, p.M, &p.q4
	H, inter, topK := p.hidden, r.moeInter, r.topK
	gu, P := 2*inter, M*topK
	r.q4.pairsLayers++
	if e := r.launch(r.q4.pPairs, LaunchConfig{GridX: uint32((gu + 7) / 8), GridY: uint32(P), GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
		Arg(Ly.expGU.W), Arg(p.mqB), Arg(Ly.expGU.ws16), Arg(p.mScB), Arg(b.rIdx), i32(gu), i32(gu), i32(H/8), i32(H/32),
		i32(topK), i32(M), i32(1), i32(0), Arg(b.tmpGU)); e != nil {
		return e
	}
	if e := r.launch(r.bGluRows, LaunchConfig{GridX: uint32(P), GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1, SharedMemBytes: 32 * 4},
		Arg(b.tmpGU), i32(gu), i32(0), i32(inter), i32(inter), gpu.ArgValue(r.act), Arg(b.tq), Arg(b.tsc), Arg(b.tscr)); e != nil {
		return e
	}
	// A narrow expert (an inter not a multiple of 32) is one short group, as qwen4MoE's down launch reads it.
	return r.launch(r.q4.pPairs, LaunchConfig{GridX: uint32((H + 7) / 8), GridY: uint32(P), GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
		Arg(Ly.expDown.W), Arg(b.tq), Arg(Ly.expDown.ws16), Arg(b.tsc), Arg(b.rIdx), i32(H), i32(H), i32(inter/8), i32((inter+31)/32),
		i32(topK), i32(M), i32(0), i32(1), Arg(b.moeOut))
}

// qwen4TailLastRow ends a tailLastLogits pass on a Qwen4-MoE model: the last row's streams into the decode state, then decode's own
// head (familyHead: the final mixer and the LM head).
func (p *prefillPass) qwen4TailLastRow() error {
	r, M := p.r, p.M
	q := r.q4
	hcH := q.p.hc * p.hidden
	p.outs = make([][]float32, M)
	if e := r.copyF32(p.q4.hyper.At((M-1)*hcH*4), q.hyper, hcH); e != nil {
		return e
	}
	if e := r.familyHead(); e != nil {
		return e
	}
	if e := r.stream.Sync(); e != nil {
		return e
	}
	if e := gpu.ReadToHost(r.logits, r.logitsPinned); e != nil {
		return e
	}
	p.outs[M-1] = slices.Clone(r.logitsHost)
	return r.launchErr
}

// qwen4TailAllRows ends a tailAllLogits or tailAllArgmax pass on a Qwen4-MoE model (PrefillLastN, PrefillLastNArgmax: a
// speculative verify): each row's streams into the decode state and decode's own head, as qwen4TailLastRow does for the last, so every
// row's logits are the bits a decode step at its position gives. The argmax form keeps the rows' logits on the device and takes one
// argmax_rows over them; the logits form reads each row back. A verify is at most a few rows: one head a row reads the LM head M times,
// which a batched final mixer and head may replace once a profile says it matters.
func (p *prefillPass) qwen4TailAllRows(argmax bool) error {
	r, M := p.r, p.M
	q := r.q4
	hcH := q.p.hc * p.hidden
	if argmax {
		defer r.onLine(mem.LineScratch)()
		r.growLogitsB(M)
	} else {
		p.outs = make([][]float32, M)
	}
	for m := range M {
		if e := r.copyF32(p.q4.hyper.At(m*hcH*4), q.hyper, hcH); e != nil {
			return e
		}
		if e := r.familyHead(); e != nil {
			return e
		}
		if argmax {
			if e := r.copyF32(r.logits, r.logitsB.At(m*r.vocab*4), r.vocab); e != nil {
				return e
			}
			continue
		}
		if e := r.stream.Sync(); e != nil {
			return e
		}
		if e := gpu.ReadToHost(r.logits, r.logitsPinned); e != nil {
			return e
		}
		p.outs[m] = slices.Clone(r.logitsHost)
	}
	if argmax {
		p.ids = make([]int, M)
		if e := r.argmaxRows(r.logitsB, r.logitsBIdx, M, p.ids); e != nil {
			return e
		}
	}
	return r.launchErr
}

// qwen4SelTap receives, for layer l and position pos, a row's block selection (blocks: the chosen block ids, ascending) or its
// routed experts (in rank order).
type qwen4SelTap func(l, pos int, blocks bool, ids []uint32)

// qwen4TapBlocks hands the selection bitmaps of M rows from pos0 (W words a row) to the tap, when one is set.
func (r *cudaResident) qwen4TapBlocks(l, pos0, M int, sel Buffer, W int) error {
	tap := r.q4.selTap
	if tap == nil {
		return nil
	}
	if e := r.stream.Sync(); e != nil {
		return e
	}
	words := make([]uint32, M*W)
	if e := gpu.Download(sel, words); e != nil {
		return e
	}
	for m := range M {
		var ids []uint32
		for b := range W * 32 {
			if words[m*W+b/32]>>(b%32)&1 != 0 {
				ids = append(ids, uint32(b))
			}
		}
		tap(l, pos0+m, true, ids)
	}
	return nil
}

// qwen4TapRoute hands the routed experts of M rows from pos0 (r.topK a row, in idx) to the tap, when one is set.
func (r *cudaResident) qwen4TapRoute(l, pos0, M int, idx Buffer) error {
	tap := r.q4.selTap
	if tap == nil {
		return nil
	}
	if e := r.stream.Sync(); e != nil {
		return e
	}
	ids := make([]uint32, M*r.topK)
	if e := gpu.Download(idx, ids); e != nil {
		return e
	}
	for m := range M {
		tap(l, pos0+m, false, ids[m*r.topK:(m+1)*r.topK])
	}
	return nil
}

// qwen4TailHandoff ends a pass on a split range before the last: every row's four streams and its token id, the rows the next
// range's pass takes (qwen4Inputs), as downloadHandoff is for one token.
func (p *prefillPass) qwen4TailHandoff() error {
	r, M := p.r, p.M
	hcH := r.q4.p.hc * p.hidden
	all := make([]float32, M*hcH)
	if e := gpu.Download(p.q4.hyper, all); e != nil {
		return e
	}
	p.outs = make([][]float32, M)
	for m := range M {
		row := make([]float32, hcH+1)
		copy(row, all[m*hcH:(m+1)*hcH])
		row[hcH] = float32(r.q4.ids[p.startPos+m])
		p.outs[m] = row
	}
	return r.launchErr
}

// qwen4ExpertsTC is qwen4ExpertsRows in the fast class: every pair's activation row gathered in expert order (b.pairRow, uploaded),
// one grouped tensor-core GEMM for every expert's gate||up rows (its slice of the stack), one GLU over every pair, and one grouped
// down GEMM writing each pair's row straight to moeOut's rank-major row (b.pairDst). Each row's values are gemm_w4a8_tc80's for it.
func (p *prefillPass) qwen4ExpertsTC(Ly *cudaLayer, experts []uint32, start []int) error {
	r, b := p.r, &p.q4
	H, inter := p.hidden, r.moeInter
	gu, P := 2*inter, start[len(start)-1]
	if e := r.launch(r.q4.rows.gather, LaunchConfig{GridX: uint32(P), GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
		Arg(p.mqB), Arg(p.mScB), Arg(b.pairRow), i32(H/4), Arg(b.gA), Arg(b.gS)); e != nil {
		return e
	}
	bm := launchgeom.Qwen4GroupedTile(P, len(experts))
	var tiles []int32
	for i, ex := range experts {
		for p0 := start[i]; p0 < start[i+1]; p0 += bm {
			tiles = append(tiles, int32(ex), int32(p0), int32(min(bm, start[i+1]-p0)))
		}
	}
	if e := gpu.Upload(b.tiles, tiles); e != nil {
		return e
	}
	pipe := r.q4.rows.grouped64
	if bm == 32 {
		pipe = r.q4.rows.grouped32
	}
	// grouped is one launch over every tile, expert e's rows of stack w (n weight rows a expert, w.K columns) against its pairs.
	grouped := func(w cudaWQ, n int, a, as Buffer, rowIdx KernelArg, dst Buffer) error {
		gx, _ := launchgeom.GemmTC80Grid(n, 1, bm)
		r.fastGemmLaunches++
		return r.launch(pipe, LaunchConfig{GridX: gx, GridY: uint32(len(tiles) / 3), GridZ: 1, BlockX: launchgeom.GemmTC80Threads, BlockY: 1, BlockZ: 1},
			Arg(w.W), Arg(a), Arg(w.ws16), Arg(as), Arg(b.tiles), rowIdx, i32(n), i32(w.K/8), i32(w.K/32), Arg(dst))
	}
	if e := grouped(Ly.expGU, gu, b.gA, b.gS, ArgNull(), b.pairOut); e != nil {
		return e
	}
	if e := r.launch(r.bGluRows, LaunchConfig{GridX: uint32(P), GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1, SharedMemBytes: 32 * 4},
		Arg(b.pairOut), i32(gu), i32(0), i32(inter), i32(inter), gpu.ArgValue(r.act), Arg(b.pq), Arg(b.psc), Arg(b.pscr)); e != nil {
		return e
	}
	return grouped(Ly.expDown, H, b.pq, b.psc, Arg(b.pairDst), b.moeOut)
}

// qwen4RowRope is qsa_idx_query's rotation arguments for the pass: each row's m-RoPE triple (the pass's rposT/H/W) and the layout
// when the pass has an m-RoPE table, or none, which rotates row m at startPos+m.
func (p *prefillPass) qwen4RowRope() []KernelArg {
	r := p.r
	if p.mropeWin == nil {
		return []KernelArg{ArgNull(), ArgNull(), ArgNull(), gpu.ArgValue(int32(0)), gpu.ArgValue(int32(0)), gpu.ArgValue(int32(0))}
	}
	return []KernelArg{Arg(p.rposT), Arg(p.rposH), Arg(p.rposW), gpu.ArgValue(r.mropeSec0), gpu.ArgValue(r.mropeSec1), gpu.ArgValue(r.mropeMode)}
}

// qwen4RopeBlocks records, for a pass with an m-RoPE table (p.mropePos, absolute from position 0), the triple of the first row of
// every block that starts before the pass's end, and uploads them for the indexer keys this pass and later steps compress
// (qwen4BlockRope). Taken from the whole table each pass, so a pass resumed after a restore reads nothing a former sequence left.
// A pass with no table leaves none (from position 0) or is declined after an image turn's rows (qwen4PassDecline).
func (p *prefillPass) qwen4RopeBlocks() error {
	q, s, M := p.r.q4, p.startPos, p.M
	if p.mropePos == nil {
		if s == 0 {
			q.blkN = 0
		}
		return nil
	}
	cr := q.p.cr
	nb := (s + M + cr - 1) / cr
	if nb > q.maxBlocks || len(p.mropePos) < s+M {
		return fmt.Errorf("cuda qwen4: an m-RoPE table of %d rows for a pass to %d (%d indexer blocks, the cache holds %d)", len(p.mropePos), s+M, nb, q.maxBlocks)
	}
	for b := range nb {
		t := p.mropePos[b*cr]
		q.blkHost[3*b], q.blkHost[3*b+1], q.blkHost[3*b+2] = int32(t[0]), int32(t[1]), int32(t[2])
	}
	q.blkN = nb
	if nb == 0 {
		return nil
	}
	return gpu.UploadPageableAsync(p.r.stream, q.blkRope, q.blkHost[:3*nb])
}
