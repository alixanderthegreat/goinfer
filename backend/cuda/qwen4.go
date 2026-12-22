//go:build cuda

package cuda

import (
	"fmt"
	"math"
	"os"

	"github.com/townsendmerino/aikit/v2/linalg"
	gpu "github.com/townsendmerino/goinfer/backend/cuda/internal/gpudev"
	"github.com/townsendmerino/goinfer/backend/cuda/internal/launchgeom"
	"github.com/townsendmerino/goinfer/decoder"
	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
	"github.com/townsendmerino/goinfer/internal/runtime/program"
)

// A Qwen4-MoE layer (program.OpQwen4) runs as one step, qwen4Visit, over the model's four-stream hyper-connection state: the
// optional n-gram block, the attention hyper-connection, a Gated DeltaNet or a QSA attention, the MLP hyper-connection and the
// sparse MoE. The DeltaNet, the gated attention's projections, norms and rotation, and the routed experts run on the kernels the
// Qwen3.5 hybrids use; QSA's indexer and attention on qsa.cu's; the hyper-connections and the n-gram block on qwen4.cu's. The
// small matrices of the indexer, the n-gram block and the hyper-connections' inject are held as f32 and multiplied by gemv_f32_f32; a
// hyper-connection's down and up mixes are held as the load holds them when that is int4 (qwen4HCInt4) and multiplied by gemv_w4f32,
// else as f32 too. The
// layer's mixer kind (cudaMixerOf) is DeltaNet on a linear layer and attention on a QSA one, so the recurrent state, the KV pools and
// the layer geometry are the ones those kinds take.

// qwen4Params is the model-level Qwen4-MoE geometry admit resolves.
type qwen4Params struct {
	hc, lowrank           int
	idxNH, idxHD, idxHalf int
	budget, cr            int
	ngram, perNgram       int
	pleEmbed, pleK        int
	eos                   int
	sigmoidGate           bool
	eps                   float64
	invFreq               []float64 // the rotation's inverse frequencies, for the indexer's double-precision rotation
	final                 hostQwen4HC
	mtp                   bool // an MTP head's block (cudaQwen4MTP): its first layer takes the streams the step projects (qwen4StreamsIn)
}

// hostQwen4HC is one hyper-connection mixer's planned weights: the per-stream norm [hc*H], the low-rank down [lowrank, hc*H] and up
// [hc*H, lowrank] mixes, and the per-stream inject [hc, hc*H] (empty on the final mixer), always f32: four rows, read faster by
// gemv_f32_f32's block a row than by a warp a row, and a fraction of the bytes.
type hostQwen4HC struct {
	norm, inject []float32
	down, up     hostQwen4Mat
}

// hostQwen4Mat is one planned hyper-connection matrix: the load's int4 weight as upW takes it (q, when qwen4HCInt4), or its floats.
type hostQwen4Mat struct {
	q    hostW
	f    []float32
	int4 bool
}

// qwen4HCInt4 reports whether a hyper-connection mix matrix is held on the device as the load's int4 (a quantized load: its K a whole
// number of the 32-wide groups upW's layout takes), an eighth of the f32 matrix's bytes, multiplied by gemv_w4f32 (a warp a row).
// Widened to f32 and read by gemv_f32_f32 instead (a block a row), the two mixes took ~70 us a mixer on a 16 GiB sm_120 card at
// Qwen4-35B-A3B's shapes, ~5.7 ms of a decoded token over its 81 mixers; int4 by gemv_w4f32 takes ~12 us (goinfer #134).
func qwen4HCInt4(w *linalg.WeightMat) bool { return w.Kind() == "int4" && w.Cols()%32 == 0 }

// hostQwen4Layer is one layer's planned Qwen4-MoE weights beside the DeltaNet, attention and MoE ones on hlayer: its two
// hyper-connection mixers, the indexer (a QSA layer), the n-gram block's matrices and tables (its layer), and the shared expert's
// f32 gate.
type hostQwen4Layer struct {
	linear              bool
	attn, mlp           hostQwen4HC
	idxQK, idxQN, idxKN []float32
	ple                 *hostQwen4PLE
	shGate              []float32
}

// hostQwen4PLE is the n-gram block's planned weights; its embedding table stays where the load holds it (in memory or mapped from
// the file) and the rows each token needs are gathered on the host.
type hostQwen4PLE struct {
	key, val                     []float32
	normKey, normQuery, normConv []float32
	conv                         []float32
}

// qwen4HC is a hyper-connection mixer's device weights.
type qwen4HC struct {
	norm, inject Buffer
	down, up     qwen4Mat
	hasInject    bool
}

// qwen4Mat is one hyper-connection mix matrix on the device: int4 in upW's layout (q, kind "int4"; gemv_w4f32, gemv_w4f32_rows and
// q4_dequant_w4 read it) or f32 (f).
type qwen4Mat struct {
	q cudaWQ
	f Buffer
}

func (m qwen4Mat) int4() bool { return m.q.kind == "int4" }

// qwen4Layer is one layer's device state beside cudaLayer's DeltaNet, attention and MoE buffers.
type qwen4Layer struct {
	linear              bool
	attn, mlp           qwen4HC
	idxQK, idxQN, idxKN Buffer
	keys, tail          Buffer // the compressed indexer keys, one row of idxHD per complete block, and the unfinished block's raw keys
	keyBlocks           int    // the blocks keys holds
	cr, idxHD           int    // the positions a block compresses and a compressed key's width
	tailFloats          int
	ple                 *qwen4PLE
	shGate              Buffer
	steps               []qwen4Step // the layer's token as steps (qwen4Steps), built at its first visit
}

// qwen4PLE is the n-gram block's device weights, its conv ring, and the load's table the rows are gathered from.
type qwen4PLE struct {
	key, val                     Buffer
	normKey, normQuery, normConv Buffer
	conv, ring                   Buffer
	ringFloats                   int
	w                            *archparts.Qwen4PLEWeights
	spans                        [][]byte  // qwen4ShardBytes(w): the mapped table's bytes, nil when it is in memory
	host                         []float32 // the token's gathered n-gram rows, uploaded into qwen4Resident.pleEmb
}

// qwen4Resident is the model-level Qwen4-MoE state on cudaResident: the pipelines, the final mixer, the hyper-connection state and
// the per-token scratch.
type qwen4Resident struct {
	p *qwen4Params

	// slotIdent is slot i's index at entry i, for every slot a layer's expert cache can hold (one per expert, so a resize never
	// outgrows it): under the cache the prefill's grouped launches name a slot through it (qwen4AdmitExpert).
	slotIdent Buffer

	pRep, pGroupNorm, pDownAct, pMix, pInject, pGNormSig, pPLEGate, pPLEConv      Pipeline
	pDequantW4, pW4F32, pW4F32Rows                                                Pipeline
	pSlotsGU, pGluRows, pSlotsDown                                                Pipeline
	pPairs                                                                        Pipeline // gemv_w4a8_moe_pairs: a short pass's experts (goinfer #156)
	pairsLayers                                                                   int      // layers whose routed experts ran on pPairs, counted for the prefill test to show the path was taken
	pIdxScoresRow                                                                 Pipeline // qsa_idx_scores for a decoded row (goinfer #138)
	pIdxQuery, pIdxCompress, pIdxTail, pIdxScores, pTopK, pUnion, pAttn, pCombine Pipeline

	final qwen4HC
	invF  Buffer // f64 [idxHalf]

	hyper, norm, down, up, inj, mixed, sub Buffer
	pleEmb, pleKey, pleVal, pleQuery       Buffer
	pleGated, pleGNorm                     Buffer
	idxOut, qo, scores, sel                Buffer
	ent, emask, ecount, part               Buffer
	maxBlocks, maxSplits, entCap           int
	sms                                    int

	tok   int   // the token whose row was uploaded last
	ids   []int // the sequence's token ids by position, for the n-gram hashes
	ngram qwen4NgramState

	// An image turn's indexer keys rotate at their block's first row's m-RoPE triple (transformers keeps the group-start cos/sin):
	// blkRope holds the triples of the first blkN blocks (int32 [maxBlocks][3], blkHost its host copy), written by the passes
	// that ran with an m-RoPE table (qwen4RopeBlocks); a later block's first row is text at its position plus the turn's delta.
	blkRope Buffer
	blkHost []int32
	blkN    int

	// slots is every KV slot's sequence state (tok, ids, the block triples above, and each layer's keys, tail and ring), on a build
	// with two or more KV slots; bound names the one the fields above are. UseKVSlot switches them (bindQwen4Slot, qwen4_slots.go).
	slots     []qwen4Slot
	bound     int
	slotPlant qwen4SlotPlant // a test's fault in the switch; qwen4SlotPlantNone in production

	rows *qwen4RowKernels // the batched prefill's pipelines (qwen4_prefill.go); nil when they did not load

	// The routed experts of a decode row in one launch a stage (qwen4MoE): every slot's gate||up rows, GLU outputs (int8, a scale
	// each) and its scratch. expertLoop runs them one slot at a time instead, as before goinfer #136 (a test's comparison).
	eGU, eQ, eSc, eScr Buffer
	expertLoop         bool
	selTap             qwen4SelTap // a test's view of every block selection and routing (qwen4TapBlocks); nil in production
	// attnMMA gives the fast-class prefill attn_qsa_rows_mma (qwen4AttnModeFor); off unless a test sets it (SetQwen4AttnMMAForTest).
	attnMMA bool
	// graphs is the token under CUDA graphs (qwen4_graphs.go), captured at the build when GOINFER_CUDA_GRAPHS asked; nil otherwise.
	graphs *qwen4Graphs
	// side runs one branch of each sublayer beside the other (qwen4Beside, goinfer #150): the shared expert beside the routed ones, the
	// indexer beside the attention's projections, the DeltaNet's output gate beside its recurrence, and each mixer's inject gate.
	// Forked from r.stream at evFork, joined back at evJoin. On unless a test asks for one stream
	// (qwen4OneStream), and never under graphs.
	side           Queue
	evFork, evJoin gpu.Event
	sideOn         bool
}

// buildQwen4Params resolves a Qwen4-MoE model's geometry, or nil for any other model, and declines what this path does not run.
func buildQwen4Params(s *buildState) (*qwen4Params, error) {
	m := s.m
	bv := m.BackendView()
	w := bv.Weights()
	a := w.Arch
	if a.Qwen4 == nil {
		return nil, nil
	}
	q4, head := a.Qwen4, a.Qwen4Head
	dims := bv.Dims()
	H := dims.Hidden
	mo, isMoE := bv.MoE()
	switch {
	case head == nil || len(head.Layers) != dims.Layers:
		return nil, fmt.Errorf("cuda qwen4: the hyper-connection and indexer weights are not loaded")
	case a.Qwen35 == nil:
		return nil, fmt.Errorf("cuda qwen4: no Gated DeltaNet geometry")
	case !isMoE || mo.NumExperts <= 0 || mo.TopK <= 0:
		return nil, fmt.Errorf("cuda qwen4: the model has no MoE geometry")
	case m.ActQuantGroup() == 32:
		return nil, fmt.Errorf("cuda qwen4: per-32 activations are not built")
	case m.Quant() == "bf16":
		return nil, fmt.Errorf("cuda qwen4: a bf16 (W16A32) load is not built")
	case m.KVDeliveredFor("cuda") == mem.KVI8:
		return nil, fmt.Errorf("cuda qwen4: int8 KV is not built")
	case H%32 != 0:
		return nil, fmt.Errorf("cuda qwen4: hidden %d is not a multiple of 32", H)
	case q4.HCCount < 1 || q4.HCLowrank < 1:
		return nil, fmt.Errorf("cuda qwen4: hc_count %d, hc_lowrank %d", q4.HCCount, q4.HCLowrank)
	case q4.HCCount > qwen4MaxStreams:
		return nil, fmt.Errorf("cuda qwen4: hc_count %d; q4_hc_inject keeps at most %d streams' gates", q4.HCCount, qwen4MaxStreams)
	case q4.IndexerKVHeads != 1:
		return nil, fmt.Errorf("cuda qwen4: the indexer has %d key heads; qsa.cu takes one", q4.IndexerKVHeads)
	case q4.IndexerCompressRatio < 1 || q4.IndexerBudget < q4.IndexerCompressRatio:
		return nil, fmt.Errorf("cuda qwen4: indexer budget %d, compress ratio %d", q4.IndexerBudget, q4.IndexerCompressRatio)
	case q4.IndexerNHeads*q4.IndexerHeadDim > 1024:
		return nil, fmt.Errorf("cuda qwen4: the indexer's %dx%d query exceeds qsa_idx_query's 1024 threads", q4.IndexerNHeads, q4.IndexerHeadDim)
	case q4.NgramSize < 2 || q4.HeadsPerNgram < 1 || q4.PLEConvKernelSize < 1:
		return nil, fmt.Errorf("cuda qwen4: n-gram size %d, heads %d, conv %d", q4.NgramSize, q4.HeadsPerNgram, q4.PLEConvKernelSize)
	}
	for l := range dims.Layers {
		if a.IsLinearLayer(l) {
			continue
		}
		hd, nKV := bv.Layer(l).HeadDim(), bv.Layer(l).KVHeads()
		if hd%32 != 0 || hd > 256 || dims.Heads%nKV != 0 {
			return nil, fmt.Errorf("cuda qwen4: layer %d: QSA attention takes a head dim a multiple of 32 up to 256 (%d) and whole query groups (%d/%d)", l, hd, dims.Heads, nKV)
		}
	}
	var inv []float64
	for l := range dims.Layers {
		if !a.IsLinearLayer(l) {
			inv = a.RoPEInvFreq(l)
			break
		}
	}
	if 2*len(inv) > q4.IndexerHeadDim {
		return nil, fmt.Errorf("cuda qwen4: the rotation's %d pairs exceed the indexer head dim %d", len(inv), q4.IndexerHeadDim)
	}
	final, err := qwen4HCOf(&head.FinalMixer, q4.HCCount, q4.HCLowrank, H, false)
	if err != nil {
		return nil, fmt.Errorf("cuda qwen4: final mixer: %w", err)
	}
	return &qwen4Params{
		hc: q4.HCCount, lowrank: q4.HCLowrank,
		idxNH: q4.IndexerNHeads, idxHD: q4.IndexerHeadDim, idxHalf: len(inv),
		budget: q4.IndexerBudget, cr: q4.IndexerCompressRatio,
		ngram: q4.NgramSize, perNgram: q4.HeadsPerNgram,
		pleEmbed: q4.PLEEmbedDim, pleK: q4.PLEConvKernelSize,
		eos: q4.EOSTokenID, sigmoidGate: q4.OutputGateSigmoid,
		eps: float64(bv.NormEps()), invFreq: inv, final: final, mtp: s.headOf != nil,
	}, nil
}

// qwen4F32 is w's values as f32, row-major: its own slice when it holds f32, else each row widened.
func qwen4F32(w *linalg.WeightMat) []float32 {
	if f, ok := w.F32(); ok {
		return f
	}
	rows, cols := w.Rows(), w.Cols()
	out := make([]float32, rows*cols)
	for r := range rows {
		w.Row(r, out[r*cols:(r+1)*cols])
	}
	return out
}

// qwen4MatF32 is w widened to f32 after checking its shape.
func qwen4MatF32(name string, w *linalg.WeightMat, rows, cols int) ([]float32, error) {
	if w.Rows() != rows || w.Cols() != cols {
		return nil, fmt.Errorf("%s is %dx%d, want %dx%d", name, w.Rows(), w.Cols(), rows, cols)
	}
	return qwen4F32(w), nil
}

// qwen4HCOf plans one hyper-connection mixer; inject says whether it has the per-stream inject (every mixer but the final one).
func qwen4HCOf(g *archparts.Qwen4GatedResidualWeights, hc, lowrank, H int, inject bool) (hostQwen4HC, error) {
	var out hostQwen4HC
	var err error
	if len(g.HCNorm) != hc*H {
		return out, fmt.Errorf("hc norm has %d values, want %d", len(g.HCNorm), hc*H)
	}
	out.norm = g.HCNorm
	if out.down, err = qwen4HCMatOf("input mix down", &g.InputMixDown, lowrank, hc*H); err != nil {
		return out, err
	}
	if out.up, err = qwen4HCMatOf("input mix up", &g.InputMixUp, hc*H, lowrank); err != nil {
		return out, err
	}
	if !inject {
		return out, nil
	}
	out.inject, err = qwen4MatF32("block inject", &g.BlockInject, hc, hc*H)
	return out, err
}

// qwen4HCMatOf plans one hyper-connection mix matrix after checking its shape: int4 as the load holds it (qwen4HCInt4), else widened.
func qwen4HCMatOf(name string, w *linalg.WeightMat, rows, cols int) (hostQwen4Mat, error) {
	if !qwen4HCInt4(w) {
		f, err := qwen4MatF32(name, w, rows, cols)
		return hostQwen4Mat{f: f}, err
	}
	if w.Rows() != rows || w.Cols() != cols {
		return hostQwen4Mat{}, fmt.Errorf("%s is %dx%d, want %dx%d", name, w.Rows(), w.Cols(), rows, cols)
	}
	h, err := planWeight(w)
	if err != nil {
		return hostQwen4Mat{}, fmt.Errorf("%s: %w", name, err)
	}
	return hostQwen4Mat{q: h, int4: true}, nil
}

// qwen4Narrow is a weight the int4 GEMVs cannot read (a K that is not a multiple of 32) widened to f32, so planning quantizes it to
// int8 rows; any other weight is returned as it is.
func qwen4Narrow(w *linalg.WeightMat) *linalg.WeightMat {
	if w.Kind() != "int4" || w.Cols()%32 == 0 {
		return w
	}
	f := linalg.WrapF32(qwen4F32(w), w.Rows(), w.Cols())
	return &f
}

// planQwen4Layer plans layer l of a Qwen4-MoE model: the DeltaNet's or the gated attention's projections and tables, the routed
// and shared experts, and the layer's own hyper-connection, indexer and n-gram weights.
func (s *buildState) planQwen4Layer(l int, hl *hlayer, sharedStack func(ws ...*linalg.WeightMat) (hostW, error), sharedOne func(w *linalg.WeightMat) (hostW, error)) error {
	m, w, p := s.m, s.w, s.q4P
	bv := m.BackendView()
	H, nE := s.H, s.nE
	a := w.Arch
	ml := s.ml(l) // the model's layer: l is this range's local index
	ql := a.Qwen4Head.Layers[ml]
	lw := &w.Layers[ml]
	hq := &hostQwen4Layer{linear: a.IsLinearLayer(ml)}
	if (hl.mixer == decoder.MixerDeltaNet) != hq.linear {
		return decline(fmt.Errorf("layer %d: the program's mixer is %v and the layer is linear: %v", l, hl.mixer, hq.linear))
	}
	var err error
	if hq.attn, err = qwen4HCOf(&ql.AttnHC, p.hc, p.lowrank, H, true); err != nil {
		return decline(fmt.Errorf("layer %d attention mixer: %w", l, err))
	}
	if hq.mlp, err = qwen4HCOf(&ql.MLPHC, p.hc, p.lowrank, H, true); err != nil {
		return decline(fmt.Errorf("layer %d MLP mixer: %w", l, err))
	}
	var proj []projEnt
	if hq.linear {
		qkv, z, outP, inB, inA, cW, dtB, negA, nW := bv.Layer(ml).Qwen35DeltaWeights()
		if qkv == nil || len(cW) == 0 || len(dtB) == 0 || len(negA) == 0 || len(nW) == 0 {
			return decline(fmt.Errorf("layer %d: the DeltaNet weights are not loaded", l))
		}
		hl.dnConvW, hl.dnDtBias, hl.dnNegExpA, hl.dnNormW = cW, dtB, negA, nW
		hl.dnBetaScale = 1
		bWM, aWM := linalg.WrapF32(inB, len(dtB), H), linalg.WrapF32(inA, len(dtB), H)
		proj = []projEnt{{&hl.dnQKV, qkv}, {&hl.dnZ, z}, {&hl.dnOut, qwen4Narrow(outP)}, {&hl.dnB, &bWM}, {&hl.dnA, &aWM}}
	} else {
		qP, kP, vP, oP, qN, kN := bv.Layer(ml).Qwen35AttnWeights()
		ix := ql.Indexer
		if qP == nil || ix == nil {
			return decline(fmt.Errorf("layer %d: the QSA attention or indexer weights are not loaded", l))
		}
		hd := bv.Layer(ml).HeadDim()
		if len(qN) != hd || len(kN) != hd || len(ix.QLayerNorm) != p.idxHD || len(ix.KLayerNorm) != p.idxHD {
			return decline(fmt.Errorf("layer %d: QK-norm widths %d/%d and indexer norm widths %d/%d", l, len(qN), len(kN), len(ix.QLayerNorm), len(ix.KLayerNorm)))
		}
		hl.qNorm, hl.kNorm, hl.qGate = qN, kN, true
		hl.invFreq = bv.Layer(ml).RopeInvFreq()
		if hq.idxQK, err = qwen4MatF32("index_qk_proj", &ix.IndexQKProj, (p.idxNH+1)*p.idxHD, H); err != nil {
			return decline(fmt.Errorf("layer %d: %w", l, err))
		}
		hq.idxQN, hq.idxKN = ix.QLayerNorm, ix.KLayerNorm
		proj = []projEnt{{&hl.q, qP}, {&hl.k, kP}, {&hl.v, vP}, {&hl.o, qwen4Narrow(oP)}}
	}
	for _, pe := range proj {
		if *pe.dst, err = s.planProj(pe.src); err != nil {
			return decline(fmt.Errorf("layer %d: %w", l, err))
		}
	}
	if pw := ql.PLE; pw != nil {
		hp := &hostQwen4PLE{normKey: pw.NormKey, normQuery: pw.NormQuery, normConv: pw.NormConv, conv: pw.Conv1D}
		if hp.key, err = qwen4MatF32("ple key_proj", &pw.KeyProj, p.hc*H, p.pleEmbed); err == nil {
			hp.val, err = qwen4MatF32("ple value_proj", &pw.ValueProj, H, p.pleEmbed)
		}
		if err == nil && (len(hp.normKey) != p.hc*H || len(hp.normQuery) != p.hc*H || len(hp.normConv) != p.hc*H || len(hp.conv) != p.hc*H*p.pleK) {
			err = fmt.Errorf("ple norms %d/%d/%d and conv %d", len(hp.normKey), len(hp.normQuery), len(hp.normConv), len(hp.conv))
		}
		if err == nil && pw.HeadDim*(p.ngram-1)*p.perNgram != p.pleEmbed {
			err = fmt.Errorf("ple head dim %d x %d heads is not the embed width %d", pw.HeadDim, (p.ngram-1)*p.perNgram, p.pleEmbed)
		}
		if err != nil {
			return decline(fmt.Errorf("layer %d: %w", l, err))
		}
		hq.ple = hp
	}
	if err := s.planQwen4MoE(l, hl, hq, lw, sharedStack, sharedOne); err != nil {
		return err
	}
	if len(lw.Experts) != nE {
		return decline(fmt.Errorf("layer %d: %d experts, want %d", l, len(lw.Experts), nE))
	}
	hl.q4 = hq
	return nil
}

// planQwen4MoE plans layer l's router (f32), routed experts (int4, a narrow down projection as planInk2NarrowWeight admits it)
// and sigmoid-gated shared expert. The routed stacks are planned, never packed here: the upload streams them (streamStack, or the
// expert cache's pinned copy), so the build holds no packed copy of a range's experts beside the model's own.
func (s *buildState) planQwen4MoE(l int, hl *hlayer, hq *hostQwen4Layer, lw *darch.LayerWeights, sharedStack func(ws ...*linalg.WeightMat) (hostW, error), sharedOne func(w *linalg.WeightMat) (hostW, error)) error {
	H, nE, moeInter, sharedInter := s.H, s.nE, s.moeInter, s.sharedInter
	var err error
	if hl.router, err = qwen4MatF32("router", &lw.Router, nE, H); err != nil {
		return decline(fmt.Errorf("layer %d: %w", l, err))
	}
	hl.routerBs = make([]float32, nE)
	gu := make([]*linalg.WeightMat, 0, 2*nE)
	dn := make([]*linalg.WeightMat, 0, nE)
	for e := range lw.Experts {
		ex := &lw.Experts[e]
		gu = append(gu, &ex.Gate, &ex.Up)
		dn = append(dn, &ex.Down)
	}
	if hl.expGU, err = planInk2ExpertStack(gu, true, nE); err == nil {
		hl.expDown, err = planInk2ExpertStack(dn, true, nE)
	}
	if err != nil {
		return decline(fmt.Errorf("layer %d experts: %w", l, err))
	}
	if hl.expGU.kind != "int4" || hl.expDown.kind != "int4" || hl.expGU.N != nE*2*moeInter || hl.expDown.N != nE*H {
		return decline(fmt.Errorf("layer %d: experts %q/%q of %d/%d rows; the resident MoE GEMVs take int4 stacks of %d/%d (load with Quant: \"int4\")",
			l, hl.expGU.kind, hl.expDown.kind, hl.expGU.N, hl.expDown.N, nE*2*moeInter, nE*H))
	}
	hl.isMoE = true
	if sharedInter == 0 {
		return nil
	}
	se := &lw.SharedExpert
	if se.Gate.Rows() != sharedInter || se.Down.Cols() != sharedInter {
		return decline(fmt.Errorf("layer %d: shared expert gate %dx%d, down %dx%d, want width %d", l, se.Gate.Rows(), se.Gate.Cols(), se.Down.Rows(), se.Down.Cols(), sharedInter))
	}
	if hl.shGU, err = sharedStack(&se.Gate, &se.Up); err == nil {
		hl.shDown, err = sharedOne(qwen4Narrow(&se.Down))
	}
	if err != nil {
		return decline(fmt.Errorf("layer %d shared expert: %w", l, err))
	}
	if hq.shGate, err = qwen4MatF32("shared expert gate", &lw.SharedGate, 1, H); err != nil {
		return decline(fmt.Errorf("layer %d: %w", l, err))
	}
	hl.hasShared = true
	return nil
}

// loadQwen4Kernels compiles qwen4.ptx and qsa.ptx (or qsa_kv16.ptx), binds router_f32's gemv_f32_f32, and uploads the rotation's
// double table. The scratch is allocated by allocQwen4Scratch once the context is final.
func (r *cudaResident) loadQwen4Kernels(p *qwen4Params) error {
	defer r.onLine(mem.LineScratch)()
	q := &qwen4Resident{p: p}
	mod, err := r.dev.CompileLibrary(qwen4PTX)
	if err != nil {
		return fmt.Errorf("cuda: JIT qwen4.ptx: %w", err)
	}
	qmod, err := r.compileKV(r.kvPTX(qsaPTX, qsaKV16PTX))
	if err != nil {
		return fmt.Errorf("cuda: JIT qsa.ptx: %w", err)
	}
	wmod, err := r.dev.CompileLibrary(gemvW4F32PTX)
	if err != nil {
		return fmt.Errorf("cuda: JIT gemv_w4f32.ptx for qwen4: %w", err)
	}
	emod, err := r.dev.CompileLibrary(moeRowsPTX)
	if err != nil {
		return fmt.Errorf("cuda: JIT moe_rows.ptx for qwen4: %w", err)
	}
	for _, f := range []struct {
		dst  *Pipeline
		mod  Library
		name string
	}{
		{&q.pRep, mod, "q4_rep"}, {&q.pGroupNorm, mod, "q4_group_norm"}, {&q.pDownAct, mod, "q4_hc_down_act"}, {&q.pMix, mod, "q4_hc_mix"},
		{&q.pInject, mod, "q4_hc_inject"}, {&q.pGNormSig, mod, "q4_gnorm_sig"}, {&q.pPLEGate, mod, "q4_ple_gate"},
		{&q.pPLEConv, mod, "q4_ple_conv"}, {&q.pDequantW4, mod, "q4_dequant_w4"},
		{&q.pW4F32, wmod, "gemv_w4f32"}, {&q.pW4F32Rows, wmod, "gemv_w4f32_rows"},
		{&q.pSlotsGU, emod, "gemv_w4a8_moe_slots"}, {&q.pGluRows, emod, "glu_quant_rows"}, {&q.pSlotsDown, emod, "gemv_w4a8_moe_wacc_slots"},
		{&q.pPairs, emod, "gemv_w4a8_moe_pairs"},
		{&q.pIdxQuery, qmod, "qsa_idx_query"}, {&q.pIdxCompress, qmod, "qsa_idx_compress"}, {&q.pIdxTail, qmod, "qsa_idx_tail"},
		{&q.pIdxScores, qmod, "qsa_idx_scores"}, {&q.pIdxScoresRow, qmod, "qsa_idx_scores_row"}, {&q.pTopK, qmod, "qsa_topk"},
		{&q.pUnion, qmod, "qsa_union"},
		{&q.pAttn, qmod, "attn_qsa_rows"}, {&q.pCombine, qmod, "attn_qsa_combine"},
	} {
		if *f.dst, err = r.dev.NewComputePipeline(f.mod, f.name); err != nil {
			return fmt.Errorf("cuda: qwen4 kernel %q: %w", f.name, err)
		}
	}
	if r.fRouterF32 == (Pipeline{}) {
		rmod, re := r.dev.CompileLibrary(routerF32PTX)
		if re != nil {
			return fmt.Errorf("cuda: JIT router_f32.ptx for qwen4: %w", re)
		}
		if r.fRouterF32, err = r.dev.NewComputePipeline(rmod, "gemv_f32_f32"); err != nil {
			return fmt.Errorf("cuda: qwen4 gemv_f32_f32: %w", err)
		}
	}
	q.rows = r.loadQwen4RowKernels(qmod)
	q.invF = wbuf[float64](r, len(p.invFreq))
	r.recordUpload(gpu.Upload(q.invF, p.invFreq))
	q.sms = max(r.dev.SMCount(), 1)
	r.q4 = q
	return nil
}

// uploadQwen4Layer uploads layer l's planned weights into L: the DeltaNet's (with its window and state) or the gated attention's,
// the MoE's, and the layer's Qwen4-MoE ones.
func (s *buildState) uploadQwen4Layer(r *cudaResident, l int, h *hlayer, L *cudaLayer) error {
	hq, p := h.q4, s.q4P
	ql := &qwen4Layer{linear: hq.linear}
	ql.attn, ql.mlp = r.upQwen4HC(hq.attn), r.upQwen4HC(hq.mlp)
	if hq.linear {
		L.dnQKV, L.dnZ, L.dnOut = r.upW(h.dnQKV), r.upW(h.dnZ), r.upW(h.dnOut)
		L.dnB, L.dnA = r.upW(h.dnB), r.upW(h.dnA)
		L.dnConvW, L.dnDtBias = r.up32(h.dnConvW), r.up32(h.dnDtBias)
		L.dnNegExpA, L.dnNormW = r.up32(h.dnNegExpA), r.up32(h.dnNormW)
		L.dnBetaScale, L.dnGNormEps = h.dnBetaScale, r.eps
		L.dnWin = r.upOn(mem.LineState, make([]float32, r.recFloats[l].win))
		L.dnState = r.upOn(mem.LineState, make([]float32, r.recFloats[l].state))
	} else {
		L.q, L.k, L.o = r.upW(h.q), r.upW(h.k), r.upW(h.o)
		L.invF = r.up32(h.invFreq)
		L.mscale, L.qGate = 1, true
		L.qNorm, L.kNorm = r.up32(h.qNorm), r.up32(h.kNorm)
		ql.idxQK, ql.idxQN, ql.idxKN = r.up32(hq.idxQK), r.up32(hq.idxQN), r.up32(hq.idxKN)
		ql.tailFloats = p.cr * p.idxHD
		ql.cr, ql.idxHD = p.cr, p.idxHD
		ql.tail = r.upOn(mem.LineState, make([]float32, ql.tailFloats))
	}
	if hp := hq.ple; hp != nil {
		ql.ple = &qwen4PLE{
			key: r.up32(hp.key), val: r.up32(hp.val),
			normKey: r.up32(hp.normKey), normQuery: r.up32(hp.normQuery), normConv: r.up32(hp.normConv),
			conv: r.up32(hp.conv), w: s.w.Arch.Qwen4Head.Layers[s.ml(l)].PLE,
		}
		ql.ple.ringFloats = (p.pleK - 1) * p.ngram * p.hc * s.H
		ql.ple.host = make([]float32, p.pleEmbed)
		ql.ple.spans = qwen4ShardBytes(ql.ple.w)
		ql.ple.ring = r.upOn(mem.LineState, make([]float32, max(ql.ple.ringFloats, 1)))
	}
	L.isMoE = true
	L.routerW, L.routerB = r.up32(h.router), r.up32(h.routerBs)
	L.expGU, L.expDown = r.upExperts(h.expGU), r.upExperts(h.expDown)
	if h.hasShared {
		L.hasShared = true
		L.shGU, L.shDown = r.upW(h.shGU), r.upW(h.shDown)
		ql.shGate = r.up32(hq.shGate)
	}
	L.q4 = ql
	return nil
}

// uploadQwen4Final uploads the final mixer on the build that holds the LM head; an earlier split range has none (qwen4Final).
func (s *buildState) uploadQwen4Final(r *cudaResident) {
	if s.part.holdsHead(s.m.BackendView().Dims().Layers) {
		r.q4.final = r.upQwen4HC(s.q4P.final)
	}
}

// upQwen4HC uploads one hyper-connection mixer.
func (r *cudaResident) upQwen4HC(h hostQwen4HC) qwen4HC {
	out := qwen4HC{norm: r.up32(h.norm), down: r.upQwen4Mat(h.down), up: r.upQwen4Mat(h.up)}
	if len(h.inject) > 0 {
		out.inject, out.hasInject = r.up32(h.inject), true
	}
	return out
}

// upQwen4Mat uploads one hyper-connection mix matrix as it was planned.
func (r *cudaResident) upQwen4Mat(h hostQwen4Mat) qwen4Mat {
	if h.int4 {
		return qwen4Mat{q: r.upW(h.q)}
	}
	return qwen4Mat{f: r.up32(h.f)}
}

// allocQwen4Scratch allocates the hyper-connection state, the per-token scratch and every QSA layer's compressed-key cache, sized to
// the context the KV pools were given.
func (r *cudaResident) allocQwen4Scratch() error {
	q := r.q4
	if q == nil {
		return nil
	}
	p, H := q.p, r.hidden
	defer r.onLine(mem.LineScratch)()
	hcH := p.hc * H
	q.hyper, q.norm, q.up = r.af(hcH), r.af(hcH), r.af(hcH)
	q.down, q.inj, q.mixed, q.sub = r.af(p.lowrank), r.af(p.hc), r.af(H), r.af(H)
	q.pleEmb, q.pleVal = r.af(max(p.pleEmbed, 1)), r.af(H)
	q.pleKey, q.pleQuery, q.pleGated, q.pleGNorm = r.af(hcH), r.af(hcH), r.af(hcH), r.af(hcH)
	if k, inter := r.topK, r.moeInter; k > 0 && inter > 0 {
		q.eGU, q.eQ, q.eSc, q.eScr = r.af(k*2*inter), r.ai(k*inter/4), r.af(k), r.af(k*inter)
	}
	q.idxOut, q.qo = r.af((p.idxNH+1)*p.idxHD), r.af(p.idxNH*p.idxHD)
	q.maxBlocks = r.ctxCap/p.cr + 1 // kvChargedBytes prices each QSA layer's keys at this
	q.scores, q.sel = r.af(q.maxBlocks), r.au32(launchgeom.QSASelWords(q.maxBlocks))
	q.entCap = p.budget/p.cr + 1
	q.ent, q.emask, q.ecount = r.ai(q.entCap), r.au32(q.entCap), r.ai(1)
	q.blkRope, q.blkHost = r.ai(3*q.maxBlocks), make([]int32, 3*q.maxBlocks)
	maxQ, maxHd := 0, 0
	for l := range r.layers {
		if Ly := &r.layers[l]; Ly.q4 != nil && !Ly.q4.linear {
			maxQ, maxHd = max(maxQ, Ly.qDim), max(maxHd, Ly.hd)
		}
	}
	if e := r.qwen4SideStream(); e != nil {
		return e
	}
	q.maxSplits = launchgeom.QSAMaxSplits
	// A split range may hold no QSA layer; its partials buffer still takes one float.
	q.part = r.af(max(max(q.maxSplits, 2)*(maxQ+2*maxQ/max(maxHd, 1)), 1))
	defer r.onLine(mem.LineKV)() // the compressed keys grow with the context, as the plan's "qsa-keys" row does (program.Buffers)
	for l := range r.layers {
		if ql := r.layers[l].q4; ql != nil && !ql.linear {
			ql.keyBlocks = q.maxBlocks
			ql.keys = r.af(q.maxBlocks * p.idxHD)
		}
	}
	r.allocQwen4Slots()
	return nil
}

// resetQwen4State zeroes what a new sequence must not read: the hyper-connection state, every n-gram conv ring and QSA tail, and
// the host's token history. The DeltaNet state is resetState's.
func (r *cudaResident) resetQwen4State() error {
	q := r.q4
	if q == nil {
		return nil
	}
	q.ids = q.ids[:0]
	q.blkN = 0
	zero := zeroFloats()
	for l := range r.layers {
		ql := r.layers[l].q4
		if ql == nil {
			continue
		}
		if ql.tail != (Buffer{}) {
			if e := gpu.Upload(ql.tail, zero(ql.tailFloats)); e != nil {
				return e
			}
		}
		if ql.ple != nil && ql.ple.ringFloats > 0 {
			if e := gpu.Upload(ql.ple.ring, zero(ql.ple.ringFloats)); e != nil {
				return e
			}
		}
	}
	return nil
}

// checkQwen4Walk holds a Qwen4-MoE layer's single operation to what its upload holds.
func (r *cudaResident) checkQwen4Walk(Ly *cudaLayer, ops []program.Op) error {
	if Ly.q4 == nil || r.q4 == nil {
		return fmt.Errorf("layer holds no Qwen4-MoE weights")
	}
	if len(ops) != 1 || ops[0].Kind != program.OpQwen4 {
		return fmt.Errorf("layer has %d operations, want 1 opQwen4", len(ops))
	}
	if linear := ops[0].Attn.Window < 0; linear != Ly.q4.linear {
		return fmt.Errorf("the operation's layer is linear: %v, and the upload's: %v", linear, Ly.q4.linear)
	}
	return nil
}

// qwen4NgramRows gathers the n-gram block's embedding rows for the token at pos into dst: each head's row of the table
// (qwen4NgramRowIDs). With spans (qwen4ShardBytes of a mapped table) it asks the kernel for all of the rows before it reads the first,
// so the ones not in memory are read from disk together and not one page fault after another.
func qwen4NgramRows(dst []float32, ids []int, pos int, p *qwen4Params, w *archparts.Qwen4PLEWeights, spans [][]byte) error {
	var buf [64]int64
	rows, err := qwen4NgramRowIDs(buf[:0], ids, pos, p, w)
	if err != nil {
		return err
	}
	if len(spans) > 0 {
		pg := os.Getpagesize()
		for _, row := range rows {
			qwen4WillNeed(spans, w, row, pg)
		}
	}
	hd := w.HeadDim
	for hi, row := range rows {
		if e := qwen4TableRow(dst[hi*hd:(hi+1)*hd], w, row); e != nil {
			return e
		}
	}
	return nil
}

// qwen4TableRow reads row of the n-gram table into dst, from the load's in-memory table or its mapped shards.
func qwen4TableRow(dst []float32, w *archparts.Qwen4PLEWeights, row int64) error {
	hd := w.HeadDim
	if len(w.NgramTable) > 0 {
		if off := int(row) * hd; row >= 0 && off+hd <= len(w.NgramTable) {
			copy(dst, w.NgramTable[off:off+hd])
			return nil
		}
		return fmt.Errorf("cuda qwen4: n-gram row %d outside the table", row)
	}
	for i := range w.DiskShards {
		sh := &w.DiskShards[i]
		if row >= sh.RowStart && row < sh.RowStart+sh.Rows {
			v, err := sh.Tensor.SubF32(int(row-sh.RowStart)*hd, hd)
			if err != nil {
				return fmt.Errorf("cuda qwen4: n-gram shard row %d: %w", row, err)
			}
			copy(dst, v)
			return nil
		}
	}
	return fmt.Errorf("cuda qwen4: n-gram row %d in no shard", row)
}

// qwen4InvSqrt is 1/sqrt(n) as f32.
func qwen4InvSqrt(n int) float32 { return float32(1 / math.Sqrt(float64(n))) }

// takeID strips the token id a Qwen4-MoE embedding row carries after its H floats (darch.Architecture.ResidentIDFloats) and keeps it
// for the n-gram block; a row without one leaves no id, which qwen4Visit refuses. Any other model's row (q nil) is returned as it is.
func (q *qwen4Resident) takeID(emb []float32, H int) []float32 {
	if q == nil {
		return emb
	}
	if len(emb) != H+1 {
		q.tok = -1
		return emb
	}
	q.tok = int(emb[H])
	return emb[:H]
}

// resetFamilyState zeroes the per-sequence state of the families whose layers keep more than a window and a state: Qwen4-MoE's and
// Inkling 2's.
func (r *cudaResident) resetFamilyState() error {
	if e := r.resetQwen4State(); e != nil {
		return e
	}
	return r.resetInkling2State()
}

// familyHead is the LM head for the row in r.x, after the step a family takes before it (Inkling 2's output depth mix, Qwen4-MoE's
// final mixer).
func (r *cudaResident) familyHead() error {
	if e := r.inkling2Final(); e != nil {
		return e
	}
	if e := r.qwen4Final(); e != nil {
		return e
	}
	return r.headLogits()
}

// qwen4Visit runs local layer l of a Qwen4-MoE model at pos, rotating at ropePos (pos but past an image, where ForwardMRoPE
// gives the text row's m-RoPE position): the CPU forward's RunLayer (internal/runtime/qwen4) on the hyper-connection state
// q.hyper, which the model's first layer fills from the embedding row in r.x and a later split range takes from the range before
// (uploadEmb). Every range keeps the token history, so the one holding an n-gram block hashes it. The layer runs as its steps
// (qwen4Steps), the same list CUDA graphs capture the static ones of (qwen4_graphs.go).
func (r *cudaResident) qwen4Visit(Ly *cudaLayer, l, pos, ropePos int) error {
	ql := Ly.q4
	if ql.steps == nil {
		ql.steps = r.qwen4Steps(Ly, l)
	}
	for _, st := range ql.steps {
		if e := st.run(pos, ropePos); e != nil {
			return e
		}
	}
	return nil
}

// qwen4History records the token at pos in the host's history, which the n-gram block hashes: layer 0's first step on every range.
func (r *cudaResident) qwen4History(pos int) error {
	q := r.q4
	if q.tok < 0 {
		return fmt.Errorf("cuda qwen4: the embedding row carries no token id")
	}
	if pos > len(q.ids) {
		return fmt.Errorf("cuda qwen4: position %d after a history of %d tokens", pos, len(q.ids))
	}
	q.ids = append(q.ids[:pos], q.tok)
	return nil
}

// qwen4StreamsIn reports whether this build's first layer takes the four streams rather than an embedding row: a later layer-split
// range, which takes the range before's (uploadStreams), or an MTP head's block, whose step projects them (cudaQwen4MTP).
func (r *cudaResident) qwen4StreamsIn() bool { return r.part.lo > 0 || r.q4.p.mtp }

// qwen4Replicate fills the four streams from the embedding row in r.x: the model's first layer, on the range that holds it.
func (r *cudaResident) qwen4Replicate() error {
	q, H := r.q4, r.hidden
	return r.launch(q.pRep, g1cfg(q.p.hc*H, 256), Arg(r.x), Arg(q.hyper), gpu.ArgValue(int32(H)), gpu.ArgValue(int32(q.p.hc)))
}

// qwen4Final mixes the four streams into r.x through the final mixer, the LM head's input (Qwen4-MoE has no final norm).
func (r *cudaResident) qwen4Final() error {
	if r.q4 == nil {
		return nil
	}
	if r.q4.final.norm == (Buffer{}) {
		return fmt.Errorf("cuda qwen4: layer split range %d-%d holds no final mixer; the last range runs it", r.part.lo, r.part.hi-1)
	}
	return r.qwen4Mix(&r.q4.final, r.x)
}

// handoffFloats is the row a Qwen4-MoE split range hands the next: the four streams, then the token id the n-gram history
// needs.
func (q *qwen4Resident) handoffFloats(H int) int { return q.p.hc*H + 1 }

// downloadHandoff reads this range's streams and token id into out (handoffFloats long), after the token's launches.
func (r *cudaResident) downloadHandoff(out []float32) error {
	q := r.q4
	n := q.p.hc * r.hidden
	if e := gpu.Download(q.hyper, out[:n]); e != nil {
		return e
	}
	out[n] = float32(q.tok)
	return nil
}

// uploadStreams writes the row the range before handed on (downloadHandoff's) into q.hyper on r.stream and keeps its token id. A row
// of another width is refused before any copy.
func (r *cudaResident) uploadStreams(row []float32) error {
	q := r.q4
	n := q.p.hc * r.hidden
	if len(row) != n+1 {
		q.tok = -1
		return fmt.Errorf("cuda qwen4: split range %d-%d takes the streams and the token id (%d floats), got %d", r.part.lo, r.part.hi-1, n+1, len(row))
	}
	q.tok = int(row[n])
	return gpu.UploadPageableAsync(r.stream, q.hyper, row[:n])
}

// qwen4ElemBlock is the block size of the mixer's per-element kernels in decode (q4_hc_down_act over lowrank values, q4_hc_mix over
// H). Each element takes double-precision sigmoids, and FP64 is a small fraction of FP32 on consumer cards, so the work wants every SM:
// at 256 a block the 35B's mix ran on 8 blocks (5.9 us), at 64 on 32 (2.9 us). Each thread computes one element as before, so the
// output bits do not depend on it.
const qwen4ElemBlock = 64

// qwen4MaxStreams is q4_hc_inject's Q4_MAX_STREAMS (qwen4.cu): the most streams whose gates one block keeps in shared memory.
const qwen4MaxStreams = 32

// qwen4Mix is a hyper-connection mixer's read of the streams (applyGatedResidual up to the sublayer): the per-stream norm into q.norm
// and the low-rank mix into dst. A mixer that injects also needs its inject logits (qwen4InjectGate) before qwen4Inject.
func (r *cudaResident) qwen4Mix(hc *qwen4HC, dst Buffer) error {
	q := r.q4
	p, H := q.p, r.hidden
	hcH := p.hc * H
	invHC := float32(1 / float64(p.hc))
	if e := r.launch(q.pGroupNorm, LaunchConfig{GridX: uint32(p.hc), GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1, SharedMemBytes: 256 * 8},
		Arg(q.hyper), Arg(hc.norm), Arg(q.norm), gpu.ArgValue(int32(H)), gpu.ArgValue(p.eps)); e != nil {
		return e
	}
	if e := r.qwen4MatGemv(hc.down, q.norm, p.lowrank, hcH, q.down); e != nil {
		return e
	}
	if e := r.launch(q.pDownAct, g1cfg(p.lowrank, qwen4ElemBlock), Arg(q.down), gpu.ArgValue(int32(p.lowrank)), gpu.ArgValue(invHC)); e != nil {
		return e
	}
	if e := r.qwen4MatGemv(hc.up, q.down, hcH, p.lowrank, q.up); e != nil {
		return e
	}
	return r.launch(q.pMix, g1cfg(H, qwen4ElemBlock), Arg(q.up), Arg(q.norm), Arg(dst), gpu.ArgValue(int32(H)), gpu.ArgValue(int32(p.hc)), gpu.ArgValue(invHC))
}

// qwen4InjectGate is the per-stream inject logits of the mixer that ran last, from q.norm into q.inj. Only the sublayer's closing
// qwen4Inject reads them, and nothing writes q.norm before the next mixer, so with the side stream on it runs there, beside the sublayer.
func (r *cudaResident) qwen4InjectGate(hc *qwen4HC) error {
	if !hc.hasInject {
		return nil
	}
	q := r.q4
	return r.qwen4Gemv(hc.inject, q.norm, q.p.hc, q.p.hc*r.hidden, q.inj)
}

// qwen4MixIn is a sublayer's mixer into q.mixed, with its inject gate unless the sublayer runs that on the side stream.
func (r *cudaResident) qwen4MixIn(hc *qwen4HC) error {
	if e := r.qwen4Mix(hc, r.q4.mixed); e != nil {
		return e
	}
	if r.qwen4SideOn() {
		return nil
	}
	return r.qwen4InjectGate(hc)
}

// qwen4MatGemv is dst[N] = m[N,K]·a[K] for a hyper-connection mix matrix: gemv_f32_f32 (qwen4Gemv) over an f32 one, gemv_w4f32 over an
// int4 one (gemvF's launch, no bias; the exact prefill class's gemv_w4f32_rows sums each row as it does).
func (r *cudaResident) qwen4MatGemv(m qwen4Mat, a Buffer, N, K int, dst Buffer) error {
	if !m.int4() {
		return r.qwen4Gemv(m.f, a, N, K, dst)
	}
	return r.launch(r.q4.pW4F32, LaunchConfig{GridX: uint32((N + 7) / 8), GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
		Arg(m.q.W), Arg(a), Arg(m.q.ws16), ArgNull(), gpu.ArgValue(int32(N)), gpu.ArgValue(int32(K/8)), gpu.ArgValue(int32(K/32)), Arg(dst),
		gpu.ArgValue(int32(0)))
}

// qwen4MatF32 is an f32 view of a hyper-connection mix matrix for the fast prefill class's GEMMs: an f32 one as it is, an int4 one
// widened into dst (q4_dequant_w4, N*K floats) first.
func (r *cudaResident) qwen4MatF32(m qwen4Mat, dst Buffer) (Buffer, error) {
	if !m.int4() {
		return m.f, nil
	}
	n := m.q.N * m.q.K
	if dst == (Buffer{}) {
		return Buffer{}, fmt.Errorf("cuda qwen4: an int4 hyper-connection matrix and no scratch to widen it into")
	}
	return dst, r.launch(r.q4.pDequantW4, g1cfg(n, 256), Arg(m.q.W), Arg(m.q.ws16), gpu.ArgValue(int32(m.q.N)), gpu.ArgValue(int32(m.q.K)),
		Arg(dst))
}

// qwen4Inject adds the sublayer's output q.sub into every stream, scaled by that stream's inject gate.
func (r *cudaResident) qwen4Inject() error {
	q := r.q4
	p, H := q.p, r.hidden
	return r.launch(q.pInject, g1cfg(p.hc*H, 256), Arg(q.hyper), Arg(q.sub), Arg(q.inj), gpu.ArgValue(int32(H)), gpu.ArgValue(int32(p.hc)),
		gpu.ArgValue(float32(1/float64(p.hc))))
}

// qwen4Gemv is dst[N] = W[N,K]·a[K], all f32 (gemv_f32_f32).
func (r *cudaResident) qwen4Gemv(w, a Buffer, N, K int, dst Buffer) error {
	return r.launch(r.fRouterF32, LaunchConfig{GridX: uint32(N), GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1, SharedMemBytes: 256 * 4},
		Arg(w), Arg(a), gpu.ArgValue(int32(N)), gpu.ArgValue(int32(K)), Arg(dst))
}

// qwen4Quant quantizes n floats of src into the int8 activation (dq, dsc) the projections read.
func (r *cudaResident) qwen4Quant(src Buffer, n int, dq, dsc Buffer) error {
	return r.launch(r.fQ, r.actCfg(256, 256*4, n), Arg(src), gpu.ArgValue(int32(n)), Arg(dq), Arg(dsc))
}

// qwen4DeltaNet is a linear layer's Gated DeltaNet on the mixed input q.mixed, its output projected into q.sub. The output norm is gated
// by sigmoid(z) (output_gate_type "sigmoid") or silu(z). With the side stream on, z and the mixer's inject gate run there beside the
// recurrence: z reads the quantized input alone and the output norm is its first reader. They fork after the qkv projection, which
// reads as fast as the memory goes, so a second weight read beside it would only take turns with it.
func (r *cudaResident) qwen4DeltaNet(Ly *cudaLayer) error {
	q, dp := r.q4, r.dnet
	nullBias := ArgNull()
	if e := r.qwen4Quant(q.mixed, r.hidden, r.aq, r.aSc); e != nil {
		return e
	}
	if e := r.doG(Ly.dnQKV, r.aq, r.aSc, nullBias, r.dnMixed, 0); e != nil {
		return e
	}
	z := func() error { return r.doG(Ly.dnZ, r.aq, r.aSc, nullBias, r.dnZOut, 0) }
	side := r.qwen4SideOn()
	if side {
		if e := r.qwen4Beside(z, func() error { return r.qwen4InjectGate(&Ly.q4.attn) }); e != nil {
			return e
		}
	}
	if e := r.doG(Ly.dnB, r.aq, r.aSc, nullBias, r.dnBt, 0); e != nil {
		return e
	}
	if e := r.doG(Ly.dnA, r.aq, r.aSc, nullBias, r.dnAt, 0); e != nil {
		return e
	}
	if !side {
		if e := z(); e != nil {
			return e
		}
	}
	if e := r.deltaNetRecur(Ly); e != nil {
		return e
	}
	if side {
		if e := r.qwen4Join(); e != nil {
			return e
		}
	}
	gn, sh := r.dnGNorm, uint32(128*4)
	if q.p.sigmoidGate {
		gn, sh = q.pGNormSig, 128*8
	}
	if e := r.launch(gn, LaunchConfig{GridX: uint32(dp.nv), GridY: 1, GridZ: 1, BlockX: 128, BlockY: 1, BlockZ: 1, SharedMemBytes: sh},
		Arg(r.dnCore), Arg(r.dnZOut), Arg(Ly.dnNormW), Arg(r.dnGated),
		gpu.ArgValue(int32(dp.nv)), gpu.ArgValue(int32(dp.hv)), gpu.ArgValue(Ly.dnGNormEps)); e != nil {
		return e
	}
	if e := r.qwen4Quant(r.dnGated, dp.valueDim, r.dnGq, r.dnGSc); e != nil {
		return e
	}
	return r.doG(Ly.dnOut, r.dnGq, r.dnGSc, nullBias, q.sub, 0)
}

// A QSA layer's gated attention on q.mixed, its output projected into q.sub, runs in three steps: q (with its interleaved gate), k and v,
// the per-head (1+w) norms and the indexer's query projection (qwen4QSAIn); the partial rotation and the cache store, the indexer (its
// query, the block's compressed key or the tail's raw one, the block scores and the top budget/cr blocks) and the sparse attention over
// the chosen blocks and the tail (qwen4QSACore); the gate and the output projection (qwen4QSAOut). At or under the budget every block is
// chosen, which is the dense attention. Only the core binds the position; CUDA graphs capture the other two. With the side stream on,
// qwen4QSABeside runs the first two steps as two branches instead.

// qwen4QSAIn is a QSA layer's projections from q.mixed: the attention's (qwen4QSAProj), then the indexer's query and key projection
// (which reads q.mixed alone, so it runs before the rotation and store, whose buffers it does not touch).
func (r *cudaResident) qwen4QSAIn(Ly *cudaLayer) error {
	if e := r.qwen4QSAProj(Ly); e != nil {
		return e
	}
	return r.qwen4IdxProj(Ly)
}

// qwen4IdxProj is the indexer's query and key projection of q.mixed into q.idxOut.
func (r *cudaResident) qwen4IdxProj(Ly *cudaLayer) error {
	q, p := r.q4, r.q4.p
	return r.qwen4Gemv(Ly.q4.idxQK, q.mixed, (p.idxNH+1)*p.idxHD, r.hidden, q.idxOut)
}

// qwen4QSABeside is qwen4QSAIn and qwen4QSACore with the side stream on: the whole indexer (its projection, query, keys, scores and
// block choice) and the mixer's inject gate there, beside the attention's projections, rotation and cache store. Both branches read
// q.mixed and write nothing the other touches; the attention over the chosen blocks is the first to need both, after the join.
func (r *cudaResident) qwen4QSABeside(Ly *cudaLayer, l, pos, ropePos int) error {
	if e := r.qwen4Beside(
		func() error { return r.qwen4IdxProj(Ly) },
		func() error { return r.qwen4Indexer(Ly, pos, ropePos) },
		func() error { return r.qwen4InjectGate(&Ly.q4.attn) },
	); e != nil {
		return e
	}
	if e := r.qwen4QSAProj(Ly); e != nil {
		return e
	}
	if e := r.decodeRopeStore(Ly, l, pos, ropePos, 1); e != nil {
		return e
	}
	if e := r.qwen4Join(); e != nil {
		return e
	}
	return r.qwen4SparseAttn(Ly, l, pos)
}

// qwen4QSAProj is the attention's projections of q.mixed: q and its gate, k, v and the per-head norms.
func (r *cudaResident) qwen4QSAProj(Ly *cudaLayer) error {
	q := r.q4
	nullBias := ArgNull()
	if e := r.qwen4Quant(q.mixed, r.hidden, r.aq, r.aSc); e != nil {
		return e
	}
	if e := r.doG(Ly.q, r.aq, r.aSc, nullBias, r.dnQg, 0); e != nil {
		return e
	}
	if e := r.launch(r.dnQSplit, g1cfg(Ly.qDim, 256), Arg(r.dnQg), Arg(r.qB), Arg(r.dnAGate), gpu.ArgValue(int32(Ly.qDim)), gpu.ArgValue(int32(Ly.hd))); e != nil {
		return e
	}
	if e := r.doG(Ly.k, r.aq, r.aSc, nullBias, r.kB, 0); e != nil {
		return e
	}
	if e := r.doG(Ly.v, r.aq, r.aSc, nullBias, r.vB, 0); e != nil {
		return e
	}
	return r.launch(r.fQKN, LaunchConfig{GridX: uint32(r.nH + Ly.nKV), GridY: 1, GridZ: 1, BlockX: 128, BlockY: 1, BlockZ: 1, SharedMemBytes: 128 * 8},
		Arg(r.qB), Arg(r.kB), Arg(Ly.qNorm), Arg(Ly.kNorm), gpu.ArgValue(int32(r.nH)), gpu.ArgValue(int32(Ly.nKV)), gpu.ArgValue(int32(Ly.hd)),
		gpu.ArgValue(r.eps), gpu.ArgValue(int32(1)))
}

// qwen4QSACore is the part of a QSA layer that binds the position: the rotation and cache store, the indexer and the sparse attention
// into r.cctx. Its launch arguments and grids change with pos, so it runs live under CUDA graphs.
func (r *cudaResident) qwen4QSACore(Ly *cudaLayer, l, pos, ropePos int) error {
	if e := r.decodeRopeStore(Ly, l, pos, ropePos, 1); e != nil {
		return e
	}
	if e := r.qwen4Indexer(Ly, pos, ropePos); e != nil {
		return e
	}
	return r.qwen4SparseAttn(Ly, l, pos)
}

// qwen4QSAOut gates the attention context and projects it into q.sub.
func (r *cudaResident) qwen4QSAOut(Ly *cudaLayer) error {
	if e := r.launch(r.dnAttnGate, g1cfg(Ly.qDim, 256), Arg(r.cctx), Arg(r.dnAGate), gpu.ArgValue(int32(Ly.qDim))); e != nil {
		return e
	}
	if e := r.qwen4Quant(r.cctx, Ly.qDim, r.cq, r.cSc); e != nil {
		return e
	}
	return r.doG(Ly.o, r.cq, r.cSc, ArgNull(), r.q4.sub, 0)
}

// qwen4Plan is one decode row's QSA shapes at pos (one row, one tile), as qsa.cu's launches take them.
type qwen4Plan struct {
	nBlk, ldS, W, R, entCap, splits, bFirst, bEnd, tailRow0, kBudget int
}

func (r *cudaResident) qwen4PlanAt(Ly *cudaLayer, pos int) qwen4Plan {
	q := r.q4
	p := q.p
	pl := qwen4Plan{kBudget: p.budget / p.cr}
	pl.nBlk = (pos + 1) / p.cr
	pl.ldS = max(pl.nBlk, 1)
	pl.W = launchgeom.QSASelWords(pl.nBlk)
	pl.R = launchgeom.QSATileRows(r.nH / Ly.nKV)
	pl.entCap = launchgeom.QSAEntCap(min(pl.R, 1), pl.kBudget, pl.nBlk)
	pl.splits = min(launchgeom.QSASplits(1, Ly.nKV, pl.entCap*p.cr, q.sms), q.maxSplits)
	pl.bFirst, pl.bEnd = pos/p.cr, (pos+1)/p.cr
	pl.tailRow0 = max(pl.bEnd*p.cr-pos, 0)
	return pl
}

// qwen4Indexer runs layer Ly's lightning indexer for the row at pos: its query (rotated at ropePos), the block it completes
// (compressed into the layer's keys) or its raw key kept in the tail, the scores of every complete block, and the row's selection
// bitmap.
func (r *cudaResident) qwen4Indexer(Ly *cudaLayer, pos, ropePos int) error {
	q, ql := r.q4, Ly.q4
	p := q.p
	pl := r.qwen4PlanAt(Ly, pos)
	i32 := func(v int) KernelArg { return gpu.ArgValue(int32(v)) }
	ldqk := (p.idxNH + 1) * p.idxHD
	if pl.nBlk > ql.keyBlocks {
		return fmt.Errorf("cuda qwen4: position %d needs %d indexer key blocks, the cache holds %d", pos, pl.nBlk, ql.keyBlocks)
	}
	if e := r.launch(q.pIdxQuery, onecfg(p.idxNH*p.idxHD, 0), Arg(q.idxOut), i32(ldqk), Arg(ql.idxQN), Arg(q.invF), i32(p.idxNH), i32(p.idxHD),
		i32(p.idxHalf), i32(ropePos), gpu.ArgValue(p.eps), i32(1), gpu.ArgValue(1.0), Arg(q.qo), ArgNull(), ArgNull(), ArgNull(),
		i32(0), i32(0), i32(0)); e != nil {
		return e
	}
	if pl.bEnd > pl.bFirst {
		if e := r.launch(q.pIdxCompress, LaunchConfig{GridX: uint32(pl.bEnd - pl.bFirst), GridY: 1, GridZ: 1, BlockX: uint32(p.idxHD), BlockY: 1, BlockZ: 1},
			append([]KernelArg{Arg(q.idxOut), i32(ldqk), i32(p.idxNH * p.idxHD), Arg(ql.tail), Arg(ql.idxKN), Arg(q.invF), i32(p.idxHD), i32(p.idxHalf),
				i32(p.cr), i32(pos), i32(pl.bFirst), gpu.ArgValue(p.eps), i32(1), gpu.ArgValue(1.0), Arg(ql.keys)}, r.qwen4BlockRope(ropePos-pos)...)...); e != nil {
			return e
		}
	}
	if pl.tailRow0 < 1 {
		if e := r.launch(q.pIdxTail, LaunchConfig{GridX: uint32(1 - pl.tailRow0), GridY: 1, GridZ: 1, BlockX: uint32(p.idxHD), BlockY: 1, BlockZ: 1},
			Arg(q.idxOut), i32(ldqk), i32(p.idxNH*p.idxHD), i32(p.idxHD), i32(p.cr), i32(pos), i32(pl.tailRow0), Arg(ql.tail)); e != nil {
			return e
		}
	}
	if pl.nBlk > 0 {
		if e := r.qwen4IdxScores(q.qo, ql.keys, pos, 1, pl.nBlk, pl.ldS, q.scores); e != nil {
			return e
		}
	}
	return r.launch(q.pTopK, onecfg(launchgeom.QSAThreads, 0), Arg(q.scores), i32(pl.ldS), i32(pos), i32(p.cr), i32(pl.kBudget), i32(pl.W), Arg(q.sel))
}

// qwen4IdxScores is the indexer's scores of M rows from startPos over their complete blocks (nBlk for the last): qsa_idx_scores_row, a
// thread a block, for a decoded row whose key dim it takes; qsa_idx_scores' row-by-block tiles otherwise. Both store the same bits.
func (r *cudaResident) qwen4IdxScores(qo, keys Buffer, startPos, M, nBlk, ldS int, scores Buffer) error {
	q := r.q4
	p := q.p
	args := []KernelArg{Arg(qo), Arg(keys), i32(p.idxNH), i32(p.idxHD), i32(p.cr), i32(startPos), i32(M), gpu.ArgValue(qwen4InvSqrt(p.idxHD)),
		i32(ldS), Arg(scores)}
	if M == 1 && q.pIdxScoresRow != (Pipeline{}) && p.idxHD%4 == 0 && p.idxNH*p.idxHD <= launchgeom.QSAMaxIndexThreads {
		return r.launch(q.pIdxScoresRow, LaunchConfig{GridX: uint32((nBlk + launchgeom.QSAThreads - 1) / launchgeom.QSAThreads), GridY: 1, GridZ: 1,
			BlockX: launchgeom.QSAThreads, BlockY: 1, BlockZ: 1}, args...)
	}
	return r.launch(q.pIdxScores, LaunchConfig{GridX: uint32((nBlk + launchgeom.QSAScoreBlocks - 1) / launchgeom.QSAScoreBlocks),
		GridY: uint32((M + launchgeom.QSAScoreRows - 1) / launchgeom.QSAScoreRows), GridZ: 1, BlockX: launchgeom.QSAThreads, BlockY: 1, BlockZ: 1},
		args...)
}

// qwen4SparseAttn attends the row at pos over the blocks its bitmap chose and its unfinished block, from layer l's paged cache, into
// r.cctx.
func (r *cudaResident) qwen4SparseAttn(Ly *cudaLayer, l, pos int) error {
	q := r.q4
	p := q.p
	pl := r.qwen4PlanAt(Ly, pos)
	i32 := func(v int) KernelArg { return gpu.ArgValue(int32(v)) }
	if e := r.qwen4TapBlocks(Ly.idx, pos, 1, q.sel, pl.W); e != nil {
		return e
	}
	if e := r.launch(q.pUnion, onecfg(launchgeom.QSAThreads, 0), Arg(q.sel), i32(pl.W), i32(1), i32(pl.R), i32(pl.entCap), Arg(q.ent), Arg(q.emask),
		Arg(q.ecount)); e != nil {
		return e
	}
	if e := r.launch(q.pAttn, LaunchConfig{GridX: uint32(Ly.nKV), GridY: 1, GridZ: uint32(pl.splits), BlockX: launchgeom.QSAThreads, BlockY: 1, BlockZ: 1,
		SharedMemBytes: launchgeom.QSAAttnShmem(Ly.hd)},
		Arg(r.qB), Arg(r.kvK(l)), Arg(r.kvV(l)), Arg(r.kvT(l)), Arg(q.ent), Arg(q.emask), Arg(q.ecount), i32(pl.entCap), i32(r.nH), i32(Ly.nKV),
		i32(Ly.hd), i32(pos), i32(1), i32(pl.R), i32(p.cr), gpu.ArgValue(r.attnScale), Arg(r.cctx), Arg(q.part)); e != nil {
		return e
	}
	if pl.splits <= 1 {
		return nil
	}
	return r.launch(q.pCombine, LaunchConfig{GridX: uint32(r.nH), GridY: 1, GridZ: 1, BlockX: uint32(Ly.hd), BlockY: 1, BlockZ: 1}, Arg(q.part), i32(pl.splits),
		i32(r.nH), i32(Ly.hd), Arg(r.cctx))
}

// qwen4MoE is the sparse MoE on q.mixed into q.sub: the f32 router's softmax top-k, each routed expert's SwiGLU weight-accumulated, and
// the shared expert scaled by sigmoid(SharedGate·x).
func (r *cudaResident) qwen4MoE(Ly *cudaLayer) error {
	q := r.q4
	H := r.hidden
	if e := r.qwen4Quant(q.mixed, H, r.mq, r.mSc); e != nil {
		return e
	}
	side := r.qwen4SideOn()
	if side {
		// The shared expert waits on the quantized input, and on the previous layer's combine, the last reader of its scratch.
		if e := r.qwen4Beside(func() error { return r.qwen4Shared(Ly) }, func() error { return r.qwen4InjectGate(&Ly.q4.mlp) }); e != nil {
			return e
		}
	}
	if e := r.qwen4Gemv(Ly.routerW, q.mixed, r.nE, H, r.rLogits); e != nil {
		return e
	}
	if e := r.launch(r.fRoute, routeCfg(), Arg(r.rLogits), Arg(Ly.routerB), Arg(r.rIdx), Arg(r.rWgt),
		gpu.ArgValue(int32(r.nE)), gpu.ArgValue(int32(r.topK)), gpu.ArgValue(r.moeSigmoid), gpu.ArgValue(r.moeNormTopK), gpu.ArgValue(r.moeScale),
		gpu.ArgValue(int32(r.nGroup)), gpu.ArgValue(int32(r.topkGroup))); e != nil {
		return e
	}
	if e := r.qwen4TapRoute(Ly.idx, len(q.ids)-1, 1, r.rIdx); e != nil {
		return e
	}
	switch {
	case r.cacheExperts && Ly.expCache != nil:
		// The expert cache (--moe-cache-experts): the router's picks are read back and the misses copied into the layer's
		// slots, as the generic MoE layer does (layerTail), and the experts are named by slot.
		if e := r.recordRouted(); e != nil {
			return e
		}
		if e := r.loadRoutedExperts(Ly); e != nil {
			return e
		}
		if e := r.qwen4ExpertsCached(Ly); e != nil {
			return e
		}
	case r.qwen4ExpertsBatched():
		if e := r.qwen4ExpertSlots(Ly); e != nil {
			return e
		}
	default:
		if e := r.qwen4ExpertLoop(Ly); e != nil {
			return e
		}
	}
	if side {
		if e := r.qwen4Join(); e != nil {
			return e
		}
	} else if e := r.qwen4Shared(Ly); e != nil {
		return e
	}
	if !Ly.hasShared {
		return nil
	}
	return r.launch(r.fSharedCombine, g1cfg(H, 256), Arg(q.sub), Arg(r.shDownOut), Arg(r.shGl), gpu.ArgValue(int32(H)), gpu.ArgValue(int32(0)))
}

// qwen4Shared is the layer's shared expert on r.stream: its SwiGLU MLP from mq/mSc into shDownOut and its gate from q.mixed into shGl,
// which the combine reads. It writes only the shared scratch (shGUout, shQ, shSc, shScr, shDownOut, shGl), none of which the router
// or the routed experts touch, so it may run beside them. A layer without one launches nothing.
func (r *cudaResident) qwen4Shared(Ly *cudaLayer) error {
	if !Ly.hasShared {
		return nil
	}
	nullBias := ArgNull()
	if e := r.doG(Ly.shGU, r.mq, r.mSc, nullBias, r.shGUout, 0); e != nil {
		return e
	}
	if e := r.launchGluSplit(r.shGUout, r.sharedInter, r.shQ, r.shSc, r.shScr); e != nil {
		return e
	}
	if e := r.doG(Ly.shDown, r.shQ, r.shSc, nullBias, r.shDownOut, 0); e != nil {
		return e
	}
	return r.qwen4Gemv(Ly.q4.shGate, r.q4.mixed, 1, r.hidden, r.shGl)
}

// qwen4SideOn reports whether a decoded row's sublayers run their independent branch on the side stream (qwen4Beside).
func (r *cudaResident) qwen4SideOn() bool { return r.q4.sideOn && !r.graphs }

// qwen4Beside issues work on the side queue, one branch of the sublayer, while the caller goes on with the other on r.stream. The side
// queue first waits for everything r.stream has issued, and marks evJoin when done; the caller joins it (qwen4Join) before the first
// launch that reads what work writes, or writes what it reads. Every sublayer joins before it ends, so one pair of events serves them
// all and r.stream is after every side launch at the token's end. Each kernel is the same launch with the same arguments as on
// r.stream, so the output is bit-identical.
func (r *cudaResident) qwen4Beside(work ...func() error) error {
	q := r.q4
	if e := r.stream.Record(q.evFork); e != nil {
		return e
	}
	if e := q.side.Wait(q.evFork); e != nil {
		return e
	}
	main := r.stream
	r.stream = q.side
	defer func() { r.stream = main }()
	for _, f := range work {
		if e := f(); e != nil {
			return e
		}
	}
	return q.side.Record(q.evJoin)
}

// qwen4Join makes every later launch on r.stream wait for the work the last qwen4Beside issued.
func (r *cudaResident) qwen4Join() error { return r.stream.Wait(r.q4.evJoin) }

// qwen4OneStream keeps every launch of a token on r.stream: a test's baseline for the side stream (docs/env-vars.md: a diagnostic is
// a package variable a test sets, not an environment variable).
var qwen4OneStream bool

// qwen4SideStream makes the side queue and its two events, unless qwen4OneStream or graphs are on (a capture records one stream's
// launches); then everything stays on r.stream. The shared expert alone, measured on Qwen4-35B-A3B over two cards: decode 10.7 ->
// 10.4 ms a token greedy, 12.8 -> 11.9 sampled, at 10K tokens (goinfer #150).
func (r *cudaResident) qwen4SideStream() error {
	q := r.q4
	if qwen4OneStream || r.graphs {
		return nil
	}
	var e error
	q.side = r.dev.NewCommandQueue()
	if q.evFork, e = r.dev.NewEvent(); e != nil {
		return e
	}
	if q.evJoin, e = r.dev.NewEvent(); e != nil {
		return e
	}
	q.sideOn = true
	return nil
}

// qwen4ExpertsBatched reports whether qwen4MoE runs the routed experts in one launch a stage (qwen4ExpertSlots): the slot kernels loaded,
// a slot's int8 GLU row a whole number of words (inter a multiple of 8), the plain int8 GLU (not per-32 activation groups, not gpt-oss's clamped SwiGLU, which glu_quant_rows does not take), and no test
// asking for the loop.
func (r *cudaResident) qwen4ExpertsBatched() bool {
	q := r.q4
	return q.pSlotsGU != (Pipeline{}) && q.eGU != (Buffer{}) && r.moeInter%8 == 0 && !r.actG32 && r.gptOssSw == (Pipeline{}) && !q.expertLoop
}

// qwen4ExpertSlots is the routed experts of the row in q.mq (scale r.mSc) into q.sub in three launches: every slot's gate||up rows
// (gemv_w4a8_moe_slots), every slot's GLU quantized to its own int8 row and scale (glu_quant_rows), and the down projections folded in
// slot order by their router weights (gemv_w4a8_moe_wacc_slots). Each value is the one qwen4ExpertLoop's launches store, bit for bit;
// the loop zeroes q.sub first, the fold starts from zero.
func (r *cudaResident) qwen4ExpertSlots(Ly *cudaLayer) error {
	q, H, k := r.q4, r.hidden, r.topK
	gu, inter := 2*r.moeInter, r.moeInter
	if e := r.launch(q.pSlotsGU, LaunchConfig{GridX: uint32((gu + 7) / 8), GridY: uint32(k), GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
		Arg(Ly.expGU.W), Arg(r.mq), Arg(Ly.expGU.ws16), Arg(r.mSc), Arg(r.rIdx), gpu.ArgValue(int32(gu)), gpu.ArgValue(int32(gu)),
		gpu.ArgValue(int32(H/8)), gpu.ArgValue(int32(H/32)), Arg(q.eGU)); e != nil {
		return e
	}
	if e := r.launch(q.pGluRows, LaunchConfig{GridX: uint32(k), GridY: 1, GridZ: 1, BlockX: glueQuantThreads, BlockY: 1, BlockZ: 1,
		SharedMemBytes: glueQuantThreads * 4},
		Arg(q.eGU), gpu.ArgValue(int32(gu)), gpu.ArgValue(int32(0)), gpu.ArgValue(int32(inter)), gpu.ArgValue(int32(inter)), gpu.ArgValue(r.act),
		Arg(q.eQ), Arg(q.eSc), Arg(q.eScr)); e != nil {
		return e
	}
	return r.launch(q.pSlotsDown, LaunchConfig{GridX: uint32((H + 7) / 8), GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
		Arg(Ly.expDown.W), Arg(q.eQ), Arg(Ly.expDown.ws16), Arg(q.eSc), Arg(r.rIdx), Arg(r.rWgt), gpu.ArgValue(int32(k)), gpu.ArgValue(int32(H)),
		gpu.ArgValue(int32(H)), gpu.ArgValue(int32(inter/8)), gpu.ArgValue(int32((inter+31)/32)), Arg(q.sub))
}

// qwen4ExpertLoop is the routed experts one slot at a time, three launches each after zeroing q.sub: the path before goinfer #136, kept
// for a model qwen4ExpertsBatched declines and as the batched path's reference.
func (r *cudaResident) qwen4ExpertLoop(Ly *cudaLayer) error {
	q, H := r.q4, r.hidden
	if e := r.stream.ZeroAsync(q.sub, H*4); e != nil {
		return e
	}
	gu := 2 * r.moeInter
	for j := range r.topK {
		if e := r.launch(r.fMoEGemv, LaunchConfig{GridX: uint32((gu + 7) / 8), GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
			Arg(Ly.expGU.W), Arg(r.mq), Arg(Ly.expGU.ws16), Arg(r.mSc), Arg(r.rIdx), gpu.ArgValue(int32(j)), gpu.ArgValue(int32(gu)),
			gpu.ArgValue(int32(gu)), gpu.ArgValue(int32(H/8)), gpu.ArgValue(int32(H/32)), Arg(r.moeGU)); e != nil {
			return e
		}
		if e := r.launchGluSplit(r.moeGU, r.moeInter, r.moeQ, r.moeSc, r.moeScr); e != nil {
			return e
		}
		// A narrow expert (an inter not a multiple of 32) is one short group: the kernel reads (inter+31)/32 groups of inter/8 words.
		if e := r.launch(r.fMoEWacc, LaunchConfig{GridX: uint32((H + 7) / 8), GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
			Arg(Ly.expDown.W), Arg(r.moeQ), Arg(Ly.expDown.ws16), Arg(r.moeSc), Arg(r.rIdx), Arg(r.rWgt), gpu.ArgValue(int32(j)),
			gpu.ArgValue(int32(H)), gpu.ArgValue(int32(H)), gpu.ArgValue(int32(r.moeInter/8)), gpu.ArgValue(int32((r.moeInter+31)/32)),
			Arg(q.sub)); e != nil {
			return e
		}
	}
	return nil
}

// qwen4ExpertsCached is qwen4ExpertLoop over the expert cache's slots: the same three launches a rank, each naming its expert
// through r.expIdx() (the slot loadRoutedExperts put it in) instead of the router's id, after waiting for that rank's copy if it
// missed. Its sum is the loop's, bit for bit. Under --moe-cpu-misses the CPU computes the ranks that missed, the card the hits (each
// through the identity table at its slot, as moeMLPPost does), and the CPU's weighted sum is added into q.sub last.
func (r *cudaResident) qwen4ExpertsCached(Ly *cudaLayer) error {
	q, H := r.q4, r.hidden
	if e := r.stream.ZeroAsync(q.sub, H*4); e != nil {
		return e
	}
	gu := 2 * r.moeInter
	cpu := r.cpu.on && r.overlap
	for j := range r.topK {
		if cpu && r.cpu.mask[j] {
			continue // the CPU computes it (addCPUExperts below)
		}
		if e := r.waitMiss(j); e != nil {
			return e
		}
		idx, wgt, slot := r.expIdx(), r.rWgt, j
		if cpu {
			idx, wgt, slot = r.cpu.ident.At(4*int(r.hostSlot[j])), r.rWgt.At(4*j), 0
		}
		if e := r.launch(r.fMoEGemv, LaunchConfig{GridX: uint32((gu + 7) / 8), GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
			Arg(Ly.expGU.W), Arg(r.mq), Arg(Ly.expGU.ws16), Arg(r.mSc), Arg(idx), gpu.ArgValue(int32(slot)), gpu.ArgValue(int32(gu)),
			gpu.ArgValue(int32(gu)), gpu.ArgValue(int32(H/8)), gpu.ArgValue(int32(H/32)), Arg(r.moeGU)); e != nil {
			return e
		}
		if e := r.launchGluSplit(r.moeGU, r.moeInter, r.moeQ, r.moeSc, r.moeScr); e != nil {
			return e
		}
		if e := r.launch(r.fMoEWacc, LaunchConfig{GridX: uint32((H + 7) / 8), GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
			Arg(Ly.expDown.W), Arg(r.moeQ), Arg(Ly.expDown.ws16), Arg(r.moeSc), Arg(idx), Arg(wgt), gpu.ArgValue(int32(slot)),
			gpu.ArgValue(int32(H)), gpu.ArgValue(int32(H)), gpu.ArgValue(int32(r.moeInter/8)), gpu.ArgValue(int32((r.moeInter+31)/32)),
			Arg(q.sub)); e != nil {
			return e
		}
	}
	if cpu && r.cpu.started > 0 {
		return r.addCPUExperts(q.sub)
	}
	return nil
}

// qwen4PLE is the n-gram block at pos: the token's rows gathered on the host and uploaded, the key and value projections, the
// per-stream gate against the normed streams, and the dilated conv, all added into q.hyper.
func (r *cudaResident) qwen4PLE(pw *qwen4PLE, pos int) error {
	q := r.q4
	p, H := q.p, r.hidden
	hcH := p.hc * H
	spans := pw.spans
	if q.ngram.serial {
		spans = nil
	}
	if e := qwen4NgramRows(pw.host, q.ids, pos, p, pw.w, spans); e != nil {
		return e
	}
	if e := gpu.UploadPageableAsync(r.stream, q.pleEmb, pw.host); e != nil {
		return e
	}
	nrm := func(src, w, dst Buffer) error {
		return r.launch(q.pGroupNorm, LaunchConfig{GridX: uint32(p.hc), GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1, SharedMemBytes: 256 * 8},
			Arg(src), Arg(w), Arg(dst), gpu.ArgValue(int32(H)), gpu.ArgValue(p.eps))
	}
	if e := r.qwen4Gemv(pw.key, q.pleEmb, hcH, p.pleEmbed, q.pleKey); e != nil {
		return e
	}
	if e := nrm(q.pleKey, pw.normKey, q.pleKey); e != nil {
		return e
	}
	if e := r.qwen4Gemv(pw.val, q.pleEmb, H, p.pleEmbed, q.pleVal); e != nil {
		return e
	}
	if e := nrm(q.hyper, pw.normQuery, q.pleQuery); e != nil {
		return e
	}
	if e := r.launch(q.pPLEGate, LaunchConfig{GridX: uint32(p.hc), GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1, SharedMemBytes: 256 * 4},
		Arg(q.pleKey), Arg(q.pleQuery), Arg(q.pleVal), Arg(q.pleGated), gpu.ArgValue(int32(H)), gpu.ArgValue(qwen4InvSqrt(H))); e != nil {
		return e
	}
	if e := nrm(q.pleGated, pw.normConv, q.pleGNorm); e != nil {
		return e
	}
	return r.launch(q.pPLEConv, g1cfg(hcH, 256), Arg(q.pleGNorm), Arg(q.pleGated), Arg(pw.conv), Arg(pw.ring), Arg(q.hyper), gpu.ArgValue(int32(hcH)),
		gpu.ArgValue(int32(p.pleK)), gpu.ArgValue(int32(p.ngram)), gpu.ArgValue(int32(pos)))
}

// qwen4BlockRope is qsa_idx_compress's rotation arguments: the first blkN blocks' m-RoPE triples, then delta for a later block's
// first row (its position plus delta), and the model's m-RoPE layout. A sequence that ran no m-RoPE pass has none, and every block
// rotates at its first position plus delta, which is 0 outside an image turn.
func (r *cudaResident) qwen4BlockRope(delta int) []KernelArg {
	q := r.q4
	bpos := ArgNull()
	if q.blkN > 0 {
		bpos = Arg(q.blkRope)
	}
	return []KernelArg{bpos, gpu.ArgValue(int32(q.blkN)), gpu.ArgValue(int32(delta)), gpu.ArgValue(r.mropeSec0), gpu.ArgValue(r.mropeSec1),
		gpu.ArgValue(r.mropeMode)}
}
