//go:build cuda

package cuda

import (
	"context"
	"errors"
	"fmt"

	"github.com/townsendmerino/aikit/v2/linalg"
	gpu "github.com/townsendmerino/goinfer/backend/cuda/internal/gpudev"
	"github.com/townsendmerino/goinfer/decoder"
	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
)

// cudaQwen4MTP is a Qwen4-MoE checkpoint's MTP draft head (darch.Qwen4MTPWeights) on a CUDA device: the device form of the CPU
// head, qwen4.RunMTP. Its block runs as a one-layer Qwen4-MoE resident built from darch.Weights.Qwen4MTPModel, on the device that
// holds the target's LM head, with its own K/V and indexer state; that resident's first layer takes the four streams the step
// projects (qwen4StreamsIn) and its final mixer is the head's own. As cudaMTP does, the step's norms run on the host and only the
// matrices on the device: FCHidden writes each stream's projection into the streams, FCEmbed's into the sublayer output, and the
// inject kernel adds that to every stream at a gate of exactly one (a zero logit: 2·sigmoid(0)).
type cudaQwen4MTP struct {
	r   *cudaResident
	mtp *darch.Qwen4MTPWeights
	hc  int
	eps float64

	fcE, fcH cudaWQ // [hidden, hidden] each
	in, q    Buffer // a normed row and its int8 codes
	sc       Buffer
	zero     Buffer    // [hc] zero inject logits
	rows     []float32 // the step's normed rows: the embedding's, then one a stream

	// held keeps the indexer's unfinished block across a draft chain that runs past its end (hold, rewind).
	held    Buffer
	holding bool

	// extendRows' scratch, sized for bCap rows: each row's hc+1 normed rows, their int8 codes and scales, and the projections.
	bIn, bQ, bSc, bOut Buffer
	bCap               int
}

var _ mtpHead = (*cudaQwen4MTP)(nil)

// newCUDAQwen4MTP builds w's Qwen4 MTP head beside target, the resident holding the target's LM head. The head must close before
// target.
func newCUDAQwen4MTP(w *darch.Weights, target *cudaResident) (*cudaQwen4MTP, error) {
	one := w.Qwen4MTPModel()
	if one == nil {
		return nil, errors.New("cuda qwen4 mtp: the model was loaded without its MTP head (GOINFER_MTP)")
	}
	om, err := decoder.NewModelWithOptions(one, decoder.Options{Backend: "cpu", ResidentContext: target.ctxCap})
	if err != nil {
		return nil, fmt.Errorf("cuda qwen4 mtp: %w", err)
	}
	s := &buildState{m: om, part: layerPart{lo: 0, hi: 1, dev: target.part.dev, head: true}, headOf: target}
	r, err := s.build(false, nil)
	_ = s.kq.Close()
	if err != nil {
		return nil, fmt.Errorf("cuda qwen4 mtp: the head's block on device %d: %w", target.part.dev, err)
	}
	hc := w.Arch.Qwen4.HCCount
	h := &cudaQwen4MTP{r: r, mtp: w.Arch.Qwen4MTP, hc: hc, eps: w.Arch.NormEps, rows: make([]float32, (1+hc)*r.hidden)}

	setupBefore := r.setupErr
	err = r.doOn(mem.LineCompanion, func() error {
		for _, m := range []struct {
			dst  *cudaWQ
			name string
			src  *linalg.WeightMat
		}{{&h.fcE, "fc_embedding", &h.mtp.FCEmbed}, {&h.fcH, "fc_hidden", &h.mtp.FCHidden}} {
			pw, e := planWeight(m.src)
			if e != nil {
				return fmt.Errorf("cuda qwen4 mtp: %s: %w", m.name, e)
			}
			if pw.N != r.hidden || pw.K != r.hidden {
				return fmt.Errorf("cuda qwen4 mtp: %s is [%d, %d], want [%d, %d]", m.name, pw.N, pw.K, r.hidden, r.hidden)
			}
			*m.dst = r.upW(pw)
		}
		h.in, h.q, h.sc = r.af(r.hidden), r.ai(r.hidden/4), r.af(r.actScaleLen(r.hidden))
		h.zero = r.af(hc)
		h.held = r.af(r.layers[0].q4.tailFloats)
		r.recordUpload(gpu.Upload(h.zero, make([]float32, hc)))
		r.pk = nil
		return r.stream.Sync()
	})
	if err == nil && r.setupErr != nil && r.setupErr != setupBefore {
		err = fmt.Errorf("cuda qwen4 mtp: projection upload: %w", r.setupErr)
	}
	if err != nil {
		_ = r.Close()
		return nil, err
	}
	return h, nil
}

// Close releases the head's device memory.
func (h *cudaQwen4MTP) Close() error { return h.r.Close() }

// step runs one draft step at position pos of the head's K/V: the token at pos, whose embedding row is emb, paired with hPrev, the
// hc-wide residual at pos-1 (the target's after its last layer, or the previous chained step's hOut; zeros at position 0). It returns
// the drafted token, the target's token at pos+1 when the draft is right, and, when hOut is not nil, writes the step's hc-wide
// residual there.
func (h *cudaQwen4MTP) step(emb, hPrev []float32, pos int, hOut []float32) (int, error) {
	return h.run(emb, hPrev, pos, true, hOut)
}

// stepKV is step for a position whose draft nobody reads: it writes the head's K/V at pos and skips the head mixer and the LM head.
func (h *cudaQwen4MTP) stepKV(emb, hPrev []float32, pos int) error {
	_, err := h.run(emb, hPrev, pos, false, nil)
	return err
}

func (h *cudaQwen4MTP) run(emb, hPrev []float32, pos int, head bool, hOut []float32) (int, error) {
	r, H, hc := h.r, h.r.hidden, h.hc
	if len(emb) != H || len(hPrev) != hc*H || hOut != nil && len(hOut) != hc*H {
		return 0, fmt.Errorf("cuda qwen4 mtp: a step's rows are %d and %d floats, want %d and %d", len(emb), len(hPrev), H, hc*H)
	}
	if e := r.checkCap(pos, 1); e != nil {
		return 0, e
	}
	h.norms(h.rows[:H], h.rows[H:], emb, hPrev)
	q := r.q4
	got := -1
	err := r.do(func() error {
		project := func() error {
			q.tok = 0 // the head has no n-gram block: its token history is only counted (qwen4History)
			proj := func(row []float32, w cudaWQ, dst Buffer) error {
				if e := gpu.UploadPageableAsync(r.stream, h.in, row); e != nil {
					return e
				}
				if e := r.qwen4Quant(h.in, H, h.q, h.sc); e != nil {
					return e
				}
				return r.doG(w, h.q, h.sc, ArgNull(), dst, 0)
			}
			for s := range hc {
				if e := proj(h.rows[(1+s)*H:(2+s)*H], h.fcH, q.hyper.At(s*H*4)); e != nil {
					return e
				}
			}
			if e := proj(h.rows[:H], h.fcE, q.sub); e != nil {
				return e
			}
			return r.launch(q.pInject, g1cfg(hc*H, 256), Arg(q.hyper), Arg(q.sub), Arg(h.zero), gpu.ArgValue(int32(H)), gpu.ArgValue(int32(hc)),
				gpu.ArgValue(float32(1/float64(hc))))
		}
		if e := r.launchRow(project, pos, pos, head); e != nil {
			return e
		}
		if head {
			var e error
			if got, e = r.argmaxPick(r.vocab); e != nil {
				return e
			}
		}
		if e := r.stream.Sync(); e != nil || hOut == nil {
			return e
		}
		return gpu.Download(q.hyper, hOut)
	})
	if err != nil {
		return 0, err
	}
	return got, nil
}

// norms writes a step's host-side norms: the embedding row's to e, and each stream's of hPrev to hs.
func (h *cudaQwen4MTP) norms(e, hs, emb, hPrev []float32) {
	H := h.r.hidden
	rmsScaledOff(e, emb, h.mtp.ENorm, 1, h.eps) // the head's norms are stored zero-centred, as the target's
	for s := range h.hc {
		rmsScaledOff(hs[s*H:(s+1)*H], hPrev[s*H:(s+1)*H], h.mtp.HNorm[s*H:(s+1)*H], 1, h.eps)
	}
}

// extendRows writes the head's K/V and indexer state at positions [pos, pos+len(embs)) in batched passes, as len(embs) stepKVs would:
// row i pairs embs[i] with hids[i], the hc-wide residual at pos+i-1. The projections run over every row at once and come back to the
// host, which adds the embedding's to each stream (the step's inject at a gate of one); the block then takes the streams as a later
// layer-split range's prefill does (qwen4Inputs). A build whose batched kernels do not serve the head declines
// (errMTPRowsUnbatched) and the caller steps instead.
func (h *cudaQwen4MTP) extendRows(embs, hids [][]float32, pos int) error {
	r := h.r
	if r.prefillStaticDecline() != nil || !batchableKind(h.fcE.kind, r.actG32, r.w16) || !batchableKind(h.fcH.kind, r.actG32, r.w16) {
		return errMTPRowsUnbatched
	}
	if fill := len(embs); fill >= mtpFastFillRows { // the class of the target's own prompt, as cudaMTP.extendRows
		r.splitOrdinary, r.splitPromptLen = true, pos+fill
		defer func() { r.splitOrdinary, r.splitPromptLen = false, 0 }()
	}
	chunk := r.prefillPassRows()
	for i := 0; i < len(embs); {
		n := min(chunk, len(embs)-i)
		rows, err := h.projectRows(embs[i:i+n], hids[i:i+n])
		if err != nil {
			return err
		}
		_, _, err = r.prefillCore(context.Background(), rows, pos+i, tailKVOnly, nil, nil, nil)
		switch {
		case errors.Is(err, errPrefillOOM) && chunk > prefillMinChunk:
			chunk = max(chunk/2, prefillMinChunk) // the failed pass committed nothing
			continue
		case errors.Is(err, errPrefillDeclined):
			return errMTPRowsUnbatched
		case err != nil:
			return err
		}
		i += n
	}
	return nil
}

// projectRows is the step's norms and projections over a pass's rows, on the exact kernels: each row it returns holds the hc streams
// and a token id, the input row of a Qwen4-MoE range that takes streams.
func (h *cudaQwen4MTP) projectRows(embs, hids [][]float32) ([][]float32, error) {
	r, H, hc, m := h.r, h.r.hidden, h.hc, len(embs)
	// The embeddings' rows come first, then every row's streams, so each matrix takes one run of rows.
	buf := make([]float32, m*(1+hc)*H)
	es, hs := buf[:m*H], buf[m*H:]
	for i := range m {
		if len(embs[i]) != H || len(hids[i]) != hc*H {
			return nil, fmt.Errorf("cuda qwen4 mtp: row %d is %d and %d floats, want %d and %d", i, len(embs[i]), len(hids[i]), H, hc*H)
		}
		h.norms(es[i*H:(i+1)*H], hs[i*hc*H:(i+1)*hc*H], embs[i], hids[i])
	}
	err := r.doOn(mem.LineCompanion, func() error {
		if m > h.bCap {
			if h.bCap > 0 { // release before growing, as cudaMTP.extendRows does
				for _, b := range []Buffer{h.bIn, h.bQ, h.bSc, h.bOut} {
					r.dev.ReleaseBuf(b)
				}
			}
			k := m * (1 + hc)
			h.bIn, h.bQ, h.bSc, h.bOut = r.af(k*H), r.ai(k*(H/4)), r.af(k*r.actScaleLen(H)), r.af(k*H)
			h.bCap = m
		}
		exact := r.forceExactKernels
		r.forceExactKernels = true
		defer func() { r.forceExactKernels = exact }()
		if e := gpu.Upload(h.bIn, buf); e != nil {
			return e
		}
		if e := r.qwen4QuantRows(h.bIn, H, m*(1+hc), h.bQ, h.bSc); e != nil {
			return e
		}
		if e := r.bGemvB(h.fcE, h.bQ, h.bSc, ArgNull(), h.bOut, m, 0); e != nil {
			return e
		}
		if e := r.bGemvB(h.fcH, h.bQ.At(m*H), h.bSc.At(m*r.actScaleLen(H)*4), ArgNull(), h.bOut.At(m*H*4), m*hc, 0); e != nil {
			return e
		}
		if e := r.stream.Sync(); e != nil {
			return e
		}
		if e := gpu.Download(h.bOut, buf); e != nil {
			return e
		}
		return r.launchErr
	})
	if err != nil {
		return nil, err
	}
	rows := make([][]float32, m)
	for i := range rows {
		row := make([]float32, hc*H+1) // the id is 0, as a step's
		copy(row, hs[i*hc*H:(i+1)*hc*H])
		for s := range hc {
			for j, v := range es[i*H : (i+1)*H] {
				row[s*H+j] += v
			}
		}
		rows[i] = row
	}
	return rows, nil
}

// hold readies the head for a chain of n drafts from pos that the next rows overwrite. The K/V and the compressed keys are stored by
// position, but the indexer keeps the raw keys of its unfinished block in a tail by position within the block: a chain that runs
// past the block's end writes the next block's over the committed rows', which the block still needs when it completes. Such a chain
// keeps the tail aside for rewind.
func (h *cudaQwen4MTP) hold(pos, n int) error {
	ql := h.r.layers[0].q4
	if h.holding = pos%ql.cr != 0 && pos%ql.cr+n > ql.cr; !h.holding {
		return nil
	}
	return h.r.do(func() error { return h.r.copyF32(ql.tail, h.held, ql.tailFloats) })
}

// rewind puts back what hold kept, once the chain is done.
func (h *cudaQwen4MTP) rewind() error {
	if !h.holding {
		return nil
	}
	h.holding = false
	ql := h.r.layers[0].q4
	return h.r.do(func() error { return h.r.copyF32(h.held, ql.tail, ql.tailFloats) })
}
