//go:build cuda

package cuda

import (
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
}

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

// step runs one draft step at position pos of the head's K/V: token id, whose embedding row is emb, at pos, paired with hPrev, the
// hc-wide residual at pos-1 (the target's after its last layer, or the previous chained step's hOut). It returns the drafted token,
// the target's token at pos+1 when the draft is right, and, when hOut is not nil, writes the step's hc-wide residual there. With
// head false it writes the head's K/V at pos and skips the head mixer and the LM head (the returned token is -1).
func (h *cudaQwen4MTP) step(id int, emb, hPrev []float32, pos int, head bool, hOut []float32) (int, error) {
	r, H, hc := h.r, h.r.hidden, h.hc
	if len(emb) != H || len(hPrev) != hc*H || hOut != nil && len(hOut) != hc*H {
		return 0, fmt.Errorf("cuda qwen4 mtp: a step's rows are %d and %d floats, want %d and %d", len(emb), len(hPrev), H, hc*H)
	}
	if e := r.checkCap(pos, 1); e != nil {
		return 0, e
	}
	rmsScaledOff(h.rows[:H], emb, h.mtp.ENorm, 1, h.eps) // the head's norms are stored zero-centred, as the target's
	for s := range hc {
		rmsScaledOff(h.rows[(1+s)*H:(2+s)*H], hPrev[s*H:(s+1)*H], h.mtp.HNorm[s*H:(s+1)*H], 1, h.eps)
	}
	q := r.q4
	got := -1
	err := r.do(func() error {
		project := func() error {
			q.tok = id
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
