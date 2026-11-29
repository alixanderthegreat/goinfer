//go:build cuda

package cuda

import (
	"errors"
	"fmt"
	"math"

	gpu "github.com/townsendmerino/goinfer/backend/cuda/internal/gpudev"
	"github.com/townsendmerino/goinfer/decoder"
	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
)

// cudaMTP is a checkpoint's NextN/MTP draft head (darch.MTPWeights) on a CUDA device. Its block runs as a one-layer resident built
// from darch.Weights.MTPModel, on the device that holds the target's LM head, with its own K/V; eh_proj, the projection into the
// block, runs there too and writes the block's input row straight into that resident's residual stream. The work of hidden width
// (the three RMS norms of a step) stays on the host, where it costs microseconds: only the matrices run on the device.
//
// A step pairs the hidden state at position p with the embedding of the token at p+1 and drafts the token at p+2 (darch.MTPWeights);
// it runs at the head's position p+1, so the head's K/V lines up with the target's.
type cudaMTP struct {
	r   *cudaResident
	mtp *darch.MTPWeights

	eps float64

	proj      cudaWQ // eh_proj: [hidden, 2*hidden]
	in, q, sc Buffer // the step's normed concat, quantized for the projection
	x         []float32
}

// newCUDAMTP builds w's MTP head on device dev: the head's block as a one-layer resident, and eh_proj beside it.
func newCUDAMTP(w *darch.Weights, dev int) (*cudaMTP, error) {
	one := w.MTPModel()
	if one == nil {
		return nil, errors.New("cuda mtp: the model was loaded without an MTP head (GOINFER_MTP)")
	}
	om, err := decoder.NewModelWithOptions(one, decoder.Options{Backend: "cpu"})
	if err != nil {
		return nil, fmt.Errorf("cuda mtp: %w", err)
	}
	// The one-layer model is built as a split range so it lands on dev: a range opens its own device and takes the requested context.
	s := &buildState{m: om, part: layerPart{lo: 0, hi: 1, dev: dev, head: true}}
	r, err := s.build(false, nil)
	_ = s.kq.Close()
	if err != nil {
		return nil, fmt.Errorf("cuda mtp: the head's block on device %d: %w", dev, err)
	}
	h := &cudaMTP{r: r, mtp: w.MTP, eps: w.Arch.NormEps, x: make([]float32, r.hidden)}

	setupBefore := r.setupErr // r.upW records into r.setupErr rather than returning (AttachDrafter)
	err = r.doOn(mem.LineCompanion, func() error {
		pw, e := planWeight(&w.MTP.EHProj)
		if e != nil {
			return fmt.Errorf("cuda mtp: eh_proj: %w", e)
		}
		if pw.N != r.hidden || pw.K != 2*r.hidden {
			return fmt.Errorf("cuda mtp: eh_proj is [%d, %d], want [%d, %d]", pw.N, pw.K, r.hidden, 2*r.hidden)
		}
		h.proj = r.upW(pw)
		k := 2 * r.hidden
		h.in, h.q, h.sc = r.af(k), r.ai(k/4), r.af(r.actScaleLen(k))
		r.pk = nil
		return r.stream.Sync()
	})
	if err == nil && r.setupErr != nil && r.setupErr != setupBefore {
		err = fmt.Errorf("cuda mtp: eh_proj upload: %w", r.setupErr)
	}
	if err != nil {
		_ = r.Close()
		return nil, err
	}
	return h, nil
}

// Close releases the head's device memory.
func (h *cudaMTP) Close() error { return h.r.Close() }

// step runs one draft step at position pos of the head's K/V. emb is the embedding row of the token at pos, and hid the hidden
// state at pos-1 paired with it: the target's final-normed hidden, or the previous chained step's output. It returns the drafted
// token (the target's token at pos+1, when the draft is right) and, when next is non-nil, writes the step's normed output there:
// the hid of the next chained step.
func (h *cudaMTP) step(emb, hid []float32, pos int, next []float32) (int, error) {
	r := h.r
	n := r.hidden
	if len(emb) != n || len(hid) != n {
		return 0, fmt.Errorf("cuda mtp: a step's rows are %d and %d floats, want %d", len(emb), len(hid), n)
	}
	if e := r.checkCap(pos, 1); e != nil {
		return 0, e
	}
	in := make([]float32, 2*n)
	rmsScaledOff(in[:n], emb, h.mtp.ENorm, 0, h.eps)
	rmsScaledOff(in[n:], hid, h.mtp.HNorm, 0, h.eps)

	var id int
	err := r.do(func() error {
		project := func() error {
			if e := gpu.UploadPageableAsync(r.stream, h.in, in); e != nil {
				return e
			}
			if e := r.launch(r.fQ, r.actCfg(256, 256*4, 2*n), Arg(h.in), gpu.ArgValue(int32(2*n)), Arg(h.q), Arg(h.sc)); e != nil {
				return e
			}
			return r.doG(h.proj, h.q, h.sc, ArgNull(), r.x, 0)
		}
		if e := r.launchRow(project, pos, pos, true); e != nil {
			return e
		}
		var e error
		if id, e = r.argmaxPick(r.vocab); e != nil || next == nil {
			return e
		}
		if e := r.stream.Sync(); e != nil {
			return e
		}
		return gpu.Download(r.x, h.x)
	})
	if err != nil {
		return 0, err
	}
	if next != nil {
		rmsScaledOff(next, h.x, h.mtp.HeadNorm, 0, h.eps) // HeadNorm is stored as the factor itself (darch.MTPWeights)
	}
	return id, nil
}

// rmsScaledOff writes (w+off)·rms(x) to dst: x divided by its root mean square, times w+off elementwise.
func rmsScaledOff(dst, x, w []float32, off float32, eps float64) {
	var ss float64
	for _, v := range x {
		ss += float64(v) * float64(v)
	}
	inv := float32(1 / math.Sqrt(ss/float64(len(x))+eps))
	for i, v := range x {
		dst[i] = v * inv * (w[i] + off)
	}
}
