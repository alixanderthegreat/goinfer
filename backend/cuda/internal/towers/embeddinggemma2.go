//go:build cuda

package towers

import (
	"fmt"
	"math"
	"sync"

	gpu "github.com/townsendmerino/goinfer/backend/cuda/internal/gpudev"
)

// EmbeddingGemma 2's text encoder on CUDA: the CPU forward of embeddinggemma2/model.go in float32, op for op, on the
// tower base (tower_base.go): its GEMMs, RMSNorm, GELU-tanh, the elementwise ops, the rotate-half RoPE and aikit's
// bidirectional attention. It takes the weights as plain slices (EG2Weights), so this leaf package never imports
// embeddinggemma2; backend/cuda/internal/eg2cuda adapts a model to it and registers the "cuda" accelerator. The
// embedding gather and the mean pool stay on the host, as on Metal.
//
// Two things the tower base has no kernel for are done with what it has:
//   - Grouped-query attention. The attention kernel takes as many key/value heads as query heads, so k and v are widened
//     to the query heads by a GEMM against a 0/1 selection matrix: each output is one input times 1 plus zeros, exact.
//   - The sliding window. A symmetric window of radius W covers every key of an input of at most W+1 rows, so there the
//     windowed attention is the full one, and the kernel is exact. A longer input on a model with sliding layers is not
//     this tower's (OnDevice): the caller runs the model's own CPU forward for it.

// EG2Config is the text config the tower needs (embeddinggemma2.Config's fields of the same names).
type EG2Config struct {
	Hidden, Intermediate, PLEDim, Layers, EmbeddingDim, Heads, SlidingWindow, MaxPositions int
	RMSNormEps                                                                             float64
}

// EG2Layer is one encoder layer's weights, row-major as nn.Linear stores them (embeddinggemma2.LayerWeights).
type EG2Layer struct {
	Full             bool
	HeadDim, KVHeads int
	RopeTheta        float64
	InNorm           []float32
	Q, K, V, O       []float32
	QNorm, KNorm     []float32
	PostAttnNorm     []float32
	PreFFNorm        []float32
	Gate, Up, Down   []float32
	PostFFNorm       []float32
	PLEGate, PLEProj []float32
	PLEPostNorm      []float32
	LayerScalar      float32
}

// EG2Weights is the text encoder as the tower uploads it (embeddinggemma2.Weights less the embedding table, which stays
// on the host). Rope returns the model's own RoPE tables, [T, hd/2] each.
type EG2Weights struct {
	Config     EG2Config
	PLEProj    []float32 // [layers*ple, hidden]
	PLENorm    []float32 // [ple]
	Layers     []EG2Layer
	FinalNorm  []float32
	Projection []float32 // [embedding_dim, hidden]
	Rope       func(T, hd int, theta float64) (cos, sin []float32)
}

type eg2Layer struct {
	w                                  EG2Layer
	inNorm, q, k, v, o, qNorm, kNorm   Buffer
	postAttnNorm, preFFNorm, gate, up  Buffer
	down, postFFNorm, pleGate, pleProj Buffer
	plePostNorm                        Buffer
}

// EG2Tower is the encoder on the device. One forward at a time (mu): the executor owns the device.
type EG2Tower struct {
	mu        sync.Mutex
	ops       *towerOps
	cfg       EG2Config
	rope      func(T, hd int, theta float64) (cos, sin []float32)
	pleProj   Buffer // [layers*ple, hidden]
	pleNorm   Buffer
	finalNorm Buffer
	proj      Buffer
	ones      Buffer // the unweighted v norm
	layers    []eg2Layer
	widen     map[[2]int]Buffer // the GQA selection matrix by (kv heads, head dim)
	sliding   bool              // some layer is a sliding one
	closed    bool
}

// NewEG2Tower uploads the text encoder to the device.
func NewEG2Tower(w EG2Weights, ptx PTX) (*EG2Tower, error) {
	c := w.Config
	if w.Rope == nil {
		return nil, fmt.Errorf("cuda: EmbeddingGemma 2 weights without their RoPE tables")
	}
	maxN := max(c.Layers*c.PLEDim, c.Intermediate, c.EmbeddingDim, c.Hidden)
	for _, ly := range w.Layers {
		if ly.HeadDim%2 != 0 || ly.KVHeads <= 0 || c.Heads%ly.KVHeads != 0 {
			return nil, fmt.Errorf("cuda: EmbeddingGemma 2 layer with %d heads over %d kv heads of %d", c.Heads, ly.KVHeads, ly.HeadDim)
		}
		maxN = max(maxN, c.Heads*ly.HeadDim)
	}
	ops, err := newTowerOps(maxN, ptx)
	if err != nil {
		return nil, err
	}
	a := &EG2Tower{ops: ops, cfg: c, rope: w.Rope, widen: map[[2]int]Buffer{}}
	if err := ops.do(func() error {
		up := ops.up
		a.pleProj, a.pleNorm, a.finalNorm, a.proj = up(w.PLEProj), up(w.PLENorm), up(w.FinalNorm), up(w.Projection)
		maxHD := 0
		for _, ly := range w.Layers {
			maxHD = max(maxHD, ly.HeadDim)
			a.sliding = a.sliding || !ly.Full
			a.layers = append(a.layers, eg2Layer{w: ly, inNorm: up(ly.InNorm), q: up(ly.Q), k: up(ly.K), v: up(ly.V), o: up(ly.O),
				qNorm: up(ly.QNorm), kNorm: up(ly.KNorm), postAttnNorm: up(ly.PostAttnNorm), preFFNorm: up(ly.PreFFNorm),
				gate: up(ly.Gate), up: up(ly.Up), down: up(ly.Down), postFFNorm: up(ly.PostFFNorm), pleGate: up(ly.PLEGate),
				pleProj: up(ly.PLEProj), plePostNorm: up(ly.PLEPostNorm)})
			key := [2]int{ly.KVHeads, ly.HeadDim}
			if _, ok := a.widen[key]; !ok && ly.KVHeads != c.Heads {
				a.widen[key] = up(widenMatrix(c.Heads, ly.KVHeads, ly.HeadDim))
			}
		}
		ones := make([]float32, maxHD)
		for i := range ones {
			ones[i] = 1
		}
		a.ones = up(ones)
		return ops.finish()
	}); err != nil {
		ops.close()
		return nil, fmt.Errorf("cuda: EmbeddingGemma 2 upload: %w", err)
	}
	return a, nil
}

// widenMatrix is the [nH*hd, nKV*hd] selection that copies kv head h/(nH/nKV) to query head h.
func widenMatrix(nH, nKV, hd int) []float32 {
	group := nH / nKV
	e := make([]float32, nH*hd*nKV*hd)
	for h := range nH {
		g := h / group
		for d := range hd {
			e[(h*hd+d)*nKV*hd+g*hd+d] = 1
		}
	}
	return e
}

// Close frees the encoder's device memory; a forward after it is an error.
func (a *EG2Tower) Close() error {
	a.mu.Lock()
	defer a.mu.Unlock()
	if !a.closed {
		a.ops.close()
		a.closed = true
	}
	return nil
}

// OnDevice reports whether an input of T rows is the tower's: every input of a model without sliding layers, else one the
// window covers (see the file comment).
func (a *EG2Tower) OnDevice(T int) bool { return !a.sliding || T <= a.cfg.SlidingWindow+1 }

// Forward runs the encoder from T prepared input rows x0 [T, hidden] (the scaled embeddings, with any image rows
// spliced in): the projected last hidden state [T, embedding_dim], and with keepLayers every layer's input and the last
// layer's output, as embeddinggemma2's CPU forward returns them. An input that is not OnDevice is an error.
func (a *EG2Tower) Forward(x0 []float32, T int, keepLayers bool) ([]float32, [][]float32, error) {
	return a.forward(x0, []int{T}, keepLayers)
}

// ForwardBatch runs the encoder over several inputs in one pass: x0 holds their prepared input rows packed one after
// another, lens[i] rows each, and the result is their projected last hidden states packed the same way. Every op but
// attention works row by row over all the rows; attention and RoPE positions run within each input, so each input's
// rows are what Forward returns for it alone. Every input must be OnDevice.
func (a *EG2Tower) ForwardBatch(x0 []float32, lens []int) ([]float32, error) {
	out, _, err := a.forward(x0, lens, false)
	return out, err
}

func (a *EG2Tower) forward(x0 []float32, lens []int, keepLayers bool) ([]float32, [][]float32, error) {
	c := a.cfg
	H, I, P, L, E := c.Hidden, c.Intermediate, c.PLEDim, c.Layers, c.EmbeddingDim
	T, maxT := 0, 0
	for _, n := range lens {
		if n <= 0 {
			return nil, nil, fmt.Errorf("cuda: an input of %d rows", n)
		}
		if c.MaxPositions > 0 && n > c.MaxPositions {
			return nil, nil, fmt.Errorf("cuda: %d positions, over max_position_embeddings %d", n, c.MaxPositions)
		}
		if !a.OnDevice(n) {
			return nil, nil, fmt.Errorf("cuda: %d rows, past the sliding window (%d) this tower's attention covers", n, a.cfg.SlidingWindow)
		}
		T, maxT = T+n, max(maxT, n)
	}
	if T == 0 || len(x0) != T*H {
		return nil, nil, fmt.Errorf("cuda: %d input values for %d rows of %d", len(x0), T, H)
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.closed {
		return nil, nil, fmt.Errorf("cuda: the EmbeddingGemma 2 accelerator is closed")
	}
	// The RoPE tables, [T, hd] with both halves, as tower_rope_half reads them, by (head dim, theta): each input's
	// rows take positions 0..n-1 of its own.
	type ropeKey struct {
		hd    int
		theta float64
	}
	tables := map[ropeKey][2][]float32{}
	for _, ly := range a.layers {
		k := ropeKey{ly.w.HeadDim, ly.w.RopeTheta}
		if _, ok := tables[k]; !ok {
			cs, sn := a.rope(maxT, k.hd, k.theta)
			tables[k] = [2][]float32{packRope(fullRope(cs, maxT, k.hd), lens, k.hd), packRope(fullRope(sn, maxT, k.hd), lens, k.hd)}
		}
	}
	var out []float32
	var layers [][]float32
	err := a.ops.do(func() error {
		defer a.ops.releaseScratch()
		o := a.ops
		af := o.af
		maxQD := 0
		for _, ly := range a.layers {
			maxQD = max(maxQD, c.Heads*ly.w.HeadDim)
		}
		x, xn := af(T*H), af(T*H)
		q, k, v, kw, vw, ctx := af(T*maxQD), af(T*maxQD), af(T*maxQD), af(T*maxQD), af(T*maxQD), af(T*maxQD)
		ob, g, u, f := af(T*H), af(T*I), af(T*I), af(T*H)
		gg, pr, res := af(T*P), af(T*H), af(T*E)
		if e := gpu.Upload(x, x0); e != nil {
			return e
		}
		ropes := map[ropeKey][2]Buffer{}
		for key, t := range tables {
			cs, sn := af(T*key.hd), af(T*key.hd)
			if e := gpu.Upload(cs, t[0]); e != nil {
				return e
			}
			if e := gpu.Upload(sn, t[1]); e != nil {
				return e
			}
			ropes[key] = [2]Buffer{cs, sn}
		}
		// Per-layer inputs from the scaled embeddings: RMSNorm(W_l · x0 · hidden^-0.5), [T, P] for each layer l.
		ps := float32(1 / math.Sqrt(float64(H)))
		ple := make([]Buffer, L)
		for li := range L {
			ple[li] = af(T * P)
			o.gemm(x, a.pleProj.At(li*P*H*4), ple[li], T, P, H)
			o.scaleVec(ple[li], T*P, ps)
			o.rms(ple[li], a.pleNorm, ple[li], T, P, a.eps())
		}
		keep := func() error {
			if !keepLayers {
				return nil
			}
			if e := o.finish(); e != nil {
				return e
			}
			h := make([]float32, T*H)
			if e := gpu.Download(x, h); e != nil {
				return e
			}
			layers = append(layers, h)
			return nil
		}
		if e := keep(); e != nil {
			return e
		}
		eps := a.eps()
		for li := range a.layers {
			ly := &a.layers[li]
			hd, nKV := ly.w.HeadDim, ly.w.KVHeads
			qd, kvd := c.Heads*hd, nKV*hd
			// attention
			o.rms(x, ly.inNorm, xn, T, H, eps)
			o.gemm(xn, ly.q, q, T, qd, H)
			o.gemm(xn, ly.k, k, T, kvd, H)
			o.gemm(xn, ly.v, v, T, kvd, H)
			o.rms(q, ly.qNorm, q, T*c.Heads, hd, eps)
			o.rms(k, ly.kNorm, k, T*nKV, hd, eps)
			o.rms(v, a.ones, v, T*nKV, hd, eps)
			r := ropes[ropeKey{hd, ly.w.RopeTheta}]
			o.ropeHalfTo(q, r[0], r[1], T, c.Heads, hd)
			o.ropeHalfTo(k, r[0], r[1], T, nKV, hd)
			kq, vq := k, v
			if nKV != c.Heads {
				sel := a.widen[[2]int{nKV, hd}]
				o.gemm(k, sel, kw, T, qd, kvd)
				o.gemm(v, sel, vw, T, qd, kvd)
				kq, vq = kw, vw
			}
			off := 0
			for _, n := range lens {
				b := off * qd * 4
				if e := o.attention(q.At(b), kq.At(b), vq.At(b), ctx.At(b), n, c.Heads, hd, 1.0); e != nil {
					return fmt.Errorf("layer %d: %w", li, e)
				}
				off += n
			}
			o.gemm(ctx, ly.o, ob, T, H, qd)
			o.rms(ob, ly.postAttnNorm, ob, T, H, eps)
			o.addVec(x, ob, T*H)
			// MLP: down(gelu(gate(x)) * up(x))
			o.rms(x, ly.preFFNorm, xn, T, H, eps)
			o.gemm(xn, ly.gate, g, T, I, H)
			o.gemm(xn, ly.up, u, T, I, H)
			o.geluTanh(g, T*I)
			o.mulVec(g, u, T*I)
			o.gemm(g, ly.down, f, T, H, I)
			o.rms(f, ly.postFFNorm, f, T, H, eps)
			o.addVec(x, f, T*H)
			// PLE block: x = (x + RMSNorm(proj(gelu(gate(x)) * ple_l))) * scalar
			o.gemm(x, ly.pleGate, gg, T, P, H)
			o.geluTanh(gg, T*P)
			o.mulVec(gg, ple[li], T*P)
			o.gemm(gg, ly.pleProj, pr, T, H, P)
			o.rms(pr, ly.plePostNorm, pr, T, H, eps)
			o.addVec(x, pr, T*H)
			o.scaleVec(x, T*H, ly.w.LayerScalar)
			if e := keep(); e != nil {
				return e
			}
		}
		o.rms(x, a.finalNorm, xn, T, H, eps)
		o.gemm(xn, a.proj, res, T, E, H)
		if e := o.finish(); e != nil {
			return e
		}
		out = make([]float32, T*E)
		return gpu.Download(res, out)
	})
	if err != nil {
		return nil, nil, fmt.Errorf("cuda: EmbeddingGemma 2: %w", err)
	}
	return out, layers, nil
}

func (a *EG2Tower) eps() float32 { return float32(a.cfg.RMSNormEps) }

// fullRope widens a [T, hd/2] table to [T, hd], each half the same, as tower_rope_half indexes it.
func fullRope(half []float32, T, hd int) []float32 {
	h := hd / 2
	out := make([]float32, T*hd)
	for t := range T {
		row := half[t*h : (t+1)*h]
		copy(out[t*hd:], row)
		copy(out[t*hd+h:], row)
	}
	return out
}

// packRope lays a [maxT, hd] table out for inputs of lens rows packed one after another: each input's rows are the
// table's first rows.
func packRope(table []float32, lens []int, hd int) []float32 {
	if len(lens) == 1 {
		return table
	}
	var out []float32
	for _, n := range lens {
		out = append(out, table[:n*hd]...)
	}
	return out
}
