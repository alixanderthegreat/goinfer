//go:build cuda

// Package eg2cuda is EmbeddingGemma 2's "cuda" accelerator: it adapts an embeddinggemma2.Model to the CUDA tower
// (backend/cuda/internal/towers.EG2Tower), which runs every input its attention covers, and runs the model's own CPU
// forward for an input past the sliding window. backend/cuda registers it; it never imports backend/cuda or decoder.
package eg2cuda

import (
	"fmt"

	"github.com/townsendmerino/goinfer/backend/cuda/internal/towers"
	"github.com/townsendmerino/goinfer/embeddinggemma2"
)

// Accel is the accelerator.
type Accel struct {
	m *embeddinggemma2.Model
	t *towers.EG2Tower
}

// New uploads m's text encoder to the device.
func New(m *embeddinggemma2.Model, ptx towers.PTX) (*Accel, error) {
	t, err := towers.NewEG2Tower(Weights(m), ptx)
	if err != nil {
		return nil, err
	}
	return &Accel{m: m, t: t}, nil
}

// Weights is m's text encoder as the tower takes it.
func Weights(m *embeddinggemma2.Model) towers.EG2Weights {
	w := m.Weights()
	c := w.Config
	out := towers.EG2Weights{
		Config: towers.EG2Config{Hidden: c.Hidden, Intermediate: c.Intermediate, PLEDim: c.PLEDim, Layers: c.Layers,
			EmbeddingDim: c.EmbeddingDim, Heads: c.Heads, SlidingWindow: c.SlidingWindow, MaxPositions: c.MaxPositions,
			RMSNormEps: c.RMSNormEps},
		PLEProj: w.PLEProj, PLENorm: w.PLENorm, FinalNorm: w.FinalNorm, Projection: w.Projection, Rope: embeddinggemma2.RopeTables,
	}
	for _, ly := range w.Layers {
		out.Layers = append(out.Layers, towers.EG2Layer{Full: ly.Full, HeadDim: ly.HeadDim, KVHeads: ly.KVHeads,
			RopeTheta: ly.RopeTheta, InNorm: ly.InNorm, Q: ly.Q, K: ly.K, V: ly.V, O: ly.O, QNorm: ly.QNorm, KNorm: ly.KNorm,
			PostAttnNorm: ly.PostAttnNorm, PreFFNorm: ly.PreFFNorm, Gate: ly.Gate, Up: ly.Up, Down: ly.Down,
			PostFFNorm: ly.PostFFNorm, PLEGate: ly.PLEGate, PLEProj: ly.PLEProj, PLEPostNorm: ly.PLEPostNorm,
			LayerScalar: ly.LayerScalar})
	}
	return out
}

// Name is the accelerator's name.
func (a *Accel) Name() string { return "cuda" }

// Close frees the device memory.
func (a *Accel) Close() error { return a.t.Close() }

// OnDevice reports whether an input of T rows runs on the device.
func (a *Accel) OnDevice(T int) bool { return a.t.OnDevice(T) }

// Forward runs the encoder over ids (embeddinggemma2.Accelerator): the embedding gather on the host, then ForwardEmbeds.
func (a *Accel) Forward(ids []int, keepLayers bool) ([]float32, [][]float32, error) {
	x, err := a.m.EmbedTokens(ids)
	if err != nil {
		return nil, nil, err
	}
	return a.ForwardEmbeds(x, len(ids), keepLayers)
}

// ForwardEmbeds runs the encoder from T prepared input rows (embeddinggemma2.Accelerator): on the device when its
// attention covers them, else the model's CPU forward.
func (a *Accel) ForwardEmbeds(x []float32, T int, keepLayers bool) ([]float32, [][]float32, error) {
	if !a.t.OnDevice(T) {
		return a.m.ForwardEmbedsCPU(x, T, keepLayers)
	}
	return a.t.Forward(x, T, keepLayers)
}

// ForwardBatch runs many inputs in one pass (embeddinggemma2.BatchAccelerator): those the device's attention covers
// packed into one tower forward, any other on the model's CPU forward alone. Each output is the input's projected last
// hidden state, [len(ids[i]), embedding_dim], as Forward returns it.
func (a *Accel) ForwardBatch(ids [][]int) ([][]float32, error) {
	if len(ids) == 0 {
		return nil, fmt.Errorf("cuda: a batch of no inputs")
	}
	E := a.m.Config().EmbeddingDim
	out := make([][]float32, len(ids))
	var x []float32
	var lens, on []int // the device's inputs: their lengths and their places in ids
	for i, in := range ids {
		xi, err := a.m.EmbedTokens(in)
		if err != nil {
			return nil, fmt.Errorf("input %d: %w", i, err)
		}
		if !a.t.OnDevice(len(in)) {
			if out[i], _, err = a.m.ForwardEmbedsCPU(xi, len(in), false); err != nil {
				return nil, fmt.Errorf("input %d: %w", i, err)
			}
			continue
		}
		x, lens, on = append(x, xi...), append(lens, len(in)), append(on, i)
	}
	if len(lens) == 0 {
		return out, nil
	}
	h, err := a.t.ForwardBatch(x, lens)
	if err != nil {
		return nil, err
	}
	off := 0
	for k, n := range lens {
		out[on[k]] = h[off*E : (off+n)*E : (off+n)*E]
		off += n
	}
	return out, nil
}

var _ embeddinggemma2.BatchAccelerator = (*Accel)(nil)
