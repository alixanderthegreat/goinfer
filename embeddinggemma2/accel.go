package embeddinggemma2

import (
	"fmt"
	"maps"
	"slices"
	"sync"
)

// Accelerator runs the encoder's forward on another device (Phase M of : Metal).
// It returns what Model.forward returns: the projected last hidden state, [len(ids), Dim()] row-major, and, with
// keepLayers, every layer's input and the last layer's output for per-layer differencing. Pooling, normalisation and
// tokenization stay in this package, shared with the CPU path.
type Accelerator interface {
	Name() string
	Forward(ids []int, keepLayers bool) (last []float32, layers [][]float32, err error)
	// ForwardEmbeds is Forward from T prepared input rows x [T, hidden] (Model.EmbedTokens with any image rows
	// spliced in); x is not modified.
	ForwardEmbeds(x []float32, T int, keepLayers bool) (last []float32, layers [][]float32, err error)
	Close() error
}

// BatchAccelerator is an Accelerator that runs many inputs in one forward. ForwardBatch returns, in order, each
// input's projected last hidden state, [len(ids[i]), Dim()], as Forward returns it for that input alone: no input
// sees another. The encoder hands it each batch (EncodeBatchCounted, EncodeTasks) in calls of at most
// SetMaxBatchTokens ids; an accelerator without it runs Forward once per input.
type BatchAccelerator interface {
	Accelerator
	ForwardBatch(ids [][]int) ([][]float32, error)
}

var (
	accelMu sync.Mutex
	accels  = map[string]func(*Model) (Accelerator, error){}
)

// RegisterAccelerator makes an accelerator available by name. A backend module registers itself from init (the root
// module cannot import it), as decoder.RegisterBackend does for the decoder's backends.
func RegisterAccelerator(name string, factory func(*Model) (Accelerator, error)) {
	accelMu.Lock()
	defer accelMu.Unlock()
	accels[name] = factory
}

// Accelerators lists the registered accelerator names, sorted.
func Accelerators() []string {
	accelMu.Lock()
	defer accelMu.Unlock()
	return slices.Sorted(maps.Keys(accels))
}

// NewAccelerator builds the named accelerator over this model's weights.
func (m *Model) NewAccelerator(name string) (Accelerator, error) {
	accelMu.Lock()
	f, ok := accels[name]
	accelMu.Unlock()
	if !ok {
		return nil, fmt.Errorf("embeddinggemma2: no %q accelerator in this binary (registered: %v)", name, Accelerators())
	}
	return f(m)
}

// ForwardCPU is the CPU forward an accelerator is compared with: the projected last hidden state and, with
// keepLayers, every layer's input and the last layer's output.
func (m *Model) ForwardCPU(ids []int, keepLayers bool) ([]float32, [][]float32, error) {
	return m.forward(ids, keepLayers)
}

// LayerWeights is one encoder layer's weights as an accelerator uploads them: row-major [out, in] as nn.Linear
// stores them, float32, read-only.
type LayerWeights struct {
	Full             bool // full attention; otherwise a symmetric window of radius Config.SlidingWindow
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

// Weights is the whole text encoder as an accelerator uploads it. The slices alias the model's own; do not write
// them.
type Weights struct {
	Config     Config
	Embed      []float32 // [vocab, hidden]
	PLEProj    []float32 // [layers*ple, hidden]
	PLENorm    []float32 // [ple]
	Layers     []LayerWeights
	FinalNorm  []float32
	Projection []float32 // [embedding_dim, hidden]
}

// Weights returns the model's weights for an accelerator.
func (m *Model) Weights() Weights {
	w := Weights{Config: m.cfg, Embed: m.embed, PLEProj: m.pleProj, PLENorm: m.pleNorm, FinalNorm: m.finalNorm,
		Projection: m.projection, Layers: make([]LayerWeights, len(m.layers))}
	for i := range m.layers {
		l := &m.layers[i]
		w.Layers[i] = LayerWeights{Full: l.full, HeadDim: l.headDim, KVHeads: l.kvH, RopeTheta: l.theta, InNorm: l.inNorm,
			Q: l.q, K: l.k, V: l.v, O: l.o, QNorm: l.qNorm, KNorm: l.kNorm, PostAttnNorm: l.postAttnNorm,
			PreFFNorm: l.preFFNorm, Gate: l.gate, Up: l.up, Down: l.down, PostFFNorm: l.postFFNorm, PLEGate: l.pleGate,
			PLEProj: l.pleProj, PLEPostNorm: l.plePostNorm, LayerScalar: l.scalar}
	}
	return w
}

// RopeTables returns the cos and sin tables the CPU forward uses for T positions at head dim hd and base theta,
// [T, hd/2] each, so an accelerator rotates with the same float32 values.
func RopeTables(T, hd int, theta float64) (cos, sin []float32) { return ropeTables(T, hd, theta) }

// UseAccelerator makes the encoder run its forward on the named accelerator; Embed and the aikit methods then use it,
// and the CPU forward is no longer called. The vision tower, loaded or not yet, runs on a tower accelerator of the same
// name when one is registered (RegisterVisionAccelerator). It returns the accelerator, or an error leaving the CPU path
// in place.
func (e *Encoder) UseAccelerator(name string) (Accelerator, error) {
	a, err := e.m.NewAccelerator(name)
	if err != nil {
		return nil, err
	}
	e.accel = a
	e.bindVisionAccel() // towers already loaded move too
	e.bindAudioAccel()
	return a, nil
}

// Accelerator is the accelerator the encoder runs on, or nil on the CPU path.
func (e *Encoder) Accelerator() Accelerator { return e.accel }

// embedIDs is the sentence embedding of ids on whichever path the encoder runs.
func (e *Encoder) embedIDs(ids []int) ([]float32, error) {
	if e.accel == nil {
		return e.m.Embed(ids)
	}
	h, _, err := e.accel.Forward(ids, false)
	if err != nil {
		return nil, err
	}
	return poolNormalize(h, len(ids), e.m.cfg.EmbeddingDim), nil
}

// embedBatch is the sentence embedding of each input in batch, in order. Inputs go to the device in calls of at most
// BatchTokenLimit ids (an input longer than that goes alone), so a call's scratch memory stays bounded however many
// inputs a request carries.
func (e *Encoder) embedBatch(batch [][]int) ([][]float32, error) {
	limit := e.BatchTokenLimit()
	out := make([][]float32, 0, len(batch))
	for lo := 0; lo < len(batch); {
		hi, rows := lo, 0
		for hi < len(batch) && (hi == lo || rows+len(batch[hi]) <= limit) {
			rows += len(batch[hi])
			hi++
		}
		vs, err := e.embedChunk(batch[lo:hi], rows)
		if err != nil {
			return nil, err
		}
		out = append(out, vs...)
		lo = hi
	}
	return out, nil
}

// embedChunk embeds inputs of rows ids in all in one forward: the accelerator's ForwardBatch, or the CPU's packed
// forward. An accelerator without ForwardBatch takes embedIDs per input.
func (e *Encoder) embedChunk(batch [][]int, rows int) ([][]float32, error) {
	D := e.m.cfg.EmbeddingDim
	hidden := make([][]float32, len(batch))
	switch ba, ok := e.accel.(BatchAccelerator); {
	case ok:
		h, err := ba.ForwardBatch(batch)
		if err != nil {
			return nil, fmt.Errorf("embeddinggemma2: a batch of %d inputs: %w", len(batch), err)
		}
		if len(h) != len(batch) {
			return nil, fmt.Errorf("embeddinggemma2: the %s accelerator returned %d outputs for %d inputs", ba.Name(), len(h), len(batch))
		}
		hidden = h
	case e.accel != nil:
		out := make([][]float32, len(batch))
		for i, ids := range batch {
			v, err := e.embedIDs(ids)
			if err != nil {
				return nil, err
			}
			out[i] = v
		}
		return out, nil
	default:
		x := make([]float32, 0, rows*e.m.cfg.Hidden)
		lens := make([]int, len(batch))
		for i, ids := range batch {
			xi, err := e.m.EmbedTokens(ids)
			if err != nil {
				return nil, err
			}
			x, lens[i] = append(x, xi...), len(ids)
		}
		h, _, err := e.m.forwardEmbeds(x, lens, false)
		if err != nil {
			return nil, err
		}
		off := 0
		for i, n := range lens {
			hidden[i] = h[off*D : (off+n)*D]
			off += n
		}
	}
	out := make([][]float32, len(batch))
	for i, ids := range batch {
		if len(hidden[i]) != len(ids)*D {
			return nil, fmt.Errorf("embeddinggemma2: input %d of a batch: %d output values for %d rows of %d", i, len(hidden[i]), len(ids), D)
		}
		out[i] = poolNormalize(hidden[i], len(ids), D)
	}
	return out, nil
}
