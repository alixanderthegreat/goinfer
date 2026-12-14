//go:build cuda

package cuda

import (
	"fmt"

	gpu "github.com/townsendmerino/goinfer/backend/cuda/internal/gpudev"
)

// Qwen4-MoE decode under CUDA graphs (GOINFER_CUDA_GRAPHS, goinfer #150).
//
// A Qwen4-MoE token issues well over a thousand kernels, most of them tiny: the hyper-connection mixers around every sublayer, the
// Gated-DeltaNet steps, the routed experts. On the cgo-free path each launch is a driver crossing, so the host's issue rate, not the
// GPU, sets the decode rate. Most of those launches are static: fixed pointers, fixed grids, only buffer contents changing from token
// to token, which a captured graph replays as one driver call. What binds the token is little: the host's token history (layer 0), the
// n-gram block (a host gather and the conv's position), and each QSA layer's rotation, cache store, indexer and sparse attention, whose
// arguments and grids follow the position. So the layers run as steps (qwen4Steps), static or live; a token under graphs replays each
// run of consecutive static steps, across layer boundaries, as one graph, and runs the live steps between them. A real model's range
// of twenty layers is about six graphs and its QSA cores, instead of about 750 launches.
//
// The routed experts need no host: the router's top-k stays on the device and the expert kernels read it there. Graphs need one KV
// slot (a recurrent layer's state is the bound slot's, and a graph holds its pointer; the build declines graphs on more) and no
// selection tap (a test's, which syncs). The tenancy gate and the startup self-test are graphs_safe.go's, as for every family.

// qwen4StepKind is how a step of a Qwen4-MoE layer runs under CUDA graphs.
type qwen4StepKind uint8

const (
	qwen4Static qwen4StepKind = iota + 1 // fixed launches: captured, replayed
	qwen4Live                            // binds the token (its position, or a host gather or history): run every token
)

// qwen4Step is one step of a Qwen4-MoE layer's token. A static step ignores the positions it is passed.
type qwen4Step struct {
	kind qwen4StepKind
	name string // what it runs, for a test or a log
	run  func(pos, ropePos int) error
}

// qwen4Steps is local layer l's token as steps, in launch order: qwen4Visit runs them all, captureQwen4Graphs captures the static ones.
func (r *cudaResident) qwen4Steps(Ly *cudaLayer, l int) []qwen4Step {
	ql := Ly.q4
	static := func(name string, f func() error) qwen4Step {
		return qwen4Step{qwen4Static, name, func(int, int) error { return f() }}
	}
	live := func(name string, f func(pos, ropePos int) error) qwen4Step { return qwen4Step{qwen4Live, name, f} }
	var steps []qwen4Step
	if l == 0 {
		steps = append(steps, live("history", func(pos, _ int) error { return r.qwen4History(pos) }))
		if !r.qwen4StreamsIn() {
			steps = append(steps, static("replicate", r.qwen4Replicate))
		}
	}
	if ql.ple != nil {
		steps = append(steps, live("ngram", func(pos, _ int) error { return r.qwen4PLE(ql.ple, pos) }))
	}
	steps = append(steps, static("mixer", func() error { return r.qwen4MixIn(&ql.attn) }))
	if ql.linear {
		steps = append(steps, static("deltanet", func() error { return r.qwen4DeltaNet(Ly) }))
	} else {
		// With the side stream on (never under graphs), qsa-core runs qsa-in's launches too, as one of its two branches.
		steps = append(steps,
			static("qsa-in", func() error {
				if r.qwen4SideOn() {
					return nil
				}
				return r.qwen4QSAIn(Ly)
			}),
			live("qsa-core", func(pos, ropePos int) error {
				if r.qwen4SideOn() {
					return r.qwen4QSABeside(Ly, l, pos, ropePos)
				}
				return r.qwen4QSACore(Ly, l, pos, ropePos)
			}),
			static("qsa-out", func() error { return r.qwen4QSAOut(Ly) }))
	}
	return append(steps, static("moe", func() error {
		if e := r.qwen4Inject(); e != nil {
			return e
		}
		if e := r.qwen4MixIn(&ql.mlp); e != nil {
			return e
		}
		if e := r.qwen4MoE(Ly); e != nil {
			return e
		}
		return r.qwen4Inject()
	}))
}

// qwen4Piece is one stretch of a token under graphs: a captured run of static steps (g), or one live step.
type qwen4Piece struct {
	g    *gpu.Graph
	live func(pos, ropePos int) error
	name string // the live step's name
}

// qwen4Graphs is a Qwen4-MoE resident's token under CUDA graphs: its layers as pieces, and the final mixer and LM head as one graph
// (nil on a split range without the head).
type qwen4Graphs struct {
	pieces []qwen4Piece
	head   *gpu.Graph
	// launches is the kernels the graphs hold (pieces then head), graphs the graphs: the live launches a token saves, for a test's count.
	launches, graphs int
}

// closeGraphs destroys the token's captured graphs, if any; the resident's Close calls it before the context's teardown.
func (q *qwen4Resident) closeGraphs() {
	if q == nil {
		return
	}
	q.graphs.close()
	q.graphs = nil
}

// close destroys every captured graph; before the context's teardown.
func (g *qwen4Graphs) close() {
	if g == nil {
		return
	}
	for _, p := range g.pieces {
		if p.g != nil {
			_ = p.g.Close()
		}
	}
	if g.head != nil {
		_ = g.head.Close()
	}
}

// captureQwen4Graphs records the token's static runs and the head, on the executor thread (thread-local capture matches the replay
// thread). Called from captureGraphs; a failure closes what it captured and is the build's error.
func (r *cudaResident) captureQwen4Graphs() (err error) {
	g := &qwen4Graphs{}
	defer func() {
		r.launchErr = nil // capture invoked launch() to RECORD (not execute); clear the sticky accumulator
		if err != nil {
			g.close()
			return
		}
		r.q4.graphs = g
	}()
	capture := func(issue func() error) (*gpu.Graph, error) {
		n0 := r.launchN
		gr, e := r.stream.Capture(issue)
		if e == nil {
			g.launches += r.launchN - n0
			g.graphs++
		}
		r.launchN = n0
		return gr, e
	}
	var run []qwen4Step
	flush := func() error {
		if len(run) == 0 {
			return nil
		}
		steps := run
		run = nil
		gr, e := capture(func() error {
			for _, st := range steps {
				if e := st.run(0, 0); e != nil {
					return e
				}
			}
			return nil
		})
		if e != nil {
			return e
		}
		g.pieces = append(g.pieces, qwen4Piece{g: gr})
		return nil
	}
	for l := range r.layers {
		Ly := &r.layers[l]
		if Ly.q4 == nil {
			return fmt.Errorf("layer %d holds no Qwen4-MoE weights", l)
		}
		if Ly.q4.steps == nil {
			Ly.q4.steps = r.qwen4Steps(Ly, l)
		}
		for _, st := range Ly.q4.steps {
			if st.kind == qwen4Static {
				run = append(run, st)
				continue
			}
			if e := flush(); e != nil {
				return fmt.Errorf("qwen4 layers to %d: %w", l, e)
			}
			g.pieces = append(g.pieces, qwen4Piece{live: st.run, name: st.name})
		}
	}
	if e := flush(); e != nil {
		return fmt.Errorf("qwen4 last layers: %w", e)
	}
	if r.lmW.N != 0 {
		h, e := capture(r.familyHead)
		if e != nil {
			return fmt.Errorf("qwen4 head: %w", e)
		}
		g.head = h
	}
	return nil
}

// qwen4GraphsOn reports whether this token replays the Qwen4-MoE graphs: captured, admitted, and nothing that must see every launch
// (the sublayer capture, a selection tap, a segment mask, a test's walk plant or legacy loop) set.
func (r *cudaResident) qwen4GraphsOn() bool {
	return r.q4 != nil && r.q4.graphs != nil && r.graphs && !r.subCap && r.q4.selTap == nil && r.graphMask == "" &&
		walkPlant == walkPlantNone && legacyLayerForTest == nil
}

// qwen4Token is launchRow's body under graphs: the layers and the head from the graphs, then any launch error the live steps left.
func (r *cudaResident) qwen4Token(pos, ropePos int, head bool) error {
	if e := r.qwen4Replay(pos, ropePos, head); e != nil {
		return e
	}
	if head {
		r.profMark(&r.profHead)
	}
	return r.launchErr
}

// qwen4Replay runs a token's layers from the graphs, and the head when asked.
func (r *cudaResident) qwen4Replay(pos, ropePos int, head bool) error {
	g := r.q4.graphs
	for _, p := range g.pieces {
		var e error
		if p.g != nil {
			e = r.replay(p.g)
		} else {
			e = p.live(pos, ropePos)
		}
		if e != nil {
			return e
		}
	}
	if !head {
		return nil
	}
	if g.head == nil {
		return r.familyHead() // a range without the head refuses, as it does live
	}
	return r.replay(g.head)
}

// qwen4SelfTestRow is the graphs self-test's input row for a Qwen4-MoE range: an embedding row and its token id on the range holding
// layer 0, the four streams and the id on a later one (rowPut).
func (r *cudaResident) qwen4SelfTestRow() []float32 {
	n := r.hidden + 1
	if r.qwen4StreamsIn() {
		n = r.q4.handoffFloats(r.hidden)
	}
	row := make([]float32, n)
	for i := range row[:n-1] {
		row[i] = float32((i%13)-6) * 0.05
	}
	row[n-1] = 3 // a token id: the n-gram block hashes it
	return row
}
