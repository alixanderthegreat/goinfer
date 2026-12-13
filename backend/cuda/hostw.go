//go:build cuda

package cuda

import (
	"github.com/townsendmerino/aikit/v2/linalg"
	"github.com/townsendmerino/goinfer/backend/cuda/internal/wpack"
)

// --- host-side weight packing (CPU; runs before any CUDA) ---

type hostW struct {
	kind string
	wpk  []uint32
	ws   []float32 // int8 row scales
	ws16 []uint16  // int4 group scales (f16)
	N, K int

	// A planned weight (planWeight) has no packed data: src is the weight, packed at upload (streamW), and nWpk, nWs, nWs16 are the element counts of
	// the three device buffers upW allocates for it.
	src              *linalg.WeightMat
	nWpk, nWs, nWs16 int
	// A planned row source (planRows) has no src: readRows widens a block of its rows into the staging block at upload.
	readRows func(r0, n int, dst []float32) error

	// A planned native Q5_K or Q6_K weight (planKQuant) reads its rows from the file: row(r) is destination row r's blocks, and
	// nBytes is the one device buffer's size, the file's bytes for the weight.
	row       func(r int) []byte
	nBytes    int
	tiledCols bool // the source's columns are V-head tiled (cudaWQ.tiledCols)
	// alt is the same weight's int8 plan, uploaded beside the native one only under kquantKeepInt8ForTest (KS-O1's A/B).
	alt *hostW

	// A planned expert stack (planWeightStack) names its member weights here, in row order, with src nil: only cacheWQ consumes it.
	srcs []*linalg.WeightMat
	// native marks a planned stack of GGUF native blocks (planNativeStack): nWpk counts the file's bytes in words, and outScale is the
	// per-expert output scale table upNativeExperts uploads.
	native   bool
	outScale []float32
	// scale, when neither 0 nor 1, multiplies every weight scale at upload (used to fold Granite.ResidMul into OProj).
	scale float32
}

// packWeight quantizes/repacks a projection into the resident device layout, or errors
// (so BuildResident can decline gracefully → staged fallback) for shapes it can't handle.
func packWeight(w *linalg.WeightMat) (hostW, error) {
	if _, err := planWeight(w); err != nil {
		return hostW{}, err
	}
	p, err := wpack.Pack(w)
	return hostWOf(p), err
}

// packWeightStack row-stacks several same-K weights into ONE packed buffer, so a routed expert
// is selected by INDEXING a row range rather than by binding a different buffer per token
// (gemv_w4a8_moe: wrow = idx[slot]*rowsPerExpert + row). Fixed launch geometry is what lets the
// resident runner keep a static dispatch chain regardless of which experts a token picks.
//
// It composes packWeight rather than re-implementing the layout, so a stacked expert's bytes
// are IDENTICAL to the same weight packed alone — the nibble permutation, group-scale f16
// rounding and row order all come from the one packer. A second copy of that layout is how the
// indexed reads would silently land on garbage: the GEMV cannot tell a mis-packed row from a
// real one, it just returns a plausible wrong number.
//
// Every input must share kind and K: the kernel derives its stride from one Kwords/Kgroups, so
// a ragged stack would read across row boundaries.
func packWeightStack(ws ...*linalg.WeightMat) (hostW, error) {
	p, err := wpack.PackStack(func(w *linalg.WeightMat) error { _, err := planWeight(w); return err }, ws...)
	return hostWOf(p), err
}

// hostWOf is a packed weight as the resident holds it.
func hostWOf(p wpack.Packed) hostW {
	return hostW{kind: p.Kind, wpk: p.Wpk, ws: p.Ws, ws16: p.Ws16, N: p.N, K: p.K}
}
