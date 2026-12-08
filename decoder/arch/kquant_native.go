package arch

import (
	"unsafe"

	"github.com/townsendmerino/aikit/v2/gguf"
	"github.com/townsendmerino/aikit/v2/linalg"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
)

// NoteKQuant records wm's source when quant is q4k, the load retains its layers (no .giw sink) and tensor name is stored as
// Q5_K or Q6_K: wm is then an int8 copy whose file blocks a GPU lane can multiply natively (KQuantReader). rowSrc(r) is
// destination row r's element offset in the tensor, as q4kMat takes it. A source kquantServes rejects is not recorded. The
// record is metadata only; nothing is copied.
//
// A tensor of 110 bytes per 256 weights is recorded as "iq3s" without a location: Q3_K blocks have the same size, and only the
// file's header tells them apart. LocateIQ3S, run once the load has the file's path, keeps the ones the header calls IQ3_S
// and drops the rest.
func (w *Weights) NoteKQuant(g *gguf.GGUFFile, name string, wm linalg.WeightMat, in int, rowSrc func(r int) int) {
	w.noteKQuant(g, name, wm, in, rowSrc, [3]int{})
}

// NoteKQuantTiled is NoteKQuant for a Q4_K tensor whose int8 copy un-tiled its columns by V head (a Qwen3.5 DeltaNet out_proj,
// tile = {numKHeads, numVPerK, headDim}): it records the file's Q4_K blocks with the tiling, so a lane that uploads them feeds
// the weight its input in the file's column order (KQuantSrc.ColTile). A tensor stored as anything else is not recorded.
func (w *Weights) NoteKQuantTiled(g *gguf.GGUFFile, name string, wm linalg.WeightMat, in int, rowSrc func(r int) int, tile [3]int) {
	w.noteKQuant(g, name, wm, in, rowSrc, tile)
}

func (w *Weights) noteKQuant(g *gguf.GGUFFile, name string, wm linalg.WeightMat, in int, rowSrc func(r int) int, tile [3]int) {
	q8, sc, _, ok := wm.Int8()
	if !ok || len(q8) == 0 || wm.Cols() != in {
		return
	}
	kind, bb := "", int64(0)
	var dims []int
	if tile != ([3]int{}) {
		// Only a tiled out_proj records Q4_K: every other Q4_K tensor a q4k load keeps as its own blocks already.
		d, _, ok, err := g.Q4KRaw(name)
		if err != nil || !ok || tile[2]%32 != 0 {
			return
		}
		kind, dims, bb = "q4k", d, 144
	} else {
		for k, get := range map[string]func(string) ([]int, []byte, bool, error){"q5k": g.Q5KRaw, "q6k": g.Q6KRaw} {
			if d, _, ok, err := get(name); err == nil && ok {
				kind, dims, bb = k, d, map[string]int64{"q5k": 176, "q6k": 210}[k]
			}
		}
	}
	if kind == "" {
		d, _ := g.Dims(name)
		if n, _ := g.TensorBytes(name); !archparts.IQ3SCandidate(d, n) {
			return // another type: no row map is built for it
		}
		kind, dims, bb = "iq3s", d, int64(archparts.KQuantBlockBytes("iq3s"))
	}
	start, perm := archparts.KQuantRows(wm.Rows(), in, rowSrc)
	src := archparts.KQuantSrc{Tensor: name, Kind: kind, Start: start, Perm: perm, ColTile: tile}
	if kind == "iq3s" {
		src.Dims = dims
	}
	if !archparts.KQuantServes(dims, true, wm.Cols(), src, wm.Rows()) {
		return
	}
	src.Int8Bytes, src.NativeBytes = int64(len(q8))+4*int64(len(sc)), int64(wm.Rows())*int64(in/256)*bb
	archparts.KQuantMu.Lock()
	defer archparts.KQuantMu.Unlock()
	if w.KQuant == nil {
		w.KQuant = map[*int8]archparts.KQuantSrc{}
	}
	w.KQuant[unsafe.SliceData(q8)] = src
}

// LocateIQ3S settles the load's "iq3s" records once found reads where its files put their IQ3_S tensors
// (archparts.LocateIQ3S). A load that never calls it (one from bytes) keeps them unlocated, and no lane takes those.
func (w *Weights) LocateIQ3S(found func(name string) (string, int64, bool)) {
	archparts.LocateIQ3S(w.KQuant, found)
}

// KQuantOf is wm's recorded source, when it has one.
func (w *Weights) KQuantOf(wm *linalg.WeightMat) (archparts.KQuantSrc, bool) {
	q8, _, _, ok := wm.Int8()
	if !ok || len(q8) == 0 {
		return archparts.KQuantSrc{}, false
	}
	s, ok := w.KQuant[unsafe.SliceData(q8)]
	return s, ok
}
