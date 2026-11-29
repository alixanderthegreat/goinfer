//go:build cuda

package cuda

import (
	"fmt"
	"runtime"
	"sync"

	"github.com/townsendmerino/aikit/linalg"
	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/logs"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
)

// The MTP head's draft LM head. Each draft step ends in the LM head, and an int4 load keeps that table at int8 (the embedding pin), so
// on a big-vocab model the head is most of a step: Qwen3.8-27B's 248k x 5120 table is 1.27 GB, about 3 ms of a 4 ms step. A draft
// needs no exactness (the target's verify, which keeps the int8 head, decides every token), so the head drafts through an int4 copy
// of its own, half the bytes, when its device has room for it beside a margin; otherwise it reads the target's, as before.

// draftHeadMargin is what the draft head leaves free on its device: room for the allocations a long context makes after the build.
const draftHeadMargin = 1 << 30

// draftHeadFreeVRAM is the draft head's free-VRAM probe, a variable so a test can stand in a card with no room.
var draftHeadFreeVRAM = func(r *cudaResident) (uint64, error) { return cudaFreeVRAM(r) }

// draftHeadInt4Bytes is what an int4 copy of an n x k table takes on the device: the nibbles and an f16 scale per 32.
func draftHeadInt4Bytes(n, k int) int64 { return int64(n)*int64(k)/2 + int64(n)*int64(k/32)*2 }

// attachDraftHead gives the head an int4 copy of the target's int8 LM head to draft through, when its device has the room. It
// returns why the head keeps the target's, "" when it took a copy of its own.
func (h *cudaMTP) attachDraftHead(w *darch.Weights, target *cudaResident) string {
	r := h.r
	src := &w.LMHead
	if src.Rows() == 0 {
		src = &w.Embed // tied embeddings
	}
	n, k := src.Rows(), src.Cols()
	switch {
	case target.lmW.kind != "int8":
		return fmt.Sprintf("the LM head is %s already", target.lmW.kind)
	case src.Kind() != "int8" || k%32 != 0:
		return fmt.Sprintf("the host table is %s with %d columns", src.Kind(), k)
	}
	need := draftHeadInt4Bytes(n, k)
	var free uint64
	var ferr error
	if err := r.do(func() error { free, ferr = draftHeadFreeVRAM(r); return nil }); err != nil {
		return err.Error()
	}
	if ferr != nil {
		return "free VRAM unreadable: " + ferr.Error()
	}
	if int64(free) < need+draftHeadMargin {
		return fmt.Sprintf("%.0f MiB free, the copy needs %.0f MiB beside a %.0f MiB margin", mib(int64(free)), mib(need), mib(draftHeadMargin))
	}
	q := draftHeadInt4(src)
	pw, err := planWeight(&q)
	if err != nil {
		return err.Error()
	}
	shared := r.lmW
	before := r.setupErr
	err = r.doOn(mem.LineCompanion, func() (e error) {
		defer func() {
			if v := recover(); v != nil {
				if !mem.DeviceAllocFailed(v) {
					panic(v)
				}
				e = fmt.Errorf("allocation failed: %v", v)
			}
		}()
		r.lmW = r.upW(pw)
		return r.stream.Sync()
	})
	if err == nil && r.setupErr != before {
		err = r.setupErr
	}
	if err != nil {
		r.lmW, r.setupErr = shared, before
		return err.Error()
	}
	return ""
}

// logDraftHead attaches the draft head and logs which LM head the head drafts through.
func (h *cudaMTP) logDraftHead(w *darch.Weights, target *cudaResident) {
	src := &w.LMHead
	if src.Rows() == 0 {
		src = &w.Embed
	}
	logs.InfoText(draftHeadLine(h.attachDraftHead(w, target), src.Rows(), src.Cols()))
}

// draftHeadInt4 quantizes an int8 table to int4 in groups of 32, row by row, so the host never holds it in f32.
func draftHeadInt4(src *linalg.WeightMat) linalg.WeightMat {
	n, k := src.Rows(), src.Cols()
	const group = 32
	bpr, gpr := k/2, k/group
	packed := make([]byte, n*bpr)
	scales := make([]float32, n*gpr)
	workers := max(1, min(runtime.NumCPU(), 16))
	var wg sync.WaitGroup
	for wkr := range workers {
		wg.Go(func() {
			row := make([]float32, k)
			for i := wkr; i < n; i += workers {
				src.Row(i, row)
				linalg.QuantizeGroupInt4Row(row, k, group, packed[i*bpr:(i+1)*bpr], scales[i*gpr:(i+1)*gpr])
			}
		})
	}
	wg.Wait()
	q, ok := linalg.WrapInt4(packed, linalg.F32ToF16Scales(scales), n, k, group, linalg.LayoutCanonical)
	if !ok {
		panic("cuda mtp: WrapInt4 declined the canonical layout")
	}
	return q
}

// draftHeadLine is what the build logs for the draft head.
func draftHeadLine(why string, n, k int) string {
	if why == "" {
		return fmt.Sprintf("cuda mtp: drafting through an int4 copy of the LM head (%.0f MiB); the verify keeps the int8 head\n", mib(draftHeadInt4Bytes(n, k)))
	}
	return fmt.Sprintf("cuda mtp: drafting through the target's LM head (%s)\n", why)
}
