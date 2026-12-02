package arch

import (
	"errors"
	"fmt"
	"runtime"
	"sync"
	"sync/atomic"
	"weak"
)

// ErrHostReleased is what a CPU forward over a released model returns (wrapped with the reason): the per-layer matrices it
// would read are gone.
var ErrHostReleased = errors.New("the host copy of the layer weights was released after the resident build (GOINFER_RESIDENT_RELEASE_HOST); " +
	"this call needs the CPU forward")

// The models whose host layer matrices were dropped (internal/runtime/hostrelease) are recorded here, off the struct: the CPU
// price counts unsafe.Sizeof(Weights), so a field would move every model's priced size, released or not. An entry goes when
// its Weights is collected.
var (
	hostReleases    sync.Map // weak.Pointer[Weights] -> hostRelease
	anyHostReleased atomic.Bool
)

type hostRelease struct {
	why        string
	denseBytes int64
}

// MarkHostReleased records that w's per-layer matrices were dropped, why, and the dense footprint from before the drop, which
// the price reports from then on.
func (w *Weights) MarkHostReleased(why string, denseBytes int64) {
	k := weak.Make(w)
	hostReleases.Store(k, hostRelease{why, denseBytes})
	anyHostReleased.Store(true)
	runtime.AddCleanup(w, func(k weak.Pointer[Weights]) { hostReleases.Delete(k) }, k)
}

// HostRelease is why w's per-layer matrices were dropped and the dense footprint recorded then; ok is false while the host
// copy is kept.
func (w *Weights) HostRelease() (why string, denseBytes int64, ok bool) {
	if w == nil || !anyHostReleased.Load() {
		return "", 0, false
	}
	v, ok := hostReleases.Load(weak.Make(w))
	if !ok {
		return "", 0, false
	}
	r := v.(hostRelease)
	return r.why, r.denseBytes, true
}

// Released is ErrHostReleased wrapped with why the host copy went, or nil while it is kept.
func (w *Weights) Released() error {
	if why, _, ok := w.HostRelease(); ok {
		return fmt.Errorf("%w: %s", ErrHostReleased, why)
	}
	return nil
}
