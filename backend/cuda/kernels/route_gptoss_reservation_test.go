//go:build cuda

package kernels

import (
	"testing"

	gpu "github.com/townsendmerino/goinfer/backend/cuda/internal/gpudev"
)

// TestRouteGptOssIsTheRouterPool holds payRoutePool's premise. Of the routers only route_gptoss declares per-thread local memory,
// so its first launch reserves the pool, and forcing it before the expert cache is sized (G-13(b)) leaves nothing for a later
// launch to take. moe_route, launched first as the resident launches it, must take nothing; route_gptoss's first launch after it
// must take the pool; and once it is forced, a launch shaped like a real gpt-oss-20b token (nE=32, k=4) must cost nothing.
//
// The reservation belongs to the context, so this measures only if nothing earlier in the process launched route_gptoss. Run it
// alone.
func TestRouteGptOssIsTheRouterPool(t *testing.T) {
	dev, err := CreateSystemDefaultDevice()
	if err != nil {
		t.Skipf("no CUDA device: %v", err)
	}
	read := func() int64 {
		f, _, e := dev.Context().MemInfo()
		if e != nil {
			t.Fatalf("MemInfo: %v", e)
		}
		return int64(f)
	}
	pipe := func(ptx []byte, name string) Pipeline {
		mod, e := dev.CompileLibrary(ptx)
		if e != nil {
			t.Fatalf("CompileLibrary for %s: %v", name, e)
		}
		p, e := dev.NewComputePipeline(mod, name)
		if e != nil {
			t.Fatalf("NewComputePipeline(%s): %v", name, e)
		}
		return p
	}
	fRoute := pipe(moePTXOrOverride(), "moe_route")
	fGptOss := pipe(gptOssActPTX, "route_gptoss")
	q := dev.NewCommandQueue()
	one := LaunchConfig{GridX: 1, GridY: 1, GridZ: 1, BlockX: 1, BlockY: 1, BlockZ: 1}
	cost := func(what string, launch func() error) int64 {
		before := read()
		if e := launch(); e != nil {
			t.Fatalf("%s: launch: %v", what, e)
		}
		if e := q.Sync(); e != nil {
			t.Fatalf("%s: sync: %v", what, e)
		}
		c := before - read()
		t.Logf("  %-44s cost %11d B (%.1f MiB)", what, c, float64(c)/(1<<20))
		return c
	}
	logits, bias := afn(dev, 32), afn(dev, 32)
	idx, wgt := aun(dev, 4), afn(dev, 4)
	gptOss := func(nE, k int32) func() error {
		return func() error {
			return q.Launch(fGptOss, one, Arg(logits), Arg(bias), Arg(idx), Arg(wgt),
				gpu.ArgValue(nE), gpu.ArgValue(k))
		}
	}

	route := cost("moe_route, 256 threads (shared scratch only)", func() error {
		return q.Launch(fRoute, LaunchConfig{GridX: 1, GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
			Arg(logits), Arg(logits), Arg(idx), Arg(wgt),
			gpu.ArgValue(int32(32)), gpu.ArgValue(int32(4)), gpu.ArgValue(int32(0)),
			gpu.ArgValue(int32(1)), gpu.ArgValue(float32(1)),
			gpu.ArgValue(int32(1)), gpu.ArgValue(int32(1)))
	})
	pool := cost("route_gptoss, first launch (the pool)", gptOss(1, 1))
	if pool == 0 {
		t.Skipf("could not evaluate: the local-memory pool was already reserved before this test ran, "+
			"so route_gptoss's first launch read 0 B. Run it alone (-run '^%s$').", t.Name())
	}
	onToken := cost("route_gptoss at nE=32 k=4, forced", gptOss(32, 4))

	if route != 0 {
		t.Errorf("moe_route's first launch took %d B: it declares no local memory, and payRoutePool pays no pool for it", route)
	}
	if pool < 0 {
		t.Errorf("route_gptoss's first launch read %d B, a release, not a reservation: the instrument is not measuring a pool", pool)
	}
	if onToken != 0 {
		t.Errorf("with route_gptoss forced, a gpt-oss-shaped launch still took %d B: forcing it does not cover the pool, so "+
			"the expert cache would be sized against memory about to be taken", onToken)
	}
}
