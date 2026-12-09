//go:build cuda && goinfer_testhooks

package cuda

import (
	"context"
	"fmt"
	"os"
	"testing"

	gc "github.com/eitamring/gocudrv/cuda"
	"github.com/townsendmerino/goinfer/decoder"
)

// TestKSH6C_moeModelPaysItsPool is H6C-S5: a MoE resident built with the startup self-test skipped takes, while serving, nothing the
// fit check did not see beyond the deferred local-memory pool its kernels reserve on first launch. Its router, moe_route, reserves
// none, so no warm-up pays a pool for it (payRoutePool pays route_gptoss's, on gpt-oss only); the kernels left declare at most
// maxDeferredLocal bytes a thread (TestKernelLocalMemoryCensus pins them), which bounds what serving may take. qwen35-tiny (DeltaNet
// and MoE) is loaded through decoder.Load, then one prefill and 8 decode tokens. It must run in its own process: the context keeps
// a pool once it is reserved.
func TestKSH6C_moeModelPaysItsPool(t *testing.T) {
	const base = "../../testdata/qwen35-tiny"
	requireDeviceAndFixture(t, base)
	if os.Getenv("KSH6C_S5") == "" {
		t.Skip("set KSH6C_S5=1 (it needs a fresh process: the context keeps the pool once paid)")
	}
	deferredBound := func() int64 {
		dev, err := CreateSystemDefaultDevice()
		if err != nil {
			t.Fatalf("device: %v", err)
		}
		defer dev.ReleaseObjects() // released before the load: a held handle would keep the primary context alive across it
		raw := dev.Context().Device()
		sms, e1 := raw.Attribute(gc.DeviceAttributeMultiprocessorCount)
		maxT, e2 := raw.Attribute(gc.DeviceAttributeMaxThreadsPerMultiprocessor)
		if e1 != nil || e2 != nil {
			t.Fatalf("device attributes: %v, %v", e1, e2)
		}
		return int64(maxDeferredLocal)*int64(sms)*int64(maxT) + 2<<20
	}()
	decoder.SkipSelfTests() // the probe's MoE fixture would reserve the pool first
	// A short-lived device per reading (decoder.FreeBytesFor): a held handle would keep the primary context alive across the load.
	free := func() int64 {
		f, ok := decoder.FreeBytesFor("cuda")
		if !ok {
			t.Fatal("no free-VRAM reading")
		}
		return f
	}
	var beforeWarm, fitFree int64
	saved := cudaFreeVRAM
	cudaFreeVRAM = func(r *cudaResident) (uint64, error) {
		f, e := saved(r)
		if fitFree == 0 {
			fitFree = int64(f)
		}
		return f, e
	}
	beforeWarm = free()
	m, err := decoder.Load(base, decoder.Options{Backend: "cuda", Quant: "int4"})
	cudaFreeVRAM = saved
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	r, ok := m.ResidentForwardForTest().(*cudaResident)
	if !ok || !r.moe {
		t.Fatalf("not a MoE CUDA resident: %s", m.ResidentDecline())
	}
	loaded := free()
	ids := make([]int, 40)
	for i := range ids {
		ids[i] = 3 + i%50
	}
	ch, g := m.Generate(context.Background(), ids, 8, decoder.SamplingParams{})
	for range ch {
	}
	if err := g.Err(); err != nil {
		t.Fatalf("generate: %v", err)
	}
	after := free()
	mib := func(b int64) float64 { return float64(b) / (1 << 20) }
	fmt.Fprintf(os.Stderr, "[H6C-S5] free %.1f MiB before the load, %.1f at the fit check, %.1f at the end of the load, %.1f after a prefill and 8 tokens: the drop across serving %.1f MiB (bound %.1f)\n",
		mib(beforeWarm), mib(fitFree), mib(loaded), mib(after), mib(loaded-after), mib(deferredBound))
	if drop := loaded - after; drop > deferredBound {
		t.Errorf("serving took %.1f MiB the fit check did not see, more than the %.1f MiB the kernels' deferred pool can reserve "+
			"(%d B a thread at full occupancy, plus 2 MiB): a pool larger than the census's pins was reserved after the fit check",
			mib(drop), mib(deferredBound), maxDeferredLocal)
	}
}
