//go:build cuda && goinfer_testhooks

package cuda

import (
	"math"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/decoder"
)

// loadQwen4Cache loads one of the tiny Qwen4-MoE fixtures as a CUDA resident at int4, with the expert cache at slots slots (0 for
// the fully resident control arm) and, under it, the CPU computing the misses when cpuMisses is set.
func loadQwen4Cache(t *testing.T, fixture string, micro bool, slots int, cpuMisses bool) (*decoder.Model, *cudaResident) {
	t.Helper()
	src := "../../decoder/testdata/" + fixture
	if _, err := os.Stat(src + "/model.safetensors"); err != nil {
		t.Skipf("no qwen4_moe fixture at %s: %v", src, err)
	}
	dir := t.TempDir()
	var err error
	if micro {
		err = qwen4RelayoutMicroCUDA(src, dir)
	} else {
		err = os.CopyFS(dir, os.DirFS(src))
	}
	if err != nil {
		t.Fatal(err)
	}
	m, err := decoder.Load(dir, decoder.Options{Backend: "cuda", Quant: "int4", ResidentContext: 512,
		MoECacheExperts: slots > 0, MoECacheSlots: slots, MoECPUMisses: cpuMisses})
	if err != nil {
		t.Fatal(err)
	}
	r := mustResident(t, m)
	if slots > 0 {
		// Not engaging the cache would compare the resident path with itself (gemma4_moe_cache_test's tautology guard).
		if !r.cacheExperts || r.cacheSlots != slots {
			m.Close()
			t.Fatalf("asked for the expert cache at %d slots; the resident has cacheExperts=%v at %d slots", slots, r.cacheExperts, r.cacheSlots)
		}
		if cpuMisses && !r.cpu.on {
			m.Close()
			t.Fatal("asked for --moe-cpu-misses; the resident did not turn it on")
		}
	}
	return m, r
}

// qwen4CacheRun decodes n tokens one row at a time from position 0 and returns every row's logits.
func qwen4CacheRun(t *testing.T, m *decoder.Model, r *cudaResident, n int) [][]float32 {
	t.Helper()
	_, _, _, _, _, _, vocab := m.Dims()
	out := make([][]float32, n)
	for i := range n {
		l, err := r.Forward(m.EmbedResidentForTest((i*131+7)%vocab), i)
		if err != nil {
			t.Fatalf("forward pos %d: %v", i, err)
		}
		out[i] = slices.Clone(l)
	}
	return out
}

// TestQwen4_cacheExpertsBitExact holds Qwen4-MoE's routed experts read through the expert cache (qwen4ExpertsCached) to the fully
// resident path, bit for bit, on both tiny fixtures (4 experts, top 2): at 2 slots every routed expert is copied in on every token,
// at 3 the cache keeps one across tokens and evicts. Under the cache the batched prefill declines and says why.
func TestQwen4_cacheExpertsBitExact(t *testing.T) {
	requireCUDADevice(t)
	const n = 40
	for _, fx := range []struct {
		name  string
		micro bool
	}{{"qwen4-moe-tiny", false}, {"qwen4_moe-tiny", true}} {
		t.Run(fx.name, func(t *testing.T) {
			m0, r0 := loadQwen4Cache(t, fx.name, fx.micro, 0, false)
			want := qwen4CacheRun(t, m0, r0, n)
			m0.Close()
			for _, slots := range []int{2, 3} {
				m, r := loadQwen4Cache(t, fx.name, fx.micro, slots, false)
				got := qwen4CacheRun(t, m, r, n)
				stats, _ := m.ExpertCacheStats()
				batched, why := r.PrefillPath()
				m.Close()
				if stats.Misses == 0 {
					t.Fatalf("%d slots: no expert was copied in: the cache did not run", slots)
				}
				if slots == 3 && stats.Hits == 0 {
					t.Fatalf("3 slots: no hit, so nothing was reused across tokens")
				}
				for i := range want {
					for j := range want[i] {
						if got[i][j] != want[i][j] {
							t.Fatalf("%d slots, pos %d logit %d: cached %.9g, resident %.9g", slots, i, j, got[i][j], want[i][j])
						}
					}
				}
				if batched || !strings.Contains(why, "expert cache") {
					t.Errorf("%d slots: PrefillPath = %v, %q; want the expert cache's decline", slots, batched, why)
				}
				t.Logf("%d slots: %d rows bit-identical to the resident path (%d hits, %d misses)", slots, n, stats.Hits, stats.Misses)
			}
		})
	}
}

// TestQwen4_cacheCPUMisses: with --moe-cpu-misses the CPU computes the misses, rounding its sums its own way, so the logits are held
// near the resident path's (cosine, and the argmax of each row), not to its bits; and the CPU must have computed some.
func TestQwen4_cacheCPUMisses(t *testing.T) {
	requireCUDADevice(t)
	const n = 40
	m0, r0 := loadQwen4Cache(t, "qwen4-moe-tiny", false, 0, false)
	want := qwen4CacheRun(t, m0, r0, n)
	m0.Close()
	m, r := loadQwen4Cache(t, "qwen4-moe-tiny", false, 2, true)
	got := qwen4CacheRun(t, m, r, n)
	cpuExperts := r.cpu.experts
	m.Close()
	if cpuExperts == 0 {
		t.Fatal("the CPU computed no expert")
	}
	same := 0
	for i := range want {
		var dot, a, b float64
		for j := range want[i] {
			dot += float64(want[i][j]) * float64(got[i][j])
			a += float64(want[i][j]) * float64(want[i][j])
			b += float64(got[i][j]) * float64(got[i][j])
		}
		if c := dot / math.Sqrt(a*b); c < 0.999 {
			t.Errorf("pos %d: cosine %.6f to the resident path", i, c)
		}
		if argmaxF32(got[i]) == argmaxF32(want[i]) {
			same++
		}
	}
	if same < n-2 {
		t.Errorf("argmax equal at %d of %d rows", same, n)
	}
	t.Logf("CPU computed %d experts; argmax equal at %d of %d rows", cpuExperts, same, n)
}
