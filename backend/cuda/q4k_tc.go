//go:build cuda

package cuda

// bindQ4KTC binds gemm_q4k_tc80's token tiles when GOINFER_CUDA_Q4K_TC asks (q4kTC) on a per-32 load: the q4k GEMM on the tensor
// cores for an ordinary prompt's prefill passes (choosePassKernels). A device below compute 8.0 is not asked to JIT the
// compute_80 module (as tc80Module), and a partial load is no load: either way the tiles stay zero and every q4k pass keeps
// the exact rows GEMV.
func (r *cudaResident) bindQ4KTC() {
	if !r.q4kTC || !r.actG32 || !r.computeAtLeast(8, 0) {
		return
	}
	mod, e := r.dev.CompileLibrary(gemmQ4KTC80PTX)
	if e != nil {
		return
	}
	tiles := []struct {
		dst  *Pipeline
		name string
		// The 64-token tile is gemm_q4k_tc80v5: v1's fold to the bit, its staging double-buffered (cp.async), at 150 registers and
		// 30 KB of shared memory (v1 and v2: 255 and ~40 KB), so three blocks a SM: at a 256-row pass on a 27B's shapes 15-35%
		// faster than v1 (TestQ4KTC80v2_matchesV1). At 16 and 32 tokens v1 stays: it was as fast or faster.
	}{{&r.bQ4KTC16, "gemm_q4k_tc80_bm16"}, {&r.bQ4KTC32, "gemm_q4k_tc80_bm32"}, {&r.bQ4KTC64, "gemm_q4k_tc80v5_bm64"}}
	for _, t := range tiles {
		pl, e := r.dev.NewComputePipeline(mod, t.name)
		if e != nil {
			r.bQ4KTC16, r.bQ4KTC32, r.bQ4KTC64 = Pipeline{}, Pipeline{}, Pipeline{}
			return
		}
		*t.dst = pl
	}
	// The int8 twin, for a per-32 load's int8 weights (a tensor the GGUF stores in a type the q4k lane does not keep natively).
	w8 := []struct {
		dst  *Pipeline
		name string
	}{{&r.bW8TC16, "gemm_w8a8_g32_tc80_bm16"}, {&r.bW8TC32, "gemm_w8a8_g32_tc80_bm32"}, {&r.bW8TC64, "gemm_w8a8_g32_tc80_bm64"}}
	for _, t := range w8 {
		pl, e := r.dev.NewComputePipeline(mod, t.name)
		if e != nil {
			r.bW8TC16, r.bW8TC32, r.bW8TC64 = Pipeline{}, Pipeline{}, Pipeline{}
			return
		}
		*t.dst = pl
	}
	// And the IQ3_S one, for the file's own IQ3_S blocks on the per-32 lane.
	iq := []struct {
		dst  *Pipeline
		name string
	}{{&r.bIQ3STC16, "gemm_iq3s_tc80_bm16"}, {&r.bIQ3STC32, "gemm_iq3s_tc80_bm32"}, {&r.bIQ3STC64, "gemm_iq3s_tc80_bm64"}}
	for _, t := range iq {
		pl, e := r.dev.NewComputePipeline(mod, t.name)
		if e != nil {
			r.bIQ3STC16, r.bIQ3STC32, r.bIQ3STC64 = Pipeline{}, Pipeline{}, Pipeline{}
			return
		}
		*t.dst = pl
	}
}
