//go:build cuda

package cuda

// bindQ4KTC binds gemm_q4k_tc80's token tiles when GOINFER_CUDA_Q4K_TC asks (q4kTC) on a per-32 load: the q4k GEMM on the tensor
// cores for an ordinary prompt's prefill passes (choosePassKernels). An sm_75 device fails to compile the compute_80 module, and a
// partial load is no load: either way the tiles stay zero and every q4k pass keeps the exact rows GEMV.
func (r *cudaResident) bindQ4KTC() {
	if !r.q4kTC || !r.actG32 {
		return
	}
	mod, e := r.dev.CompileLibrary(gemmQ4KTC80PTX)
	if e != nil {
		return
	}
	tiles := []struct {
		dst  *Pipeline
		name string
	}{{&r.bQ4KTC16, "gemm_q4k_tc80_bm16"}, {&r.bQ4KTC32, "gemm_q4k_tc80_bm32"}, {&r.bQ4KTC64, "gemm_q4k_tc80_bm64"}}
	for _, t := range tiles {
		pl, e := r.dev.NewComputePipeline(mod, t.name)
		if e != nil {
			r.bQ4KTC16, r.bQ4KTC32, r.bQ4KTC64 = Pipeline{}, Pipeline{}, Pipeline{}
			return
		}
		*t.dst = pl
	}
}
