//go:build cuda

package eg2cuda

import (
	"os"
	"path/filepath"
	"testing"

	gc "github.com/eitamring/gocudrv/cuda"

	"github.com/townsendmerino/goinfer/backend/cuda/internal/towers"
	"github.com/townsendmerino/goinfer/embeddinggemma2"
)

// testPTX reads the tower modules from backend/cuda/testdata, as the towers package's tests do.
func testPTX(t testing.TB) towers.PTX {
	t.Helper()
	must := func(name string) []byte {
		b, err := os.ReadFile(filepath.Join("..", "..", "testdata", name))
		if err != nil {
			t.Fatalf("PTX: %v", err)
		}
		return b
	}
	return towers.PTX{TowerBase: must("tower_base.ptx"), TowerAttnSeg: must("tower_attn_seg.ptx"), AttnFusedVit: must("attn_fused_vit.ptx"),
		AttnImgPrefill: must("attn_img_prefill.ptx"), AudioEncoder: must("audio_encoder.ptx"), GeluQuant: must("gelu_quant.ptx"),
		GemvW8Batched: must("gemv_w8a8_batched.ptx"), LayernormQuant: must("layernorm_quant.ptx"),
		PrefillBatched: must("prefill_batched.ptx")}
}

// requireDevice skips a test that needs a CUDA device on a machine without one (CI builds and vets under -tags cuda with no
// driver).
func requireDevice(t testing.TB) {
	t.Helper()
	if err := gc.Init(); err != nil {
		t.Skipf("cuInit: %v", err)
	}
	if _, err := gc.GetDevice(0); err != nil {
		t.Skipf("no device: %v", err)
	}
}

// register makes "cuda" an accelerator the encoder can take in this test binary, as backend/cuda does in production.
func register(t testing.TB) {
	ptx := testPTX(t)
	if !hasAccel("cuda") {
		embeddinggemma2.RegisterAccelerator("cuda", func(m *embeddinggemma2.Model) (embeddinggemma2.Accelerator, error) {
			return New(m, ptx)
		})
	}
}

func hasAccel(name string) bool {
	for _, n := range embeddinggemma2.Accelerators() {
		if n == name {
			return true
		}
	}
	return false
}
