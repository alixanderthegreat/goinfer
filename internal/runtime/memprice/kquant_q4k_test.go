package memprice

import (
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
)

// TestLaneTakesQ4KOnlyTiled: CUDA's q4k lane takes a Q4_K source only as a tiled DeltaNet out_proj (KQuantSrc.ColTile, recorded
// by NoteKQuantTiled under GOINFER_CUDA_Q4K_NATIVE_SSM_OUT); every other Q4_K tensor a q4k load keeps as its own blocks already,
// and Metal's lane has no tiled-input path.
func TestLaneTakesQ4KOnlyTiled(t *testing.T) {
	tiled := archparts.KQuantSrc{Kind: "q4k", ColTile: [3]int{16, 3, 128}}
	plain := archparts.KQuantSrc{Kind: "q4k"}
	if !laneTakes("cuda", tiled) {
		t.Error("cuda refused a tiled Q4_K out_proj")
	}
	if laneTakes("cuda", plain) {
		t.Error("cuda took an untiled Q4_K source")
	}
	if laneTakes("metal", tiled) {
		t.Error("metal took a tiled Q4_K source")
	}
	if archparts.KQuantBlockBytes("q4k") != 144 {
		t.Errorf("q4k block bytes %d, want 144", archparts.KQuantBlockBytes("q4k"))
	}
}
