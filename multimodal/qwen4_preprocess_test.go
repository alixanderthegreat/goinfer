package multimodal

import (
	"compress/gzip"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"
)

// qwen4VLFixture is the micro Qwen4-MoE image checkpoint (scripts/qwen4/pin_micro_vision.py), whose preprocessor_config.json
// has the released checkpoint's form (Qwen2VLImageProcessorFast, size.shortest_edge/longest_edge, mean = std = 0.5) with a
// micro pixel budget.
const qwen4VLFixture = "../decoder/testdata/qwen4_moe-vl-tiny"

// TestQwen4Preprocess_matchesProcessor: the Qwen3.5 preprocessing serves qwen4_moe as it stands. For the grid-aligned image
// the resize is the identity and pixel_values are bit-exact to transformers' processor (the torchvision backend the
// checkpoint names); for the image over the budget the grid is exact and the bicubic resize lands within one 8-bit level of
// both of transformers' backends.
func TestQwen4Preprocess_matchesProcessor(t *testing.T) {
	f, err := os.Open(filepath.Join(qwen4VLFixture, "golden.json.gz"))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	gz, err := gzip.NewReader(f)
	if err != nil {
		t.Fatal(err)
	}
	var g struct {
		GridTHW      [][3]int  `json:"grid_thw"`
		PixelValues  []float32 `json:"pixel_values"`
		LargeGridTHW [][3]int  `json:"large_grid_thw"`
		LargePV      []float32 `json:"large_pixel_values"`
		LargePVPil   []float32 `json:"large_pixel_values_pil"`
	}
	if err := json.NewDecoder(gz).Decode(&g); err != nil {
		t.Fatal(err)
	}
	cfg, err := LoadQwen3PreprocessConfig(qwen4VLFixture)
	if err != nil {
		t.Fatal(err)
	}
	if cfg.PatchSize != 16 || cfg.MinPixels != 4096 || cfg.MaxPixels != 16384 || !cfg.FusedNormalize {
		t.Fatalf("preprocess config %+v: want patch 16, pixels [4096, 16384], the fused normalize", cfg)
	}
	img, err := os.ReadFile(filepath.Join(qwen4VLFixture, "image.png"))
	if err != nil {
		t.Fatal(err)
	}
	pv, grid, err := QwenPreprocess(img, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if grid != g.GridTHW[0] || len(pv) != len(g.PixelValues) {
		t.Fatalf("grid %v with %d values, transformers %v with %d", grid, len(pv), g.GridTHW[0], len(g.PixelValues))
	}
	for i := range pv {
		if math.Float32bits(pv[i]) != math.Float32bits(g.PixelValues[i]) {
			t.Fatalf("pixel_values[%d] = %v, transformers %v (the aligned image must match bit for bit)", i, pv[i], g.PixelValues[i])
		}
	}

	img, err = os.ReadFile(filepath.Join(qwen4VLFixture, "image_large.png"))
	if err != nil {
		t.Fatal(err)
	}
	pv, grid, err = QwenPreprocess(img, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if grid != g.LargeGridTHW[0] || len(pv) != len(g.LargePV) || len(pv) != len(g.LargePVPil) {
		t.Fatalf("resized grid %v with %d values, transformers %v with %d", grid, len(pv), g.LargeGridTHW[0], len(g.LargePV))
	}
	// One 8-bit level is 2/255 after the normalize; the resize is held to one level, its mean far under one.
	for _, ref := range []struct {
		name string
		want []float32
	}{{"torchvision", g.LargePV}, {"Pillow", g.LargePVPil}} {
		var maxAbs, sum float64
		for i := range pv {
			d := math.Abs(float64(pv[i] - ref.want[i]))
			maxAbs, sum = max(maxAbs, d), sum+d
		}
		mean := sum / float64(len(pv))
		t.Logf("resize vs transformers' %s backend: max|diff| %.4f, mean %.5f (one level is %.4f)", ref.name, maxAbs, mean, 2.0/255)
		if maxAbs > 1.0001*2.0/255 || mean > 0.05*2.0/255 {
			t.Errorf("resize vs %s: max|diff| %.4f, mean %.5f", ref.name, maxAbs, mean)
		}
	}
}
