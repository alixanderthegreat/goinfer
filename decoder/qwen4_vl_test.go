package decoder

import (
	"compress/gzip"
	"context"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/rope"
	"github.com/townsendmerino/goinfer/internal/runtime/sampling"
	"github.com/townsendmerino/goinfer/internal/vision"
)

// qwen4VLDir is the micro Qwen4-MoE image checkpoint (scripts/qwen4/pin_micro_vision.py): pin_micro.py's text model under a
// two-block qwen4_moe_vision tower, and transformers' outputs for one image inside a 42-token prompt.
const qwen4VLDir = "testdata/qwen4_moe-vl-tiny"

// qwen4VLGolden is the golden's layout (the generator's header says what each field holds).
type qwen4VLGolden struct {
	InputIDs           []int       `json:"input_ids"`
	ImageToken         int         `json:"image_token_id"`
	ImageStart         int         `json:"image_token_start"`
	NImageTokens       int         `json:"n_image_tokens"`
	GridTHW            [][3]int    `json:"grid_thw"`
	PixelValues        []float32   `json:"pixel_values"`
	VisionRows         []int       `json:"vision_rows"`
	VisionHidden       [][]float32 `json:"vision_hidden"`
	ImageFeatures      [][]float32 `json:"image_features"`
	PositionIDs        [][]int     `json:"position_ids"`
	RopeDelta          int         `json:"rope_delta"`
	Logits             [][]float32 `json:"logits"`
	Continuation       []int       `json:"continuation"`
	ContinuationLogits [][]float32 `json:"continuation_logits"`
	CachedMaxAbsDiff   float64     `json:"cached_max_abs_diff"`
}

func readQwen4VLGolden(t *testing.T) qwen4VLGolden {
	t.Helper()
	var g qwen4VLGolden
	f, err := os.Open(filepath.Join(qwen4VLDir, "golden.json.gz"))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	gz, err := gzip.NewReader(f)
	if err != nil {
		t.Fatal(err)
	}
	if err := json.NewDecoder(gz).Decode(&g); err != nil {
		t.Fatal(err)
	}
	if len(g.InputIDs) != 42 || g.NImageTokens != 12 || len(g.ImageFeatures) != g.NImageTokens || len(g.Logits) != len(g.InputIDs) ||
		len(g.Continuation) != len(g.ContinuationLogits) || g.CachedMaxAbsDiff > 1e-4 {
		t.Fatalf("golden layout: %d tokens, %d image tokens, %d feature rows, %d logit rows, cached diff %g", len(g.InputIDs),
			g.NImageTokens, len(g.ImageFeatures), len(g.Logits), g.CachedMaxAbsDiff)
	}
	return g
}

// loadQwen4VLTiny loads the micro image checkpoint on the CPU, relaid as qwen4RelayoutMicro does for the text micro.
func loadQwen4VLTiny(t *testing.T) (*Model, qwen4VLGolden) {
	t.Helper()
	g := readQwen4VLGolden(t)
	dir := t.TempDir()
	if err := qwen4RelayoutMicro(qwen4VLDir, dir); err != nil {
		t.Fatal(err)
	}
	m, err := Load(dir, Options{Backend: "cpu"})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	t.Cleanup(func() { _ = m.Close() })
	if m.w.Arch.Qwen4 == nil || !slices.Equal(m.w.Arch.MRopeSection, []int{2, 1, 1}) || !m.w.Arch.MRopeInterleaved {
		t.Fatalf("arch %q: Qwen4 %v, m-RoPE section %v interleaved %v", m.w.Arch.Name, m.w.Arch.Qwen4 != nil, m.w.Arch.MRopeSection, m.w.Arch.MRopeInterleaved)
	}
	return m, g
}

func flatRows(rows [][]float32) []float32 {
	var out []float32
	for _, r := range rows {
		out = append(out, r...)
	}
	return out
}

// TestQwen4VL_positions: rope.MRoPEPositions is transformers' get_rope_index for a Qwen4-MoE image prompt, exactly.
func TestQwen4VL_positions(t *testing.T) {
	g := readQwen4VLGolden(t)
	got, err := rope.MRoPEPositions(g.InputIDs, g.ImageToken, g.GridTHW, 2)
	if err != nil {
		t.Fatal(err)
	}
	for i := range got {
		for c := range 3 {
			if got[i][c] != g.PositionIDs[c][i] {
				t.Fatalf("pos[%d][%d] = %d, transformers %d", i, c, got[i][c], g.PositionIDs[c][i])
			}
		}
	}
	if d := rope.MRoPEDelta(got, len(g.InputIDs)); d != g.RopeDelta || d != -8 {
		t.Errorf("m-RoPE delta %d, transformers %d (want -8: text after the image runs 8 positions below its index)", d, g.RopeDelta)
	}
}

// TestQwen4VL_tower: the Qwen3.5 tower code reads a qwen4_moe_vision tower as it stands (same tensors, same forward), on the
// golden's pixel_values: the last block's rows and the merged features.
func TestQwen4VL_tower(t *testing.T) {
	g := readQwen4VLGolden(t)
	enc, err := vision.LoadQwen3VisionEncoder(qwen4VLDir, false)
	if err != nil {
		t.Fatalf("LoadQwen3VisionEncoder: %v", err)
	}
	defer enc.Close()
	vit, err := enc.ForwardViT(g.PixelValues, g.GridTHW)
	if err != nil {
		t.Fatal(err)
	}
	hid := enc.Cfg.HiddenSize
	for k, r := range g.VisionRows {
		if c := logitCosine(vit[r*hid:(r+1)*hid], g.VisionHidden[k]); c < 0.99999 {
			t.Errorf("tower row %d: cosine %.8f < 0.99999", r, c)
		}
	}
	feats, err := enc.Forward(g.PixelValues, g.GridTHW)
	if err != nil {
		t.Fatal(err)
	}
	want := flatRows(g.ImageFeatures)
	if len(feats) != len(want) {
		t.Fatalf("tower emitted %d floats, want %d", len(feats), len(want))
	}
	var maxAbs float64
	for i := range feats {
		maxAbs = max(maxAbs, math.Abs(float64(feats[i]-want[i])))
	}
	if c := rowCosMin(feats, want, len(g.ImageFeatures[0])); c < 0.99999 || maxAbs > 1e-4 {
		t.Errorf("image features: worst-row cosine %.8f, max|diff| %.3g", c, maxAbs)
	}
}

// qwen4VLPrefill prefills ids[:n] (the image whole inside it) through the image seam on a fresh cache, returning the last
// row's logits and the cache.
func qwen4VLPrefill(t *testing.T, m *Model, g qwen4VLGolden, feats []float32, n, extra int) ([]float32, *KVCache) {
	t.Helper()
	pos, err := rope.MRoPEPositions(g.InputIDs[:n], g.ImageToken, g.GridTHW, 2)
	if err != nil {
		t.Fatal(err)
	}
	cache := m.NewCache(n + extra)
	logits, err := m.prefillLogitsQwenVL(context.Background(), g.InputIDs[:n], feats, g.ImageStart, g.NImageTokens, pos, cache)
	if err != nil {
		t.Fatalf("prefillLogitsQwenVL(%d tokens): %v", n, err)
	}
	return slices.Clone(logits), cache
}

func checkQwen4VLRow(t *testing.T, what string, got, want []float32) {
	t.Helper()
	var maxAbs float64
	for i := range got {
		maxAbs = max(maxAbs, math.Abs(float64(got[i]-want[i])))
	}
	if argmaxF32(got) != argmaxF32(want) || maxAbs > 1e-4 {
		t.Errorf("%s: argmax %d (want %d), max|diff| %.3g, cosine %.8f", what, argmaxF32(got), argmaxF32(want), maxAbs, logitCosine(got, want))
	}
}

// qwen4VLChecks is the decoder-side parity of an image turn fed feats: the logits of every prompt row after the image
// (each a prefill of that prefix, so the image rows' outputs reach them through the attention and the recurrences), then
// transformers' greedy continuation decoded past the image at rope position index+delta.
func qwen4VLChecks(t *testing.T, m *Model, g qwen4VLGolden, feats []float32) {
	t.Helper()
	end := g.ImageStart + g.NImageTokens
	for n := end + 1; n <= len(g.InputIDs); n++ {
		logits, _ := qwen4VLPrefill(t, m, g, feats, n, 0)
		checkQwen4VLRow(t, fmt.Sprintf("prompt row %d", n-1), logits, g.Logits[n-1])
	}
	logits, cache := qwen4VLPrefill(t, m, g, feats, len(g.InputIDs), len(g.Continuation))
	var got []int
	for i := range g.Continuation {
		id := sampling.Argmax(logits)
		got = append(got, id)
		var err error
		if logits, err = m.forward(id, cache); err != nil {
			t.Fatalf("decode: %v", err)
		}
		checkQwen4VLRow(t, fmt.Sprintf("decode step %d", i), logits, g.ContinuationLogits[i])
	}
	if !slices.Equal(got, g.Continuation) {
		t.Errorf("continuation %v, transformers %v", got, g.Continuation)
	}
}

// TestQwen4VL_imageParity feeds transformers' own image features, isolating the decoder: the splice, the PLE hashing the
// placeholder id on image rows, m-RoPE on the attention and the indexer (whose compressed keys rotate at their group's first
// position), and the decode offset.
func TestQwen4VL_imageParity(t *testing.T) {
	m, g := loadQwen4VLTiny(t)
	qwen4VLChecks(t, m, g, flatRows(g.ImageFeatures))
}

// TestQwen4VL_e2eChain chains the tower on the golden's pixel_values into the decoder.
func TestQwen4VL_e2eChain(t *testing.T) {
	m, g := loadQwen4VLTiny(t)
	enc, err := vision.LoadQwen3VisionEncoder(qwen4VLDir, false)
	if err != nil {
		t.Fatalf("LoadQwen3VisionEncoder: %v", err)
	}
	defer enc.Close()
	feats, err := enc.Forward(g.PixelValues, g.GridTHW)
	if err != nil {
		t.Fatal(err)
	}
	qwen4VLChecks(t, m, g, feats)
}

// TestQwen4VL_textPromptUnchanged: a prompt with no image prefilled through the same seam (no spans, scalar positions) gives
// the plain forward's logits bit for bit, so the m-RoPE plumbing leaves text alone.
func TestQwen4VL_textPromptUnchanged(t *testing.T) {
	m, g := loadQwen4VLTiny(t)
	ids := g.InputIDs[:g.ImageStart]
	c := m.NewCache(0)
	var plain []float32
	for _, id := range ids {
		var err error
		if plain, err = m.forward(id, c); err != nil {
			t.Fatal(err)
		}
	}
	c2 := m.NewCache(0)
	pos := make([][3]int, len(ids))
	for i := range pos {
		pos[i] = [3]int{i, i, i}
	}
	cpu := m.cpuCache(c2)
	cpu.MRopePos, cpu.MRopeDelta = pos, 0
	var got []float32
	for _, id := range ids {
		var err error
		if got, err = m.forward(id, c2); err != nil {
			t.Fatal(err)
		}
	}
	for i := range plain {
		if math.Float32bits(plain[i]) != math.Float32bits(got[i]) {
			t.Fatalf("logit %d: %v under text m-RoPE positions, %v plain", i, got[i], plain[i])
		}
	}
	checkQwen4VLRow(t, "text row", plain, g.Logits[len(ids)-1])
}
