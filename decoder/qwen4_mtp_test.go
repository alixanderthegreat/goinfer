package decoder

import (
	"compress/gzip"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/townsendmerino/aikit/v2/linalg"
	"github.com/townsendmerino/goinfer/internal/runtime/qwen4"
)

const qwen4MTPDir = "testdata/qwen4_moe-mtp-tiny"

// qwen4MTPGolden is llama.cpp's qwen4exp on the MTP micro checkpoint (scripts/qwen4/pin_mtp_golden.py): per position k, the
// target's logits and hc-wide residual, and the head's step on token k at k paired with the target's residual at k-1.
type qwen4MTPGolden struct {
	InputIDs     []int       `json:"input_ids"`
	TargetLogits [][]float32 `json:"target_logits"`
	TargetH      [][]float32 `json:"target_h"`
	MTPLogits    [][]float32 `json:"mtp_logits"`
	MTPH         [][]float32 `json:"mtp_h"`
}

// TestQwen4MTP_parity holds the CPU MTP head (qwen4.RunMTP) to llama.cpp's graph_mtp on the micro checkpoint with a seeded
// random head (scripts/qwen4/pin_mtp.py). The head steps take llama.cpp's own target residuals, so a difference is the
// head's; the target's residuals are checked against llama.cpp's on their own first. Position 17 is the indexer tie
// TestQwen4Micro_parity knows (transformers and llama.cpp break it alike, as goinfer does not), so its residual is held to a
// looser bar.
func TestQwen4MTP_parity(t *testing.T) {
	f, err := os.Open(filepath.Join(qwen4MTPDir, "mtp_golden.json.gz"))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	zr, err := gzip.NewReader(f)
	if err != nil {
		t.Fatal(err)
	}
	var g qwen4MTPGolden
	if err := json.NewDecoder(zr).Decode(&g); err != nil {
		t.Fatal(err)
	}

	dir := t.TempDir()
	if err := qwen4RelayoutMicro(qwen4MTPDir, dir); err != nil {
		t.Fatal(err)
	}
	m, err := Load(dir, Options{Backend: "cpu", Knobs: &Knobs{knobMTP: "1"}})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer m.Close()
	w := m.w
	if w.Arch.Qwen4MTP == nil {
		t.Fatal("the load kept no MTP head")
	}
	hd := w.Arch.HiddenDim
	hcDim := w.Arch.Qwen4.HCCount * hd
	var ws linalg.Workspace
	logitsOf := func(row []float32) []float32 {
		head := &w.Embed
		if w.LMHead.Rows() > 0 {
			head = &w.LMHead
		}
		out := make([]float32, head.Rows())
		head.MatmulBTInto(&ws, row, out, 1)
		return out
	}
	maxAbs := func(a, b []float32) float64 {
		var d float64
		for i := range a {
			d = max(d, math.Abs(float64(a[i]-b[i])))
		}
		return d
	}

	// The target: its residual after the last layer, the head's input, against llama.cpp's.
	s := qwen4.NewState(w.Arch)
	row := make([]float32, hd)
	for k, id := range g.InputIDs {
		if err := qwen4.RunToken(row, id, w, s); err != nil {
			t.Fatal(err)
		}
		// Relative to the row's largest value: eight layers of f32 against llama.cpp's own order of sums reach about 4e-4 of it.
		var scale float64
		for _, v := range g.TargetH[k] {
			scale = max(scale, math.Abs(float64(v)))
		}
		d := maxAbs(s.FinalResidual(), g.TargetH[k]) / scale
		switch {
		case k == 17:
			if c := cosine32(s.FinalResidual(), g.TargetH[k]); c < 0.99 {
				t.Errorf("target residual at %d (the indexer tie): cosine %.5f", k, c)
			}
		case d > 1e-3:
			t.Errorf("target residual at %d: max|diff| %.3g of its largest value", k, d)
		}
	}

	// The head, on llama.cpp's residuals: token k at k with the residual at k-1 (zeros at 0).
	ms := qwen4.NewMTPState(w.Arch)
	hPrev, hOut := make([]float32, hcDim), make([]float32, hcDim)
	var worstL, worstH float64
	for k, id := range g.InputIDs {
		clear(hPrev)
		if k > 0 {
			copy(hPrev, g.TargetH[k-1])
		}
		if err := qwen4.RunMTP(row, hOut, id, k, hPrev, w, ms); err != nil {
			t.Fatal(err)
		}
		logits := logitsOf(row)
		dl, dh := maxAbs(logits, g.MTPLogits[k]), maxAbs(hOut, g.MTPH[k])
		worstL, worstH = max(worstL, dl), max(worstH, dh)
		if argmaxF32(logits) != argmaxF32(g.MTPLogits[k]) || dl > 1e-3 || dh > 1e-3 {
			t.Errorf("MTP step %d: argmax %d (want %d), logits max|diff| %.3g, residual max|diff| %.3g",
				k, argmaxF32(logits), argmaxF32(g.MTPLogits[k]), dl, dh)
		}
	}
	t.Logf("MTP head vs llama.cpp over %d steps: logits max|diff| %.3g, residual max|diff| %.3g", len(g.InputIDs), worstL, worstH)
}
