//go:build goinfer_testhooks

package decoder

import (
	"os"
	"path/filepath"
	"slices"
	"testing"
)

// A BF16 GGUF under quant bf16 on the CPU: every matrix, the embedding table and the head stay bf16 (half the f32 load's bytes),
// and since a bf16 widens to f32 exactly, the logits are the f32 load's bit for bit, from a file path and from bytes alike.
func TestQwen35BF16GGUF_cpuIsTheF32Load(t *testing.T) {
	path := filepath.Join(t.TempDir(), "qwen35-bf16-tiny.gguf")
	if err := WriteQwen35BF16TinyGGUFForTest(path, 0); err != nil {
		t.Fatal(err)
	}
	mB, err := Load(path, Options{Backend: "cpu", Quant: "bf16"})
	if err != nil {
		t.Fatalf("load bf16: %v", err)
	}
	defer mB.Close()
	mF, err := Load(path, Options{Backend: "cpu"})
	if err != nil {
		t.Fatalf("load f32: %v", err)
	}
	defer mF.Close()
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	mBytes, err := LoadGGUFBytes(raw, Options{Backend: "cpu", Quant: "bf16"})
	if err != nil {
		t.Fatalf("load bf16 from bytes: %v", err)
	}
	defer mBytes.Close()

	w := mB.w
	if w.Arch.Qwen35 == nil || w.Arch.MoE != nil || w.Arch.NumLayers != 4 {
		t.Fatalf("arch %q with %d layers (qwen35 %v, moe %v), want the dense qwen3_5 of 4", w.Arch.Name, w.Arch.NumLayers, w.Arch.Qwen35 != nil, w.Arch.MoE != nil)
	}
	kinds := map[string]string{"embed": w.Embed.Kind().String(), "head": w.LMHead.Kind().String()}
	for l := range w.Layers {
		lw := &w.Layers[l]
		kinds["gate"], kinds["down"] = lw.GateProj.Kind().String(), lw.DownProj.Kind().String()
		if d := lw.Delta; d != nil {
			kinds["qkv"], kinds["z"], kinds["out"] = d.InProjQKV.Kind().String(), d.InProjZ.Kind().String(), d.OutProj.Kind().String()
		}
		if a := lw.QAttn; a != nil {
			kinds["q"], kinds["o"] = a.QProj.Kind().String(), a.OProj.Kind().String()
		}
	}
	for name, k := range kinds {
		if k != "bf16" {
			t.Errorf("%s is %q under quant bf16, want bf16", name, k)
		}
	}
	if nb, nf := mB.ResidentDenseWeightBytes(), mF.ResidentDenseWeightBytes(); 10*nb > 6*nf {
		t.Errorf("bf16 weights are %d bytes against f32's %d: not close to half", nb, nf)
	}

	cB, cF, cY := mB.NewCache(33), mF.NewCache(33), mBytes.NewCache(33)
	tok := 7
	for i := range 32 {
		lB, err := mB.ForwardForTest(tok, cB)
		if err != nil {
			t.Fatal(err)
		}
		lF, err := mF.ForwardForTest(tok, cF)
		if err != nil {
			t.Fatal(err)
		}
		lY, err := mBytes.ForwardForTest(tok, cY)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(lB, lF) || !slices.Equal(lB, lY) {
			t.Fatalf("token %d: the bf16 load's logits are not the f32 load's bit for bit", i)
		}
		tok = slices.Index(lF, slices.Max(lF))
	}
}
