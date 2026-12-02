//go:build cuda && goinfer_testhooks

package cuda

import (
	"context"
	"errors"
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/internal/runtime/hostrelease"
)

// TestHostRelease_residentKeepsServing: GOINFER_RESIDENT_RELEASE_HOST on a CUDA-resident Qwen3.5 hybrid drops the host layer
// matrices once the build holds them (goinfer #48). Greedy generation on the device is token for token what the same load
// without the knob gives, and a prompt past the resident context, which only the CPU forward could serve, fails with
// hostrelease.ErrReleased instead of reading matrices that are gone; without the knob the CPU serves it.
func TestHostRelease_residentKeepsServing(t *testing.T) {
	requireCUDADevice(t)
	const ckpt, ctx = "../../decoder/testdata/qwen3_5-tiny", 64
	load := func(knobs decoder.Knobs) *decoder.Model {
		t.Helper()
		m, err := decoder.Load(ckpt, decoder.Options{Backend: "cuda", Quant: "int4", ResidentContext: ctx, Knobs: &knobs})
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { m.Close() })
		if !m.ResidentActive() {
			t.Fatalf("not resident: %s", m.ResidentDecline())
		}
		return m
	}
	gen := func(m *decoder.Model, prompt []int) ([]int, error) {
		ch, g := m.Generate(context.Background(), prompt, 16, decoder.SamplingParams{})
		var out []int
		for id := range ch {
			out = append(out, id)
		}
		return out, g.Err()
	}
	prompt := func(n int) []int {
		p := make([]int, n)
		for i := range p {
			p[i] = 1 + i%50
		}
		return p
	}

	kept := load(decoder.Knobs{})
	released := load(decoder.Knobs{"GOINFER_RESIDENT_RELEASE_HOST": "1"})
	if why := kept.Weights().HostReleased; why != "" {
		t.Fatalf("released without the knob: %s", why)
	}
	if released.Weights().HostReleased == "" {
		t.Fatal("the knob released nothing")
	}
	if l := &released.Weights().Layers[0]; l.Delta != nil && l.Delta.InProjQKV.Rows() != 0 {
		t.Fatal("layer 0's DeltaNet projection is still on the host")
	}

	want, err := gen(kept, prompt(12))
	if err != nil {
		t.Fatal(err)
	}
	got, err := gen(released, prompt(12))
	if err != nil {
		t.Fatalf("resident generation after the release: %v", err)
	}
	if !slices.Equal(got, want) || len(got) == 0 {
		t.Fatalf("released %v, kept %v: want the same tokens", got, want)
	}
	t.Logf("%d tokens, identical with and without the release", len(got))

	if _, err := gen(kept, prompt(ctx+16)); err != nil {
		t.Fatalf("kept: a prompt past the resident context should run on the CPU: %v", err)
	}
	if _, err := gen(released, prompt(ctx+16)); !errors.Is(err, hostrelease.ErrReleased) {
		t.Fatalf("released: a prompt past the resident context gave %v, want ErrReleased", err)
	}
}
