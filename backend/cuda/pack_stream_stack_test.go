//go:build cuda && goinfer_testhooks

package cuda

import (
	"bytes"
	"slices"
	"strings"
	"testing"

	"github.com/townsendmerino/aikit/v2/linalg"

	"github.com/townsendmerino/goinfer/decoder"
)

// The streamed expert stack (streamStack): the device bytes are packWeightStack's, and a Qwen4-MoE build plans its routed
// experts instead of packing them, so it holds no packed copy of a range's experts beside the model's own.

// stackMembers is an int4 expert stack's members: n weights of rows x k, each with its own values.
func stackMembers(n, rows, k int) []*linalg.WeightMat {
	ws := make([]*linalg.WeightMat, n)
	s := uint32(7)
	for i := range ws {
		f := make([]float32, rows*k)
		for j := range f {
			s = s*1664525 + 1013904223
			f[j] = float32(int32(s>>8)%2000-1000) / 700
		}
		m := linalg.QuantizeInt4(f, rows, k, 32)
		ws[i] = &m
	}
	return ws
}

// packStackRun, over every run length streamStack's blocks can take, rebuilds packWeightStack's words and scales exactly;
// a member of the wrong width is refused.
func TestPackStream_stackRunMatchesPackWeightStack(t *testing.T) {
	const n, rows, k = 6, 5, 64
	ws := stackMembers(n, rows, k)
	eager, err := packWeightStack(ws...)
	if err != nil {
		t.Fatal(err)
	}
	plan, err := planInk2ExpertStack(ws, true, n)
	if err != nil {
		t.Fatal(err)
	}
	if len(plan.wpk) != 0 || len(plan.ws16) != 0 || !slices.Equal(plan.srcs, ws) {
		t.Fatalf("the planned stack holds %d/%d packed words or not its members", len(plan.wpk), len(plan.ws16))
	}
	if plan.kind != eager.kind || plan.N != eager.N || plan.nWpk != len(eager.wpk) || plan.nWs16 != len(eager.ws16) {
		t.Fatalf("the plan names %s %d rows, %d/%d words; the packed stack is %s %d rows, %d/%d", plan.kind, plan.N, plan.nWpk,
			plan.nWs16, eager.kind, eager.N, len(eager.wpk), len(eager.ws16))
	}
	rowOff := make([]int, n+1)
	for i, w := range ws {
		rowOff[i+1] = rowOff[i] + w.Rows()
	}
	wpr, gpr := k/8, k/32
	for _, per := range []int{1, 2, 4, n} {
		words, halves := make([]uint32, plan.nWpk), make([]uint16, plan.nWs16)
		for m0 := 0; m0 < n; m0 += per {
			c := min(per, n-m0)
			if err := packStackRun(ws, rowOff, k, m0, c, words[rowOff[m0]*wpr:rowOff[m0+c]*wpr], halves[rowOff[m0]*gpr:rowOff[m0+c]*gpr]); err != nil {
				t.Fatalf("%d members a block: %v", per, err)
			}
		}
		if !slices.Equal(words, eager.wpk) || !slices.Equal(halves, eager.ws16) {
			t.Errorf("%d members a block: the streamed stack's bytes differ from packWeightStack's", per)
		}
	}
	narrow := append(slices.Clone(ws[:1]), stackMembers(1, rows, k/2)...)
	off := []int{0, rows, 2 * rows}
	err = packStackRun(narrow, off, k, 0, 2, make([]uint32, 2*rows*wpr), make([]uint16, 2*rows*gpr))
	if err == nil || !strings.Contains(err.Error(), "member 1") {
		t.Errorf("a member of half the width: error %v, want one naming member 1", err)
	}
}

// Through upExperts on a device: the streamed stack's device bytes are those of the packed stack uploaded whole, at one block
// and at several.
func TestPackStream_stackDeviceBytesIdenticalToPackWeightStack(t *testing.T) {
	r := streamRig(t)
	ws := stackMembers(6, 40, 512)
	eager, err := packWeightStack(ws...)
	if err != nil {
		t.Fatal(err)
	}
	plan, err := planInk2ExpertStack(ws, true, len(ws))
	if err != nil {
		t.Fatal(err)
	}
	want := devBytes(t, r.upExperts(eager), plan)
	for _, words := range []int{1 << 20, 40 * 64 * 2, 1} { // one block; two members a block; one member a block
		withStage(t, words)
		r.pk = nil
		got := devBytes(t, r.upExperts(plan), plan)
		for k, b := range want {
			if !bytes.Equal(got[k], b) {
				t.Errorf("staging %d words: device buffer %s differs from the packed stack's", words, k)
			}
		}
	}
	if r.setupErr != nil {
		t.Fatalf("upload error: %v", r.setupErr)
	}
}

// A Qwen4-MoE range's plan holds its routed experts as planned stacks (their members, no packed words), whichever range of a
// split it is.
func TestQwen4Plan_routedExpertsArePlannedNotPacked(t *testing.T) {
	m, err := decoder.Load("../../decoder/testdata/qwen4-moe-tiny", decoder.Options{Backend: "cpu", Quant: "int4"})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	n := m.BackendView().Dims().Layers
	for _, p := range []layerPart{{}, {lo: 0, hi: n / 2, dev: 0}, {lo: n / 2, hi: n, dev: 1, head: true}} {
		s := &buildState{m: m, part: p}
		if err := s.admit(); err != nil {
			t.Fatalf("range %d-%d: admit: %v", p.lo, p.hi, err)
		}
		if err := s.planLayers(); err != nil {
			t.Fatalf("range %d-%d: plan: %v", p.lo, p.hi, err)
		}
		_ = s.kq.Close()
		if len(s.hls) == 0 {
			t.Fatalf("range %d-%d planned no layers", p.lo, p.hi)
		}
		for l, h := range s.hls {
			for name, st := range map[string]hostW{"gate/up": h.expGU, "down": h.expDown} {
				if len(st.wpk) != 0 || len(st.ws16) != 0 || len(st.srcs) == 0 || st.nWpk == 0 {
					t.Errorf("range %d-%d layer %d: the %s stack holds %d packed words and %d members; want none and its members",
						p.lo, p.hi, l, name, len(st.wpk), len(st.srcs))
				}
			}
		}
	}
}
