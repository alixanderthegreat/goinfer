//go:build cuda

package cuda

import (
	"strings"
	"testing"
)

func TestSplitPlan(t *testing.T) {
	tests := []struct {
		spec    string
		nLayers int
		want    []layerPart
		err     string
	}{
		{spec: "", nLayers: 24},
		{spec: "off", nLayers: 24},
		{spec: "12,12", nLayers: 24, want: []layerPart{{lo: 0, hi: 12, dev: 0}, {lo: 12, hi: 24, dev: 1, head: true}}},
		{spec: " 20 , 4 ", nLayers: 24, want: []layerPart{{lo: 0, hi: 20, dev: 0}, {lo: 20, hi: 24, dev: 1, head: true}}},
		{spec: "8,8,8", nLayers: 24, want: []layerPart{{lo: 0, hi: 8, dev: 0}, {lo: 8, hi: 16, dev: 1}, {lo: 16, hi: 24, dev: 2, head: true}}},
		{spec: "12,11", nLayers: 24, err: "add to 23"},
		{spec: "24", nLayers: 24, err: "2 or more"},
		{spec: "12,0", nLayers: 24, err: "layer counts"},
		{spec: "half", nLayers: 24, err: "layer counts"},
	}

	for _, tt := range tests {
		t.Run(tt.spec, func(t *testing.T) {
			got, err := splitPlan(tt.spec, tt.nLayers)
			if tt.err != "" {
				if err == nil || !strings.Contains(err.Error(), tt.err) {
					t.Fatalf("splitPlan(%q): got %v, want an error containing %q", tt.spec, err, tt.err)
				}
				return
			}
			if err != nil {
				t.Fatalf("splitPlan(%q): %v", tt.spec, err)
			}
			if len(got) != len(tt.want) {
				t.Fatalf("splitPlan(%q): got %+v, want %+v", tt.spec, got, tt.want)
			}
			for i := range got {
				if got[i] != tt.want[i] {
					t.Errorf("splitPlan(%q)[%d]: got %+v, want %+v", tt.spec, i, got[i], tt.want[i])
				}
			}
		})
	}
}

func TestSplitCtxCap(t *testing.T) {
	if got := splitCtxCap(0, 0); got != cudaCtxCapDefault {
		t.Errorf("no request, no window: got %d, want %d", got, cudaCtxCapDefault)
	}
	if got := splitCtxCap(8192, 2048); got != 2048 {
		t.Errorf("request above the window: got %d, want 2048", got)
	}
	if got := splitCtxCap(1024, 32768); got != 1024 {
		t.Errorf("request below the window: got %d, want 1024", got)
	}
}
