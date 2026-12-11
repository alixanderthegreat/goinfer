package decoder

import (
	"fmt"
	"strings"

	"github.com/townsendmerino/goinfer/internal/runtime/imatrix"
)

// int4ImportanceOf reads Options.Int4Imatrix into the lookup the GGUF builder's int4 sites call by tensor name (#32), or
// nil when it is empty. It refuses the combinations the option does not cover rather than ignoring it.
func int4ImportanceOf(dir string, opts Options) (func(name string, cols int) []float32, error) {
	if opts.Int4Imatrix == "" {
		return nil, nil
	}
	switch {
	case opts.Quant != "int4":
		return nil, fmt.Errorf("decoder: Int4Imatrix needs Quant \"int4\", not %q", opts.Quant)
	case !strings.HasSuffix(dir, ".gguf"):
		return nil, fmt.Errorf("decoder: Int4Imatrix needs a .gguf source, not %s", dir)
	case !opts.DirectLoad:
		return nil, fmt.Errorf("decoder: Int4Imatrix needs DirectLoad: a sidecar .giw's cache key does not carry the imatrix")
	}
	f, err := imatrix.ReadFile(opts.Int4Imatrix)
	if err != nil {
		return nil, fmt.Errorf("decoder: Int4Imatrix: %w", err)
	}
	return int4ImportanceLookup(f), nil
}

// int4ImportanceLookup is a tensor's mean squared activation per input column from f, or nil when f has no single-matrix
// entry of that width under the name (an MoE expert stack has one entry per expert; those keep the default).
func int4ImportanceLookup(f *imatrix.File) func(name string, cols int) []float32 {
	return func(name string, cols int) []float32 {
		e := f.Lookup(name)
		if e == nil || e.NMat != 1 || e.NPerRow != cols {
			return nil
		}
		return e.Mean(0)
	}
}
