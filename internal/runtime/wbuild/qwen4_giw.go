package wbuild

import (
	"fmt"
	"path/filepath"

	"github.com/townsendmerino/aikit/v2/safetensors"
	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
	"github.com/townsendmerino/goinfer/internal/runtime/giwcodec"
)

// NoQwen4SourceTable refuses weights read from bytes whose n-gram table is in a checkpoint: there is no directory to find it
// beside. It passes on any other load's result.
func NoQwen4SourceTable(w *darch.Weights, err error) (*darch.Weights, error) {
	if err == nil && qwen4SourceTable(w) != nil {
		return nil, &giwcodec.SerializeError{Reason: "the n-gram table is in the source checkpoint beside the .giw: load the file by its path"}
	}
	return w, err
}

// qwen4SourceTable is the layer weights whose n-gram table a bundle left in its source checkpoint and no load has opened
// yet, or nil.
func qwen4SourceTable(w *darch.Weights) []*archparts.Qwen4PLEWeights {
	if w.Arch == nil || w.Arch.Qwen4Head == nil {
		return nil
	}
	var out []*archparts.Qwen4PLEWeights
	for _, ql := range w.Arch.Qwen4Head.Layers {
		if ql != nil && ql.PLE != nil && len(ql.PLE.SourceShards) > 0 {
			out = append(out, ql.PLE)
		}
	}
	return out
}

// OpenQwen4SourceTable maps the checkpoint a bundle's n-gram table stayed in, the directory beside the bundle that it names, and
// points the weights at the table's row blocks as a load of the directory does. The mapping is w.ST, which Model.Close
// releases. A block that is missing, has another shape or holds other values is refused: the bundle's other weights are
// another checkpoint's. open maps a checkpoint directory.
func OpenQwen4SourceTable(bundle string, w *darch.Weights, open func(dir string) (*safetensors.SafetensorsFile, error)) error {
	ples := qwen4SourceTable(w)
	if len(ples) == 0 {
		return nil
	}
	name := ples[0].SourceShards[0].Dir
	if name != filepath.Base(name) || name == "." || name == ".." { // the bundle's bytes are input: never a path out of its directory
		return &giwcodec.SerializeError{Reason: fmt.Sprintf("the n-gram table's checkpoint is named %q, not a directory beside the bundle", name)}
	}
	dir := filepath.Join(filepath.Dir(bundle), name)
	st, err := open(dir)
	if err != nil {
		return fmt.Errorf("decoder: %s keeps its n-gram table in %s, which must sit beside it: %w", filepath.Base(bundle), dir, err)
	}
	for _, p := range ples {
		shards := make([]archparts.Qwen4NgramShard, 0, len(p.SourceShards))
		var start int64
		for _, want := range p.SourceShards {
			t, err := st.Tensor(want.Name)
			if err == nil && (len(t.Shape) != 2 || int64(t.Shape[0]) != want.Rows || t.Shape[1] != want.Cols) {
				err = fmt.Errorf("%s is %v, the bundle was built from [%d %d]", want.Name, t.Shape, want.Rows, want.Cols)
			}
			sh := archparts.Qwen4NgramShard{Tensor: t, RowStart: start, Rows: want.Rows, Cols: want.Cols}
			if err == nil {
				var got archparts.Qwen4SourceShard
				if got, err = sh.SourceShard(want.Dir); err == nil && got.Sum != want.Sum {
					err = fmt.Errorf("%s holds other values than the checkpoint the bundle was built from", want.Name)
				}
			}
			if err != nil {
				_ = st.Close()
				return fmt.Errorf("decoder: %s: its n-gram table in %s: %w", filepath.Base(bundle), dir, err)
			}
			shards = append(shards, sh)
			start += want.Rows
		}
		p.DiskShards, p.SourceShards = shards, nil
	}
	w.ST = st
	return nil
}
