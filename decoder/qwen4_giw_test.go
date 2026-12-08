package decoder

import (
	"context"
	"path/filepath"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/giwcodec"
)

// A Qwen4-MoE n-gram table paged from the source safetensors (the released checkpoints' sharded table) cannot ride a .giw:
// the directory takes no sidecar, its load keeps the source mapped, and the codec refuses to write the table out rather
// than drop it, through an explicit transcode too. A table copied into memory (the tiny fixture's whole table) still round-trips, and a bundle that lacks
// its table, as one written before the refusal does, is refused at load by name.
func TestQwen4MoeTiny_pagedTableNotInGIW(t *testing.T) {
	c := qwen4TinyRead(t)
	c.shard(t, qwen4TinyShardK, qwen4TinyEqualBlocks)
	sharded := c.write(t)
	for _, dir := range []string{sharded, qwen4TinyDir} {
		if DirSidecarApplies(dir, Options{}) {
			t.Errorf("%s: a Qwen4-MoE directory takes the sidecar default, want a direct load", dir)
		}
	}
	if !DirSidecarApplies("../testdata/llama-tiny", Options{}) {
		t.Fatal("control: a llama safetensors directory must still take the sidecar default")
	}

	m, err := Load(sharded, Options{Backend: "cpu"})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	w := m.Weights()
	if ple := w.Arch.Qwen4Head.Layers[1].PLE; len(ple.DiskShards) != 4 || ple.NgramTable != nil || !w.Arch.Qwen4Head.PagesFromSource() || w.ST == nil {
		t.Fatalf("sharded load: %d paged blocks, %d values in memory, source mapped %v", len(ple.DiskShards), len(ple.NgramTable), w.ST != nil)
	}
	if _, err := giwcodec.SerializeWeights(w, "q4", false, false); err == nil || !strings.Contains(err.Error(), "pages from the source safetensors") {
		t.Errorf("serializing a paged table: %v, want the refusal", err)
	}
	// An explicit transcode (goinfer prequant) builds the bundle resident, as the family's builder does not stream: the
	// paged table is refused by name, and a whole table is written and loads.
	ctx := context.Background()
	if err := TranscodeGIW(ctx, sharded, filepath.Join(t.TempDir(), "s.giw"), "int4", true, ""); err == nil || !strings.Contains(err.Error(), "pages from the source safetensors") {
		t.Errorf("transcoding the sharded directory: %v, want the refusal", err)
	}
	out := filepath.Join(t.TempDir(), "w.giw")
	if err := TranscodeGIW(ctx, qwen4TinyDir, out, "int4", true, ""); err != nil {
		t.Errorf("transcoding the whole-table directory: %v", err)
	} else if g, err := Load(out, Options{Backend: "cpu"}); err != nil {
		t.Errorf("its bundle: %v", err)
	} else {
		if ple := g.Weights().Arch.Qwen4Head.Layers[1].PLE; len(ple.NgramTable) != qwen4TinyNgramRows*qwen4TinyNgramCols {
			t.Errorf("its bundle carries %d table values", len(ple.NgramTable))
		}
		g.Close()
	}

	whole, err := Load(qwen4TinyDir, Options{Backend: "cpu"})
	if err != nil {
		t.Fatal(err)
	}
	defer whole.Close()
	ww := whole.Weights()
	ple := ww.Arch.Qwen4Head.Layers[1].PLE
	if ww.Arch.Qwen4Head.PagesFromSource() || len(ple.NgramTable) != qwen4TinyNgramRows*qwen4TinyNgramCols {
		t.Fatalf("whole-table load: paged %v, %d values in memory", ww.Arch.Qwen4Head.PagesFromSource(), len(ple.NgramTable))
	}
	blob, err := giwcodec.SerializeWeights(ww, "q4", false, false)
	if err != nil {
		t.Fatalf("control: an in-memory table serializes: %v", err)
	}
	if _, err := giwcodec.LoadSerializedWeights(blob, false); err != nil {
		t.Fatalf("control: its bundle loads: %v", err)
	}
	table := ple.NgramTable
	ple.NgramTable = nil
	blob, err = giwcodec.SerializeWeights(ww, "q4", false, false)
	ple.NgramTable = table
	if err != nil {
		t.Fatal(err)
	}
	if _, err := giwcodec.LoadSerializedWeights(blob, false); err == nil || !strings.Contains(err.Error(), "NgramTable: absent; the hash heads index 290 rows") {
		t.Errorf("a bundle without its n-gram table: %v, want a refusal naming it", err)
	}
}
