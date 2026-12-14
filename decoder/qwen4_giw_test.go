package decoder

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/giw"
	"github.com/townsendmerino/goinfer/internal/runtime/giwcodec"
)

// A Qwen4-MoE n-gram table paged from the source safetensors (the released checkpoints' sharded table) stays there when the
// directory takes a .giw: the bundle names the table's blocks, a load of it opens them in the directory beside it, and the
// logits are the direct load's. A bundle that has lost that directory, or sits beside a changed one, is refused by name. A
// table copied into memory (the tiny fixture's whole table) is written out whole as before.
func TestQwen4MoeTiny_pagedTableStaysInSource(t *testing.T) {
	c := qwen4TinyRead(t)
	c.shard(t, qwen4TinyShardK, qwen4TinyEqualBlocks)
	src := c.write(t)
	if !DirSidecarApplies(src, Options{}) {
		t.Error("a Qwen4-MoE directory must take the sidecar default")
	}
	ctx := context.Background()
	out := src + ".int4.giw" // beside the directory, as a sidecar is
	t.Cleanup(func() { _ = os.Remove(out); _ = os.Remove(GIWVerifiedMarkerPath(out)) })
	if err := TranscodeGIW(ctx, src, out, "int4", true, ""); err != nil {
		t.Fatal(err)
	}
	logits := func(path string, o Options) [][]float32 {
		t.Helper()
		m, err := Load(path, o)
		if err != nil {
			t.Fatalf("%s: %v", path, err)
		}
		defer m.Close()
		ple := m.Weights().Arch.Qwen4Head.Layers[1].PLE
		if len(ple.DiskShards) != 4 || ple.NgramTable != nil || len(ple.SourceShards) != 0 || m.Weights().ST == nil {
			t.Fatalf("%s: %d paged blocks, %d values in memory, %d unopened, source mapped %v", path, len(ple.DiskShards), len(ple.NgramTable),
				len(ple.SourceShards), m.Weights().ST != nil)
		}
		return qwen4ModelLogits(t, m)
	}
	direct := logits(src, Options{Backend: "cpu", Quant: "int4", EmbedInt4: true, DirectLoad: true})
	if d := qwen4FirstLogitDiff(logits(out, Options{Backend: "cpu"}), direct); d != "" {
		t.Errorf("the bundle's logits differ from the direct load's at %s", d)
	}

	blob, err := os.ReadFile(out)
	if err != nil {
		t.Fatal(err)
	}
	weights, _, err := giw.Read(blob)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := LoadSerializedWeights(weights); err == nil || !strings.Contains(err.Error(), "load the file by its path") {
		t.Errorf("a bundle loaded from bytes has no directory beside it: %v, want a refusal", err)
	}
	refused := func(label, path, want string) {
		t.Helper()
		m, err := Load(path, Options{Backend: "cpu"})
		if err == nil {
			m.Close()
		}
		if err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%s: %v, want a refusal holding %q", label, err, want)
		}
	}
	alone := filepath.Join(t.TempDir(), "alone.giw")
	if err := os.WriteFile(alone, blob, 0o600); err != nil {
		t.Fatal(err)
	}
	refused("no checkpoint beside it", alone, "must sit beside it")
	for label, change := range map[string]struct {
		edit func(c *qwen4TinyCkpt)
		want string
	}{
		"another table":   {func(c *qwen4TinyCkpt) { c.shard(t, qwen4TinyShardK, qwen4TinyEqualBlocks); c.zero(qwen4TinyShardK(2)) }, "holds other values"},
		"another split":   {func(c *qwen4TinyCkpt) { c.shard(t, qwen4TinyShardK, []int{1, 150, 37, 116}) }, "the bundle was built from"},
		"a block missing": {func(c *qwen4TinyCkpt) { c.shard(t, qwen4TinyShardK, qwen4TinyEqualBlocks, 3) }, qwen4TinyShardK(3)},
	} {
		c := qwen4TinyRead(t)
		change.edit(c)
		dir := filepath.Join(t.TempDir(), filepath.Base(src))
		if err := os.Rename(c.write(t), dir); err != nil {
			t.Fatal(err)
		}
		moved := dir + ".int4.giw"
		if err := os.WriteFile(moved, blob, 0o600); err != nil {
			t.Fatal(err)
		}
		refused(label, moved, change.want)
	}

	// A table in memory is written whole.
	wholeGIW := filepath.Join(t.TempDir(), "w.giw")
	if err := TranscodeGIW(ctx, qwen4TinyDir, wholeGIW, "int4", true, ""); err != nil {
		t.Fatalf("transcoding the whole-table directory: %v", err)
	}
	g, err := Load(wholeGIW, Options{Backend: "cpu"})
	if err != nil {
		t.Fatal(err)
	}
	if ple := g.Weights().Arch.Qwen4Head.Layers[1].PLE; len(ple.NgramTable) != qwen4TinyNgramRows*qwen4TinyNgramCols {
		t.Errorf("its bundle carries %d table values", len(ple.NgramTable))
	}
	g.Close()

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
	blob, err = giwcodec.SerializeWeights(ww, "q4", false, false)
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
