//go:build cuda

package cuda

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/townsendmerino/aikit/v2/safetensors"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
)

// qwen4MappedTable writes an n-gram table of rows x cols BF16 values (row r holds r/16 and r%16 in its first two columns, then c/64
// in column c) as shards row blocks to a safetensors file and returns it mapped from the file, as the load holds a released
// checkpoint's table.
func qwen4MappedTable(t *testing.T, shards []int, cols int) *archparts.Qwen4PLEWeights {
	t.Helper()
	hdr := map[string]any{}
	var payload []byte
	row := 0
	for k, n := range shards {
		lo := len(payload)
		for r := row; r < row+n; r++ {
			for c := range cols {
				v := float32(c) / 64
				switch c {
				case 0:
					v = float32(r / 16)
				case 1:
					v = float32(r % 16)
				}
				b := math.Float32bits(v)
				payload = binary.LittleEndian.AppendUint16(payload, uint16(b>>16))
			}
		}
		hdr[qwen4ShardName(k)] = map[string]any{"dtype": "BF16", "shape": []int{n, cols}, "data_offsets": []int{lo, len(payload)}}
		row += n
	}
	hb, err := json.Marshal(hdr)
	if err != nil {
		t.Fatal(err)
	}
	for len(hb)%8 != 0 {
		hb = append(hb, ' ')
	}
	path := filepath.Join(t.TempDir(), "model.safetensors")
	out := binary.LittleEndian.AppendUint64(nil, uint64(len(hb)))
	if err := os.WriteFile(path, slices.Concat(out, hb, payload), 0o644); err != nil {
		t.Fatal(err)
	}
	st, err := safetensors.OpenSafetensorsMmap(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = st.Close() })
	w := &archparts.Qwen4PLEWeights{HeadDim: cols, LayerMultipliers: []int64{1000003, 999983, 998027},
		HeadVocabSizes: []int64{97, 89, 83, 79}, HeadOffsets: []int64{0, 97, 186, 269}}
	var start int64
	for k, n := range shards {
		tn, err := st.Tensor(qwen4ShardName(k))
		if err != nil {
			t.Fatal(err)
		}
		w.DiskShards = append(w.DiskShards, archparts.Qwen4NgramShard{Tensor: tn, RowStart: start, Rows: int64(n), Cols: cols})
		start += int64(n)
	}
	return w
}

func qwen4ShardName(k int) string {
	return "ple_embedding.ngram_embedding.shard_" + string(rune('0'+k)) + ".weight"
}

// TestQwen4GatherRows_parallelIsSerial holds the pass's gather of mapped n-gram rows on its workers to the serial gather, value for
// value, over a prompt with end-of-sequence cuts that continues a history, and holds the read-ahead to the rows the gather reads: every
// one of them lies in a shard view qwen4WillNeed can advise.
func TestQwen4GatherRows_parallelIsSerial(t *testing.T) {
	const cols, eos = 64, 2
	w := qwen4MappedTable(t, []int{120, 120, 112}, cols)
	p := &qwen4Params{ngram: 3, perNgram: 2, pleEmbed: 4 * cols, eos: eos}
	ids := make([]int, 300)
	for i := range ids {
		ids[i] = (i*131 + 7) % 50
		if i%37 == 5 {
			ids[i] = eos
		}
	}
	const start, M = 40, 260
	serial := make([]float32, M*p.pleEmbed)
	par := make([]float32, M*p.pleEmbed)
	if err := qwen4GatherRows(serial, ids, start, M, p, w, true); err != nil {
		t.Fatal(err)
	}
	if err := qwen4GatherRows(par, ids, start, M, p, w, false); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(serial, par) {
		t.Fatal("the parallel gather's rows differ from the serial gather's")
	}
	spans := qwen4ShardBytes(w)
	if len(spans) != len(w.DiskShards) {
		t.Fatalf("%d shard views for %d shards", len(spans), len(w.DiskShards))
	}
	for i, sh := range w.DiskShards {
		if len(spans[i]) != int(sh.Rows)*cols*2 {
			t.Errorf("shard %d's view is %d bytes, want %d", i, len(spans[i]), int(sh.Rows)*cols*2)
		}
	}
	var buf [64]int64
	for pos := start; pos < start+M; pos++ {
		rows, err := qwen4NgramRowIDs(buf[:0], ids, pos, p, w)
		if err != nil {
			t.Fatal(err)
		}
		for hi, row := range rows {
			got := serial[(pos-start)*p.pleEmbed+hi*cols:]
			if int64(got[0])*16+int64(got[1]) != row {
				t.Fatalf("position %d head %d: the gather read row %v, the read-ahead's row is %d", pos, hi, int64(got[0])*16+int64(got[1]), row)
			}
			qwen4WillNeed(spans, w, row, os.Getpagesize())
		}
	}
}
