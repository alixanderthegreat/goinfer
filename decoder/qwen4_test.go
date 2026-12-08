package decoder

import (
	"compress/gzip"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"maps"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
)

// TestQwen4MoeTiny_textParity verifies CPU forward parity on the tiny Qwen4-MoE fixture
// (4-stream gated residual hyper-connections, 3:1 Gated DeltaNet with sigmoid output gate +
// QSA indexer and block-sparse gated attention, SparseMoE with sigmoid-gated shared expert,
// and PLE hashed n-gram embedding + dilated depthwise conv) against the HF f32 golden.
func TestQwen4MoeTiny_textParity(t *testing.T) {
	raw, err := os.ReadFile("testdata/qwen4_moe_tiny_text_golden.json")
	if err != nil {
		t.Fatalf("read golden: %v", err)
	}
	var g struct {
		PromptIDs       []int     `json:"prompt_ids"`
		Argmax          int       `json:"argmax"`
		LastLogits      []float32 `json:"last_logits"`
		ContinuationIDs []int     `json:"continuation_ids"`
	}
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatalf("parse golden: %v", err)
	}

	m, err := Load("testdata/qwen4-moe-tiny", Options{Backend: "cpu"})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer m.Close()

	if m.w.Arch.Name != "qwen4_moe" {
		t.Fatalf("arch.Name = %q, want qwen4_moe", m.w.Arch.Name)
	}

	c := m.NewCache(0)
	var logits []float32
	for _, id := range g.PromptIDs {
		logits, err = m.forward(id, c)
		if err != nil {
			t.Fatalf("forward(%d): %v", id, err)
		}
	}

	gotArgmax := argmaxF32(logits)
	cos := cosine32(logits, g.LastLogits)
	var maxAbs float64
	for i := range logits {
		if d := math.Abs(float64(logits[i] - g.LastLogits[i])); d > maxAbs {
			maxAbs = d
		}
	}
	t.Logf("qwen4_moe text parity: argmax=%d (want %d) cosine=%.8f maxAbs=%.3e", gotArgmax, g.Argmax, cos, maxAbs)
	if gotArgmax != g.Argmax {
		t.Fatalf("argmax got=%d want=%d (cosine=%.8f maxAbs=%.3e)", gotArgmax, g.Argmax, cos, maxAbs)
	}
	if cos < 0.99999 {
		t.Fatalf("cosine=%.8f < 0.99999", cos)
	}

	cont := []int{gotArgmax}
	cur := gotArgmax
	for len(cont) < len(g.ContinuationIDs) {
		logits, err = m.forward(cur, c)
		if err != nil {
			t.Fatalf("decode(%d): %v", cur, err)
		}
		cur = argmaxF32(logits)
		cont = append(cont, cur)
	}
	for i := range g.ContinuationIDs {
		if cont[i] != g.ContinuationIDs[i] {
			t.Fatalf("continuation mismatch at %d: got %v want %v", i, cont, g.ContinuationIDs)
		}
	}
}

// qwen4MicroDir is a random-initialized transformers Qwen4MoeForCausalLM at toy sizes (scripts/qwen4/pin_micro.py): 8 layers,
// two of them Qwen Sparse Attention with an index budget of three 4-token blocks, a 4-stream residual and the n-gram block on
// layer 2 (one-indexed), bf16 weights in transformers 5.26's save layout; golden.json.gz holds transformers' float32 forward
// of a 48-token prompt. backend/cuda's QSA kernel tests read the same golden.
const qwen4MicroDir = "testdata/qwen4_moe-tiny"

// qwen4MicroGolden is the golden's layout (the generator's header says what each field holds).
type qwen4MicroGolden struct {
	InputIDs  []int       `json:"input_ids"`
	Positions []int       `json:"positions"`
	Logits    [][]float32 `json:"logits"`
	Layers    []struct {
		Type      string      `json:"type"`
		Streams   [][]float32 `json:"streams"`
		Collapsed [][]float32 `json:"collapsed"`
		Mixer     [][]float32 `json:"mixer"`
		MoE       [][]float32 `json:"moe"`
	} `json:"layers"`
	PLE         [][]float32 `json:"ple"`
	PLELayer    int         `json:"ple_layer"`
	FinalHidden [][]float32 `json:"final_hidden"`
	Indexer     []struct {
		Layer         int          `json:"layer"`
		Budget        int          `json:"budget"`
		CompressRatio int          `json:"compress_ratio"`
		Scores        [][]*float32 `json:"scores"`
		Blocks        [][]int      `json:"blocks"`
		Tail          [][]int      `json:"tail"`
	} `json:"indexer"`
	CachedMaxAbsDiff float64 `json:"cached_max_abs_diff"`
}

func readQwen4MicroGolden(t *testing.T) qwen4MicroGolden {
	t.Helper()
	f, err := os.Open(filepath.Join(qwen4MicroDir, "golden.json.gz"))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	gz, err := gzip.NewReader(f)
	if err != nil {
		t.Fatal(err)
	}
	var g qwen4MicroGolden
	if err := json.NewDecoder(gz).Decode(&g); err != nil {
		t.Fatal(err)
	}
	return g
}

// TestQwen4MicroGolden_layout pins the golden's shape against the micro config, so a consumer reads what the generator
// wrote: one row of logits per prompt token, one entry per decoder layer, the indexer's selections for exactly the QSA
// layers, and below the budget every complete block chosen (QSA equals dense causal attention there).
func TestQwen4MicroGolden_layout(t *testing.T) {
	g := readQwen4MicroGolden(t)
	cfg, err := loadConfig(os.DirFS(qwen4MicroDir), "config.json")
	if err != nil {
		t.Fatal(err)
	}
	a, _, err := resolveArchitecture(cfg)
	if err != nil {
		t.Fatal(err)
	}
	p := a.Qwen4
	T, H, hc := len(g.InputIDs), a.HiddenDim, p.HCCount*a.HiddenDim
	if T != 48 || len(g.Logits) != T || len(g.Logits[0]) != a.VocabSize {
		t.Fatalf("%d tokens, logits %dx%d; want 48 tokens of %d logits", T, len(g.Logits), len(g.Logits[0]), a.VocabSize)
	}
	if len(g.Layers) != a.NumLayers || g.PLELayer != p.PLELayerIDs[0]-1 || len(g.PLE) != len(g.Positions) || len(g.PLE[0]) != hc {
		t.Fatalf("%d layers, PLE on layer %d with %d rows; want %d layers, PLE on %d", len(g.Layers), g.PLELayer, len(g.PLE), a.NumLayers, p.PLELayerIDs[0]-1)
	}
	var qsa []int
	for i, l := range g.Layers {
		if !a.IsLinearLayer(i) {
			qsa = append(qsa, i)
		}
		if (l.Type == "indexed_attention") == a.IsLinearLayer(i) || len(l.Streams) != len(g.Positions) || len(l.Streams[0]) != hc ||
			len(l.Collapsed[0]) != H || len(l.Mixer[0]) != H || len(l.MoE[0]) != H {
			t.Errorf("layer %d (%s): golden rows do not match the config", i, l.Type)
		}
	}
	if len(g.Indexer) != len(qsa) {
		t.Fatalf("indexer selections for %d layers, want %d", len(g.Indexer), len(qsa))
	}
	sparse, k := 0, p.IndexerBudget/p.IndexerCompressRatio
	for i, ix := range g.Indexer {
		if ix.Layer != qsa[i] || ix.Budget != p.IndexerBudget || ix.CompressRatio != p.IndexerCompressRatio || len(ix.Blocks) != T {
			t.Fatalf("indexer %d: layer %d budget %d ratio %d over %d positions", i, ix.Layer, ix.Budget, ix.CompressRatio, len(ix.Blocks))
		}
		for t0 := range T {
			complete := (t0 + 1) / p.IndexerCompressRatio
			if len(ix.Blocks[t0]) > k || len(ix.Scores[t0]) < complete {
				t.Errorf("layer %d position %d: %d blocks chosen from %d scores", ix.Layer, t0, len(ix.Blocks[t0]), len(ix.Scores[t0]))
			}
			if complete <= k && len(ix.Blocks[t0]) != complete {
				t.Errorf("layer %d position %d: under the budget %d of %d complete blocks chosen", ix.Layer, t0, len(ix.Blocks[t0]), complete)
			}
			if complete > k {
				sparse++
			}
		}
	}
	if sparse == 0 {
		t.Error("no position exceeds the index budget, so the golden never exercises the top-k")
	}
	if g.CachedMaxAbsDiff > 1e-4 {
		t.Errorf("transformers' cached decode differs from its full forward by %g", g.CachedMaxAbsDiff)
	}
}

// qwen4MicroLayoutGap is why the qwen4_moe loader cannot read the micro checkpoint as transformers 5.26 saved it: the loader
// reads the fused experts (mlp.experts.gate_up_proj / down_proj) and the n-gram table as ngram_embedding.weight or
// ngram_embedding_parts.<k>.weight, and the save holds one tensor per expert and projection (mlp.experts.<e>.gate_proj.weight
// and so on) and the table as ngram_embedding.shard_<k>.weight, the name the released checkpoint's index uses too.
const qwen4MicroLayoutGap = "the loader reads fused experts and ngram_embedding_parts.<k>, the save holds per-expert tensors and ngram_embedding.shard_<k>"

// TestQwen4Micro_loadAsSaved loads the micro checkpoint as written. It skips, naming the layout gap, while the loader
// refuses one of the two layouts the save uses; any other failure, or a load that succeeds, is reported.
func TestQwen4Micro_loadAsSaved(t *testing.T) {
	m, err := Load(qwen4MicroDir, Options{Backend: "cpu"})
	if err == nil {
		m.Close()
		t.Fatal("the micro checkpoint now loads as saved: run its golden on this load in TestQwen4Micro_parity and drop qwen4MicroLayoutGap")
	}
	if strings.Contains(err.Error(), "mlp.experts.gate_up_proj") || strings.Contains(err.Error(), "ngram_embedding") {
		t.Skipf("%s: %v", qwen4MicroLayoutGap, err)
	}
	t.Fatalf("Load: %v", err)
}

// TestQwen4Micro_parity runs the micro golden through the CPU forward, on a copy of the checkpoint renamed to the layout the
// loader reads (qwen4MicroLayoutGap; values unchanged, widened from bf16 to f32 exactly): every prompt position's logits
// against transformers' float32 forward. A position where the golden's indexer met an exact score tie at the top-k
// boundary is held to a looser bar: transformers' topk breaks such a tie arbitrarily, the forward to the lower block.
func TestQwen4Micro_parity(t *testing.T) {
	g := readQwen4MicroGolden(t)
	dir := t.TempDir()
	if err := qwen4RelayoutMicro(qwen4MicroDir, dir); err != nil {
		t.Fatal(err)
	}
	m, err := Load(dir, Options{Backend: "cpu"})
	if err != nil {
		t.Fatalf("Load of the relaid micro checkpoint: %v", err)
	}
	defer m.Close()

	tied := map[int]bool{}
	for _, ix := range g.Indexer {
		k := ix.Budget / ix.CompressRatio
		for pos, row := range ix.Scores {
			var s []float32 // the complete blocks' scores: the row also carries later blocks', which the causal mask drops
			for _, v := range row[:min(len(row), (pos+1)/ix.CompressRatio)] {
				if v != nil {
					s = append(s, *v)
				}
			}
			slices.Sort(s)
			slices.Reverse(s)
			if len(s) > k && s[k-1] == s[k] {
				tied[pos] = true
			}
		}
	}
	c := m.NewCache(0)
	for pos, id := range g.InputIDs {
		logits, err := m.forward(id, c)
		if err != nil {
			t.Fatalf("forward(%d) at %d: %v", id, pos, err)
		}
		want := g.Logits[pos]
		var maxAbs float64
		for i := range logits {
			maxAbs = max(maxAbs, math.Abs(float64(logits[i]-want[i])))
		}
		cos := cosine32(logits, want)
		switch {
		case tied[pos]:
			if cos < 0.999 {
				t.Errorf("position %d (an indexer tie): cosine %.6f < 0.999", pos, cos)
			}
		case argmaxF32(logits) != argmaxF32(want) || maxAbs > 1e-4:
			t.Errorf("position %d: argmax %d (want %d), max|diff| %.3g, cosine %.8f", pos, argmaxF32(logits), argmaxF32(want), maxAbs, cos)
		}
	}
	if len(tied) == 0 || len(tied) > 2 {
		t.Errorf("%d positions with an indexer tie, want 1 or 2: the golden changed", len(tied))
	}
}

// qwen4RelayoutMicro writes src's checkpoint to dst in the layout the qwen4_moe loader reads: per-expert gate, up and down
// projections fused into mlp.experts.gate_up_proj [E, 2I, H] (gate rows first) and mlp.experts.down_proj [E, H, I], the
// n-gram shards renamed ngram_embedding_parts.<k>.weight, every float tensor widened to F32. config.json is copied.
func qwen4RelayoutMicro(src, dst string) error {
	cfg, err := os.ReadFile(filepath.Join(src, "config.json"))
	if err != nil {
		return err
	}
	if err := os.WriteFile(filepath.Join(dst, "config.json"), cfg, 0o644); err != nil {
		return err
	}
	raw, err := os.ReadFile(filepath.Join(src, "model.safetensors"))
	if err != nil {
		return err
	}
	n := binary.LittleEndian.Uint64(raw)
	var hdr map[string]json.RawMessage
	if err := json.Unmarshal(raw[8:8+n], &hdr); err != nil {
		return err
	}
	data := raw[8+n:]
	type entry struct {
		DType   string   `json:"dtype"`
		Shape   []int    `json:"shape"`
		Offsets [2]int64 `json:"data_offsets"`
	}
	in := map[string]entry{}
	for k, v := range hdr {
		if k == "__metadata__" {
			continue
		}
		var e entry
		if err := json.Unmarshal(v, &e); err != nil {
			return err
		}
		in[k] = e
	}
	// widened is a tensor's bytes as F32 (bf16 widens exactly by a 16-bit shift); other dtypes pass as stored.
	widened := func(e entry) ([]byte, string) {
		b := data[e.Offsets[0]:e.Offsets[1]]
		if e.DType != "BF16" {
			return b, e.DType
		}
		out := make([]byte, 2*len(b))
		for i := 0; i < len(b); i += 2 {
			binary.LittleEndian.PutUint32(out[2*i:], uint32(binary.LittleEndian.Uint16(b[i:]))<<16)
		}
		return out, "F32"
	}
	type tensor struct {
		dtype string
		shape []int
		data  []byte
	}
	out := map[string]tensor{}
	experts := map[string]int{} // layer prefix -> expert count
	for name, e := range in {
		if pre, rest, ok := strings.Cut(name, "mlp.experts."); ok {
			if e, _, ok := strings.Cut(rest, "."); ok {
				if i, err := strconv.Atoi(e); err == nil {
					experts[pre] = max(experts[pre], i+1)
					continue
				}
			}
		}
		b, dt := widened(e)
		if pre, rest, ok := strings.Cut(name, "ngram_embedding.shard_"); ok {
			name = pre + "ngram_embedding_parts." + rest
		}
		out[name] = tensor{dt, e.Shape, b}
	}
	for pre, ne := range experts {
		var gu, dn []byte
		var I, H int
		for e := range ne {
			p := fmt.Sprintf("%smlp.experts.%d.", pre, e)
			g, _ := widened(in[p+"gate_proj.weight"])
			u, _ := widened(in[p+"up_proj.weight"])
			d, _ := widened(in[p+"down_proj.weight"])
			gu = append(append(gu, g...), u...)
			dn = append(dn, d...)
			I, H = in[p+"gate_proj.weight"].Shape[0], in[p+"gate_proj.weight"].Shape[1]
		}
		out[pre+"mlp.experts.gate_up_proj"] = tensor{"F32", []int{ne, 2 * I, H}, gu}
		out[pre+"mlp.experts.down_proj"] = tensor{"F32", []int{ne, H, I}, dn}
	}
	names := slices.Sorted(maps.Keys(out))
	hdrOut := map[string]any{}
	var body []byte
	for _, k := range names {
		tt := out[k]
		hdrOut[k] = map[string]any{"dtype": tt.dtype, "shape": tt.shape, "data_offsets": []int{len(body), len(body) + len(tt.data)}}
		body = append(body, tt.data...)
	}
	h, err := json.Marshal(hdrOut)
	if err != nil {
		return err
	}
	for len(h)%8 != 0 {
		h = append(h, ' ')
	}
	file := binary.LittleEndian.AppendUint64(nil, uint64(len(h)))
	file = append(append(file, h...), body...)
	return os.WriteFile(filepath.Join(dst, "model.safetensors"), file, 0o644)
}
