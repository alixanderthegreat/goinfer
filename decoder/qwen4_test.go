package decoder

import (
	"compress/gzip"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"testing/fstest"
)

// qwen4MicroDir is a random-initialized transformers Qwen4MoeForCausalLM at toy sizes (scripts/qwen4/pin_micro.py): 8 layers,
// two of them Qwen Sparse Attention with an index budget of three 4-token blocks, a 4-stream residual and the n-gram block on
// layer 2 (one-indexed), bf16 weights; golden.json.gz holds transformers' float32 forward of a 48-token prompt.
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

// TestQwen4Micro_loadDeclines loads the micro checkpoint: the config resolves and every tensor matches the schema, and the
// load then refuses with ErrUnsupportedModel saying the forward is not implemented yet, rather than running it as Qwen3.5.
func TestQwen4Micro_loadDeclines(t *testing.T) {
	m, err := Load(qwen4MicroDir, Options{Quant: "f32"})
	if err == nil {
		m.Close()
		t.Fatal("Load of qwen4_moe succeeded; no forward implements it, so it must decline")
	}
	if !errors.Is(err, ErrUnsupportedModel) {
		t.Errorf("Load error %v is not ErrUnsupportedModel", err)
	}
	for _, want := range []string{"qwen4_moe", "tensors check out", "not implemented yet", "Qwen Sparse Attention"} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("Load error %q does not say %q", err, want)
		}
	}
}

// TestQwen4Micro_badCheckpointIsNotTheDecline holds that a checkpoint that does not match its config fails the schema
// check with its own error, not the not-implemented decline: a bad download must not read as a good one this build lacks.
func TestQwen4Micro_badCheckpointIsNotTheDecline(t *testing.T) {
	fsys := fstest.MapFS{}
	for _, n := range []string{"config.json", "model.safetensors"} {
		b, err := os.ReadFile(filepath.Join(qwen4MicroDir, n))
		if err != nil {
			t.Fatal(err)
		}
		fsys["m/"+n] = &fstest.MapFile{Data: b}
	}
	cfg := string(fsys["m/config.json"].Data)
	bad := strings.Replace(cfg, `"hc_lowrank": 8`, `"hc_lowrank": 16`, 1)
	if bad == cfg {
		t.Fatal("the micro config has no hc_lowrank 8 to change")
	}
	fsys["m/config.json"] = &fstest.MapFile{Data: []byte(bad)}
	_, err := LoadWeightsFromFS(fsys, "m")
	if err == nil || errors.Is(err, ErrUnsupportedModel) || !strings.Contains(err.Error(), "misshapen") {
		t.Errorf("LoadWeightsFromFS with hc_lowrank 16 over rank-8 tensors = %v, want the schema's misshapen error", err)
	}
}

// TestQwen4MicroGolden_layout pins the golden's shape against the micro config, so the CPU port that consumes it reads what
// the generator wrote: one row of logits per prompt token, one entry per decoder layer, the indexer's selections for
// exactly the QSA layers, and below the budget every complete block chosen (QSA equals dense causal attention there).
func TestQwen4MicroGolden_layout(t *testing.T) {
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
	cfg, err := loadConfig(os.DirFS(qwen4MicroDir), "config.json")
	if err != nil {
		t.Fatal(err)
	}
	a, _, err := resolveArchitecture(cfg)
	if err != nil {
		t.Fatal(err)
	}
	T, H, hc := len(g.InputIDs), a.HiddenDim, a.Qwen4.HCCount*a.HiddenDim
	if T != 48 || len(g.Logits) != T || len(g.Logits[0]) != a.VocabSize {
		t.Fatalf("%d tokens, logits %dx%d; want 48 tokens of %d logits", T, len(g.Logits), len(g.Logits[0]), a.VocabSize)
	}
	if len(g.Layers) != a.NumLayers || g.PLELayer != a.Qwen4.PLELayers[0] || len(g.PLE) != len(g.Positions) || len(g.PLE[0]) != hc {
		t.Fatalf("%d layers, PLE on layer %d with %d rows; want %d layers, PLE on %d", len(g.Layers), g.PLELayer, len(g.PLE), a.NumLayers, a.Qwen4.PLELayers[0])
	}
	for i, l := range g.Layers {
		if (l.Type == "indexed_attention") != a.Qwen4.Indexed[i] || len(l.Streams) != len(g.Positions) || len(l.Streams[0]) != hc ||
			len(l.Collapsed[0]) != H || len(l.Mixer[0]) != H || len(l.MoE[0]) != H {
			t.Errorf("layer %d (%s): golden rows do not match the config", i, l.Type)
		}
	}
	var qsa []int
	for i, idx := range a.Qwen4.Indexed {
		if idx {
			qsa = append(qsa, i)
		}
	}
	if len(g.Indexer) != len(qsa) {
		t.Fatalf("indexer selections for %d layers, want %d", len(g.Indexer), len(qsa))
	}
	p := a.Qwen4
	sparse := 0
	for k, ix := range g.Indexer {
		if ix.Layer != qsa[k] || ix.Budget != p.IndexerBudget || ix.CompressRatio != p.IndexerCompressRatio || len(ix.Blocks) != T {
			t.Fatalf("indexer %d: layer %d budget %d ratio %d over %d positions", k, ix.Layer, ix.Budget, ix.CompressRatio, len(ix.Blocks))
		}
		for t0 := range T {
			complete := (t0 + 1) / p.IndexerCompressRatio
			if len(ix.Blocks[t0]) > p.IndexerBudget/p.IndexerCompressRatio || len(ix.Scores[t0]) < complete {
				t.Errorf("layer %d position %d: %d blocks chosen from %d scores", ix.Layer, t0, len(ix.Blocks[t0]), len(ix.Scores[t0]))
			}
			if complete <= p.IndexerBudget/p.IndexerCompressRatio && len(ix.Blocks[t0]) != complete {
				t.Errorf("layer %d position %d: under the budget %d of %d complete blocks chosen", ix.Layer, t0, len(ix.Blocks[t0]), complete)
			}
			if complete > p.IndexerBudget/p.IndexerCompressRatio {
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
