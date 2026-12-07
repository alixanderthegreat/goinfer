package families

import (
	"bufio"
	"compress/gzip"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/townsendmerino/aikit/embed"
	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/decoder/config"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
)

// The micro checkpoint scripts/qwen4/pin_micro.py writes (a transformers text-only save), and the released
// Qwen/Qwen4-35B-A3B config.json with its model.safetensors.index.json's tensor names (a multimodal save).
var (
	qwen4MicroDir = filepath.Join("..", "..", "..", "decoder", "testdata", "qwen4_moe-tiny")
	qwen4RealDir  = filepath.Join("..", "..", "..", "decoder", "testdata", "qwen4_configs")
)

func resolveQwen4(t *testing.T, dir, name string) *darch.Architecture {
	t.Helper()
	cfg, err := config.Load(os.DirFS(dir), name)
	if err != nil {
		t.Fatal(err)
	}
	a, _, err := Resolve(cfg)
	if err != nil {
		t.Fatalf("Resolve(%s): %v", name, err)
	}
	if a.Qwen4 == nil || a.Qwen35 == nil {
		t.Fatalf("Resolve(%s) gave %s without the qwen4_moe and DeltaNet parameters", name, a.Name)
	}
	return a
}

// TestQwen4Config pins what the adapter resolves from the micro checkpoint's config.json (layer_types spelled
// "indexed_attention", every field written) and from the released config (nested under text_config, layer_types spelled
// "full_attention", seed and norm_topk_prob left to their defaults, MTP under mtp_num_hidden_layers).
func TestQwen4Config(t *testing.T) {
	for _, tc := range []struct {
		name, dir, file string
		want            archparts.Qwen4Params
		hidden, layers  int
		rotary, vocab   int
		experts, topK   int
		moe, shared     int
		mrope           []int
		tableRows       int
	}{{
		name: "micro", dir: qwen4MicroDir, file: "config.json",
		want: archparts.Qwen4Params{
			Indexed: []bool{false, false, false, true, false, false, false, true}, HCCount: 4, HCLowrank: 8,
			IndexerHeads: 4, IndexerHeadDim: 16, IndexerBudget: 12, IndexerCompressRatio: 4,
			PLELayers: []int{1}, PLEEmbedDim: 64, PLEConvKernel: 4, NgramSize: 3, HeadsPerNgram: 2,
			NgramVocabBase: 300, NgramDivisor: 64, NgramSplitParts: 2, NgramSeed: 1234, EOS: 255, DeltaNetGateSigmoid: true,
		},
		hidden: 64, layers: 8, rotary: 8, vocab: 256, experts: 4, topK: 2, moe: 16, shared: 16, mrope: []int{2, 1, 1},
		tableRows: 1280, // primes 307+311+313+317 = 1248, padded to a multiple of 64
	}, {
		name: "Qwen4-35B-A3B", dir: qwen4RealDir, file: "35b-a3b.json",
		want: archparts.Qwen4Params{
			Indexed: slices.Repeat([]bool{false, false, false, true}, 10), HCCount: 4, HCLowrank: 256,
			IndexerHeads: 4, IndexerHeadDim: 128, IndexerBudget: 2048, IndexerCompressRatio: 4,
			PLELayers: []int{1}, PLEEmbedDim: 2048, PLEConvKernel: 4, NgramSize: 3, HeadsPerNgram: 8,
			NgramVocabBase: 10_000_000, NgramDivisor: 512, NgramSplitParts: 128, NgramSeed: 1234, EOS: 248044,
			DeltaNetGateSigmoid: true, MTPLayers: 1,
		},
		hidden: 2048, layers: 40, rotary: 64, vocab: 248320, experts: 256, topK: 8, moe: 512, shared: 512, mrope: []int{11, 11, 10},
		tableRows: 160_003_584, // 16 primes from 10000019 to 10000339, 160003086 rows, padded to a multiple of 512
	}} {
		t.Run(tc.name, func(t *testing.T) {
			a := resolveQwen4(t, tc.dir, tc.file)
			if got := *a.Qwen4; !qwen4ParamsEqual(got, tc.want) {
				t.Errorf("Qwen4 params\n got %+v\nwant %+v", got, tc.want)
			}
			if a.Name != "qwen4_moe" || a.HiddenDim != tc.hidden || a.NumLayers != tc.layers || a.VocabSize != tc.vocab || a.RotaryDim != tc.rotary {
				t.Errorf("%s hidden %d layers %d vocab %d rotary %d, want qwen4_moe %d %d %d %d",
					a.Name, a.HiddenDim, a.NumLayers, a.VocabSize, a.RotaryDim, tc.hidden, tc.layers, tc.vocab, tc.rotary)
			}
			m := a.MoE
			if m.NumExperts != tc.experts || m.TopK != tc.topK || m.IntermediateDim != tc.moe || m.SharedIntermediateDim != tc.shared || !m.NormTopKProb {
				t.Errorf("MoE %+v, want %d experts top-%d widths %d/%d, renormalized", *m, tc.experts, tc.topK, tc.moe, tc.shared)
			}
			if !slices.Equal(a.MRopeSection, tc.mrope) || !a.MRopeInterleaved || !a.RMSAddOne || !a.Qwen35.AttnGate {
				t.Errorf("m-RoPE %v interleaved %v, (1+w) norms %v, q gate %v", a.MRopeSection, a.MRopeInterleaved, a.RMSAddOne, a.Qwen35.AttnGate)
			}
			for i, idx := range tc.want.Indexed {
				if a.LayerIsGlobal(i) != idx || a.LayerIsLinear(i) == idx {
					t.Errorf("layer %d: global %v linear %v, want QSA %v", i, a.LayerIsGlobal(i), a.LayerIsLinear(i), idx)
				}
			}
			if got := a.Qwen4.NgramTableRows(0); got != tc.tableRows {
				t.Errorf("n-gram table rows %d, want %d", got, tc.tableRows)
			}
			if !slices.Contains(a.ResidentFeatures(), darch.FeatQwen4) {
				t.Errorf("ResidentFeatures %v lack FeatQwen4, so a resident backend would run it as Qwen3.5", a.ResidentFeatures())
			}
		})
	}
}

func qwen4ParamsEqual(a, b archparts.Qwen4Params) bool { return reflect.DeepEqual(a, b) }

// TestQwen4Config_defaultsAndRefusals holds the defaults transformers' Qwen4MoeTextConfig gives absent fields, and the
// configs its validate_architecture refuses.
func TestQwen4Config_defaultsAndRefusals(t *testing.T) {
	base := func() *Config {
		cfg, err := config.Load(os.DirFS(qwen4MicroDir), "config.json")
		if err != nil {
			t.Fatal(err)
		}
		return cfg
	}
	cfg := base()
	cfg.Qwen4Fields = config.Qwen4Fields{PLELayerIDs: []int{2, 2}}
	cfg.LayerTypes, cfg.FullAttentionInterval, cfg.HiddenAct = nil, 0, "silu"
	a, _, err := Resolve(cfg)
	if err != nil {
		t.Fatal(err)
	}
	want := archparts.Qwen4Params{
		Indexed: []bool{false, false, false, true, false, false, false, true}, HCCount: 4, HCLowrank: 320,
		IndexerHeads: 4, IndexerHeadDim: 256, IndexerBudget: 2048, IndexerCompressRatio: 4,
		PLELayers: []int{1}, PLEEmbedDim: 64, PLEConvKernel: 4, NgramSize: 3, HeadsPerNgram: 8,
		NgramVocabBase: 20_000_000, NgramDivisor: 128, NgramSplitParts: 512, NgramSeed: 1234, EOS: 255,
	}
	if !qwen4ParamsEqual(*a.Qwen4, want) {
		t.Errorf("defaults\n got %+v\nwant %+v", *a.Qwen4, want)
	}

	for _, tc := range []struct {
		name, want string
		edit       func(*Config)
	}{
		{"two indexer key heads", "indexer_kv_heads", func(c *Config) { c.IndexerKVHeads = 2 }},
		{"budget not whole blocks", "indexer_budget", func(c *Config) { c.IndexerBudget = 10 }},
		{"rotary wider than the indexer head", "rotary width", func(c *Config) { c.IndexerHeadDim = 4 }},
		{"one stream", "hc_count", func(c *Config) { c.HCCount = 1 }},
		{"n-gram block on a QSA layer", "not a linear_attention layer", func(c *Config) { c.PLELayerIDs = []int{4} }},
		{"n-gram layer out of range", "ple_layer_ids", func(c *Config) { c.PLELayerIDs = []int{9} }},
		{"embedding not split over the heads", "ple_embed_dim", func(c *Config) { c.PLEEmbedDim = 66 }},
		{"no EOS to pad the n-gram context", "eos_token_id", func(c *Config) { c.EOSTokenID = nil }},
		{"unknown DeltaNet gate", "output_gate_type", func(c *Config) { c.OutputGateType = "gelu" }},
		{"unknown layer kind", "layer_types", func(c *Config) { c.LayerTypes[0] = "sliding_attention" }},
		{"no shared expert", "shared_expert_intermediate_size", func(c *Config) { c.SharedExpertIntermediateSize = 0 }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg := base()
			tc.edit(cfg)
			if _, _, err := Resolve(cfg); err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Errorf("Resolve = %v, want an error naming %q", err, tc.want)
			}
		})
	}
}

// microIndex reads the micro checkpoint's safetensors header: every tensor's name and shape.
func microIndex(t *testing.T) (map[string][]int, *embed.SafetensorsFile) {
	t.Helper()
	st, err := embed.OpenSafetensorsMmap(filepath.Join(qwen4MicroDir, "model.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = st.Close() })
	index := map[string][]int{}
	for _, n := range st.Names() {
		tt, err := st.Tensor(n)
		if err != nil {
			t.Fatal(err)
		}
		index[n] = tt.Shape
	}
	return index, st
}

// realIndex reads the released checkpoint's tensor names (no shapes: an index.json names tensors only).
func realIndex(t *testing.T) map[string][]int {
	t.Helper()
	f, err := os.Open(filepath.Join(qwen4RealDir, "35b-a3b.tensors.txt.gz"))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	gz, err := gzip.NewReader(f)
	if err != nil {
		t.Fatal(err)
	}
	index := map[string][]int{}
	for sc := bufio.NewScanner(gz); sc.Scan(); {
		index[sc.Text()] = nil
	}
	return index
}

// TestCheckQwen4Tensors holds both checkpoints to the schema: the micro one by name and shape (per-expert MoE tensors, the
// n-gram table in two shards, the hash buffers), the released one by name (model.language_model.*, fused experts, a
// 128-shard table, the MTP head; its 333 vision tensors are passed over). Each plant must turn it red.
func TestCheckQwen4Tensors(t *testing.T) {
	micro, _ := microIndex(t)
	released := realIndex(t)
	for _, tc := range []struct {
		name        string
		dir, cfg    string
		index       map[string][]int
		wantChecked int
	}{
		{"micro", qwen4MicroDir, "config.json", micro, len(micro)},
		{"Qwen4-35B-A3B", qwen4RealDir, "35b-a3b.json", released, len(released) - 333},
	} {
		t.Run(tc.name, func(t *testing.T) {
			a := resolveQwen4(t, tc.dir, tc.cfg)
			n, err := CheckQwen4Tensors(a, tc.index)
			if err != nil {
				t.Fatal(err)
			}
			if n != tc.wantChecked {
				t.Errorf("checked %d tensors, want %d", n, tc.wantChecked)
			}
		})
	}

	a := resolveQwen4(t, qwen4MicroDir, "config.json")
	for _, tc := range []struct {
		name, want string
		plant      func(map[string][]int)
	}{
		{"a missing hyper-connection", "1 missing", func(m map[string][]int) { delete(m, "model.layers.5.mlp_hyper_connection.input_mix_weight_up.weight") }},
		{"a missing indexer", "1 missing", func(m map[string][]int) { delete(m, "model.layers.7.self_attn.indexer.k_layernorm.weight") }},
		{"a stray tensor", "not in the qwen4_moe schema", func(m map[string][]int) { m["model.norm.weight"] = []int{64} }},
		{"a misshapen inject weight", "misshapen", func(m map[string][]int) {
			m["model.layers.0.attn_hyper_connection.block_inject_weight.weight"] = []int{3, 256}
		}},
		{"a misshapen indexer projection", "misshapen", func(m map[string][]int) { m["model.layers.3.self_attn.indexer.index_qk_proj.weight"] = []int{64, 64} }},
		{"a lost n-gram shard", "1 of its 2 shards", func(m map[string][]int) { delete(m, "model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight") }},
		{"a short n-gram shard", "shards hold 1279 rows", func(m map[string][]int) {
			m["model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight"] = []int{639, 16}
		}},
		{"a misshapen hash buffer", "misshapen", func(m map[string][]int) { m["model.layers.1.ple.ple_embedding.layer_multipliers"] = []int{2} }},
		{"MTP tensors the config does not declare", "declares no MTP layers", func(m map[string][]int) { m["mtp.fc_hidden.weight"] = []int{64, 64} }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m, _ := microIndex(t)
			tc.plant(m)
			if _, err := CheckQwen4Tensors(a, m); err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Errorf("CheckQwen4Tensors = %v, want an error naming %q", err, tc.want)
			}
		})
	}
	t.Run("the released index without one MTP tensor", func(t *testing.T) {
		m := realIndex(t)
		delete(m, "mtp.layers.0.self_attn.indexer.index_qk_proj.weight")
		if _, err := CheckQwen4Tensors(resolveQwen4(t, qwen4RealDir, "35b-a3b.json"), m); err == nil || !strings.Contains(err.Error(), "1 missing") {
			t.Errorf("CheckQwen4Tensors = %v, want the missing MTP indexer named", err)
		}
	})
}

// TestQwen4NgramGeometry holds the n-gram hash geometry the Go side derives from the config to the buffers transformers
// saved in the micro checkpoint: the per-head prime table sizes, their offsets, and the splitmix64 multipliers.
func TestQwen4NgramGeometry(t *testing.T) {
	_, st := microIndex(t)
	a := resolveQwen4(t, qwen4MicroDir, "config.json")
	p := a.Qwen4
	read := func(name string) []int64 {
		tt, err := st.Tensor("model.layers.1.ple.ple_embedding." + name)
		if err != nil {
			t.Fatal(err)
		}
		v, err := tt.Int64s()
		if err != nil {
			t.Fatal(err)
		}
		return v
	}
	var sizes, offsets []int64
	off := 0
	for _, s := range p.NgramHeadVocabSizes(0) {
		sizes, offsets = append(sizes, int64(s)), append(offsets, int64(off))
		off += s
	}
	for _, c := range []struct {
		name string
		want []int64
	}{
		{"ngram_heads_vocab_sizes", sizes},
		{"ngram_heads_offsets", offsets},
		{"layer_multipliers", p.NgramMultipliers(a.VocabSize, 0)},
	} {
		if got := read(c.name); !slices.Equal(got, c.want) {
			t.Errorf("%s: checkpoint %v, derived %v", c.name, got, c.want)
		}
	}
	// The released model's multipliers, computed by transformers' _build_layer_multipliers for vocab 248320, seed 1234.
	rel := resolveQwen4(t, qwen4RealDir, "35b-a3b.json").Qwen4
	if got, want := rel.NgramMultipliers(248320, 0), []int64{23703573157769, 20109073645365, 8052911324071}; !slices.Equal(got, want) {
		t.Errorf("released multipliers %v, want %v", got, want)
	}
}
