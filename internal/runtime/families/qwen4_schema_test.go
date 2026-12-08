package families

import (
	"bufio"
	"compress/gzip"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/townsendmerino/aikit/v2/safetensors"
	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/decoder/config"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
)

// The checkpoints qwen4Architecture is held to here: the micro checkpoint scripts/qwen4/pin_micro.py writes (a transformers
// 5.26 text-only save: per-expert MoE tensors, the n-gram table in shards), the tiny fixture the CPU forward's golden runs
// on (fused experts, one table), and the released Qwen/Qwen4-35B-A3B config.json with its model.safetensors.index.json's
// tensor names (a multimodal save: fused experts, a 128-shard table, an MTP head).
var (
	qwen4MicroDir = filepath.Join("..", "..", "..", "decoder", "testdata", "qwen4_moe-tiny")
	qwen4TinyDir  = filepath.Join("..", "..", "..", "decoder", "testdata", "qwen4-moe-tiny")
	qwen4RealDir  = filepath.Join("..", "..", "..", "decoder", "testdata", "qwen4_configs")
)

func resolveQwen4(t *testing.T, dir, name string) (*darch.Architecture, *Config) {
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
	return a, cfg
}

// TestQwen4Config_released pins what qwen4Architecture resolves from the released config (nested under text_config,
// layer_types spelled "full_attention", seed left to its default) and from the micro one (layer_types spelled
// "indexed_attention").
func TestQwen4Config_released(t *testing.T) {
	for _, tc := range []struct {
		name, dir, file string
		want            archparts.Qwen4Params
		qsa             []bool
		hidden, layers  int
		rotary, vocab   int
		experts, topK   int
		moe, shared     int
		mrope           []int
	}{{
		name: "micro", dir: qwen4MicroDir, file: "config.json",
		want: archparts.Qwen4Params{
			HCCount: 4, HCLowrank: 8, PLELayerIDs: []int{2}, PLEEmbedDim: 64, PLEConvKernelSize: 4, NgramSize: 3, HeadsPerNgram: 2,
			NgramVocabSizeBase: 300, NgramVocabDivisor: 64, Seed: 1234, IndexerNHeads: 4, IndexerKVHeads: 1, IndexerHeadDim: 16,
			IndexerBudget: 12, IndexerCompressRatio: 4, OutputGateSigmoid: true, EOSTokenID: 255,
		},
		qsa:    []bool{false, false, false, true, false, false, false, true},
		hidden: 64, layers: 8, rotary: 8, vocab: 256, experts: 4, topK: 2, moe: 16, shared: 16, mrope: []int{2, 1, 1},
	}, {
		name: "Qwen4-35B-A3B", dir: qwen4RealDir, file: "35b-a3b.json",
		want: archparts.Qwen4Params{
			HCCount: 4, HCLowrank: 256, PLELayerIDs: []int{2}, PLEEmbedDim: 2048, PLEConvKernelSize: 4, NgramSize: 3, HeadsPerNgram: 8,
			NgramVocabSizeBase: 10_000_000, NgramVocabDivisor: 512, Seed: 1234, IndexerNHeads: 4, IndexerKVHeads: 1, IndexerHeadDim: 128,
			IndexerBudget: 2048, IndexerCompressRatio: 4, OutputGateSigmoid: true, EOSTokenID: 248044,
		},
		qsa:    slices.Repeat([]bool{false, false, false, true}, 10),
		hidden: 2048, layers: 40, rotary: 64, vocab: 248320, experts: 256, topK: 8, moe: 512, shared: 512, mrope: []int{11, 11, 10},
	}} {
		t.Run(tc.name, func(t *testing.T) {
			a, _ := resolveQwen4(t, tc.dir, tc.file)
			if got := *a.Qwen4; !reflect.DeepEqual(got, tc.want) {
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
			for i, q := range tc.qsa {
				if a.LayerIsGlobal(i) != q || a.LayerIsLinear(i) == q {
					t.Errorf("layer %d: global %v linear %v, want QSA %v", i, a.LayerIsGlobal(i), a.LayerIsLinear(i), q)
				}
			}
		})
	}
}

// qwen4MTPLayers is the MTP layer count a config.json declares (text_config.mtp_num_hidden_layers or num_mtp_layers),
// which the family's config does not parse because no forward reads the MTP head.
func qwen4MTPLayers(t *testing.T, path string) int {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var c struct {
		TextConfig map[string]json.RawMessage `json:"text_config"`
	}
	var top map[string]json.RawMessage
	if err := json.Unmarshal(b, &c); err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(b, &top); err != nil {
		t.Fatal(err)
	}
	for _, m := range []map[string]json.RawMessage{c.TextConfig, top} {
		for _, k := range []string{"mtp_num_hidden_layers", "num_mtp_layers"} {
			if v, ok := m[k]; ok && string(v) != "null" {
				n, err := strconv.Atoi(string(v))
				if err != nil {
					t.Fatalf("%s: %s = %s", path, k, v)
				}
				return n
			}
		}
	}
	return 0
}

// checkQwen4Tensors holds a qwen4_moe checkpoint's tensor index (name → shape; a nil shape is unknown, as in a
// model.safetensors.index.json, which names tensors only) to the family's schema, built from a: every text-decoder tensor
// present with its shape, nothing unaccounted for. It accepts both MoE layouts (one tensor per expert and projection, or
// the fused mlp.experts.gate_up_proj / down_proj without a .weight suffix), both prefixes (model.* and the multimodal
// model.language_model.*), and the n-gram table whole or in exactly splitParts shards (ngram_embedding.shard_<k>.weight).
// The vision tower (model.visual.*) is passed over; MTP tensors (mtp.*) are held to mtpLayers decoder layers plus the MTP
// head's own projections and norms. It returns how many tensors it checked.
func checkQwen4Tensors(a *darch.Architecture, splitParts, mtpLayers int, index map[string][]int) (int, error) {
	prefix := "model."
	if _, ok := index["model.language_model.embed_tokens.weight"]; ok {
		prefix = "model.language_model."
	}
	_, fused := index[prefix+"layers.0.mlp.experts.gate_up_proj"]
	s := qwen4Schema{a: a, splitParts: splitParts, want: map[string][]int{}, optional: map[string]bool{}, shards: map[string]bool{}}

	H, hc := a.HiddenDim, a.Qwen4.HCCount*a.HiddenDim
	s.add(prefix+"embed_tokens.weight", a.VocabSize, H)
	s.add("lm_head.weight", a.VocabSize, H)
	s.optional["lm_head.weight"] = true // a tied head has none
	s.mixer(prefix + "hyper_connection_mixer.")
	for i := range a.NumLayers {
		s.layer(fmt.Sprintf("%slayers.%d.", prefix, i), !a.LayerIsLinear(i), fused)
		if k := a.Qwen4.PLEIndexOf(i); k >= 0 {
			if err := s.ple(fmt.Sprintf("%slayers.%d.ple.", prefix, i), k, index); err != nil {
				return 0, err
			}
		}
	}
	mtp := false
	for n := range index {
		mtp = mtp || strings.HasPrefix(n, "mtp.")
	}
	if mtp {
		if mtpLayers == 0 {
			return 0, fmt.Errorf("decoder(qwen4_moe): the checkpoint has mtp.* tensors but the config declares no MTP layers")
		}
		_, mtpFused := index["mtp.layers.0.mlp.experts.gate_up_proj"]
		s.add("mtp.fc_embedding.weight", H, H)
		s.add("mtp.fc_hidden.weight", H, H)
		s.add("mtp.pre_fc_norm_embedding.weight", H)
		s.add("mtp.pre_fc_norm_hidden.weight", hc)
		s.mixer("mtp.hyper_connection_mixer.")
		for k := range mtpLayers {
			s.layer(fmt.Sprintf("mtp.layers.%d.", k), true, mtpFused)
		}
	}

	var missing, unexpected, misshapen []string
	for n, shape := range s.want {
		got, ok := index[n]
		switch {
		case !ok:
			if !s.optional[n] {
				missing = append(missing, n)
			}
		case got != nil && !slices.Equal(got, shape):
			misshapen = append(misshapen, fmt.Sprintf("%s %v (want %v)", n, got, shape))
		}
	}
	checked := 0
	for n := range index {
		_, known := s.want[n]
		switch {
		case known || s.shards[n]:
			checked++
		case strings.HasPrefix(n, "model.visual."):
		default:
			unexpected = append(unexpected, n)
		}
	}
	var errs []string
	for _, l := range []struct {
		what  string
		names []string
	}{{"missing", missing}, {"misshapen", misshapen}, {"not in the qwen4_moe schema", unexpected}} {
		if len(l.names) > 0 {
			slices.Sort(l.names)
			errs = append(errs, fmt.Sprintf("%d %s (%s)", len(l.names), l.what, strings.Join(l.names[:min(len(l.names), 4)], ", ")))
		}
	}
	if len(errs) > 0 {
		return 0, fmt.Errorf("decoder(qwen4_moe): the checkpoint's tensors do not match the schema: %s", strings.Join(errs, "; "))
	}
	return checked, nil
}

// qwen4Schema accumulates the expected tensors: want maps a name to its shape, optional marks names a checkpoint may omit,
// and shards marks n-gram table shards already checked against the table's geometry.
type qwen4Schema struct {
	a          *darch.Architecture
	splitParts int
	want       map[string][]int
	optional   map[string]bool
	shards     map[string]bool
}

func (s *qwen4Schema) add(name string, shape ...int) { s.want[name] = shape }

// mixer adds a hyper-connection's tensors under prefix: the grouped RMSNorm over the streams and the low-rank input mixer.
func (s *qwen4Schema) mixer(prefix string) {
	hc, r := s.a.Qwen4.HCCount*s.a.HiddenDim, s.a.Qwen4.HCLowrank
	s.add(prefix+"hc_norm.weight", hc)
	s.add(prefix+"input_mix_weight_down.weight", r, hc)
	s.add(prefix+"input_mix_weight_up.weight", hc, r)
}

// layer adds one decoder layer's tensors under prefix: its two hyper-connections (each with the block-inject weights), its
// mixer (Qwen Sparse Attention with its indexer when qsa, else Gated DeltaNet) and its MoE block, fused or per expert.
func (s *qwen4Schema) layer(prefix string, qsa, fused bool) {
	a, p := s.a, s.a.Qwen4
	H, hc := a.HiddenDim, p.HCCount*a.HiddenDim
	for _, h := range []string{"attn_hyper_connection.", "mlp_hyper_connection."} {
		s.mixer(prefix + h)
		s.add(prefix+h+"block_inject_weight.weight", p.HCCount, hc)
	}
	if qsa {
		q, kv, hd := a.NumHeads*a.HeadDim, a.NumKVHeads*a.HeadDim, a.HeadDim
		s.add(prefix+"self_attn.q_proj.weight", 2*q, H) // [query ‖ gate] per head
		s.add(prefix+"self_attn.k_proj.weight", kv, H)
		s.add(prefix+"self_attn.v_proj.weight", kv, H)
		s.add(prefix+"self_attn.o_proj.weight", H, q)
		s.add(prefix+"self_attn.q_norm.weight", hd)
		s.add(prefix+"self_attn.k_norm.weight", hd)
		s.add(prefix+"self_attn.indexer.index_qk_proj.weight", (p.IndexerNHeads+p.IndexerKVHeads)*p.IndexerHeadDim, H)
		s.add(prefix+"self_attn.indexer.q_layernorm.weight", p.IndexerHeadDim)
		s.add(prefix+"self_attn.indexer.k_layernorm.weight", p.IndexerHeadDim)
	} else {
		d := a.Qwen35
		kd, vd, nv := d.NumKeyHeads*d.KeyHeadDim, d.NumValueHeads*d.ValueHeadDim, d.NumValueHeads
		s.add(prefix+"linear_attn.in_proj_qkv.weight", 2*kd+vd, H)
		s.add(prefix+"linear_attn.in_proj_z.weight", vd, H)
		s.add(prefix+"linear_attn.in_proj_b.weight", nv, H)
		s.add(prefix+"linear_attn.in_proj_a.weight", nv, H)
		s.add(prefix+"linear_attn.conv1d.weight", 2*kd+vd, 1, d.ConvKernel)
		s.add(prefix+"linear_attn.dt_bias", nv)
		s.add(prefix+"linear_attn.A_log", nv)
		s.add(prefix+"linear_attn.norm.weight", d.ValueHeadDim)
		s.add(prefix+"linear_attn.out_proj.weight", H, vd)
	}
	m := a.MoE
	s.add(prefix+"mlp.gate.weight", m.NumExperts, H)
	if fused {
		s.add(prefix+"mlp.experts.gate_up_proj", m.NumExperts, 2*m.IntermediateDim, H)
		s.add(prefix+"mlp.experts.down_proj", m.NumExperts, H, m.IntermediateDim)
	} else {
		for e := range m.NumExperts {
			ep := prefix + "mlp.experts." + strconv.Itoa(e) + "."
			s.add(ep+"gate_proj.weight", m.IntermediateDim, H)
			s.add(ep+"up_proj.weight", m.IntermediateDim, H)
			s.add(ep+"down_proj.weight", H, m.IntermediateDim)
		}
	}
	si := m.SharedIntermediateDim
	s.add(prefix+"mlp.shared_expert.gate_proj.weight", si, H)
	s.add(prefix+"mlp.shared_expert.up_proj.weight", si, H)
	s.add(prefix+"mlp.shared_expert.down_proj.weight", H, si)
	s.add(prefix+"mlp.shared_expert_gate.weight", 1, H)
}

// ple adds the n-gram block at the pleIndex-th n-gram layer under prefix: its key and value projections, the three grouped
// norms, the dilated depthwise conv, the hash buffers, and the n-gram table, whole or in exactly splitParts row shards whose
// rows sum to the table's (each head's table is the next prime from the vocabulary base, the total padded to the divisor).
func (s *qwen4Schema) ple(prefix string, pleIndex int, index map[string][]int) error {
	a, p := s.a, s.a.Qwen4
	H, hc, e := a.HiddenDim, p.HCCount*a.HiddenDim, p.PLEEmbedDim
	heads := (p.NgramSize - 1) * p.HeadsPerNgram
	s.add(prefix+"key_proj.weight", hc, e)
	s.add(prefix+"value_proj.weight", H, e)
	for _, n := range []string{"norm_key", "norm_query", "norm_conv"} {
		s.add(prefix+n+".weight", hc)
	}
	s.add(prefix+"conv1d.weight", hc, 1, p.PLEConvKernelSize)
	s.add(prefix+"ple_embedding.layer_multipliers", p.NgramSize)
	s.add(prefix+"ple_embedding.ngram_heads_offsets", heads)
	s.add(prefix+"ple_embedding.ngram_heads_vocab_sizes", heads)

	rows, dim := qwen4NgramTableRows(p, pleIndex), e/heads
	table := prefix + "ple_embedding.ngram_embedding."
	if _, whole := index[table+"weight"]; whole {
		s.add(table+"weight", rows, dim)
		return nil
	}
	var got []int
	sum := 0
	for n, shape := range index {
		rest, ok := strings.CutPrefix(n, table+"shard_")
		if !ok {
			continue
		}
		k, err := strconv.Atoi(strings.TrimSuffix(rest, ".weight"))
		if err != nil || !strings.HasSuffix(rest, ".weight") || k < 0 || k >= s.splitParts {
			return fmt.Errorf("decoder(qwen4_moe): %s is not one of the n-gram table's %d shards", n, s.splitParts)
		}
		got = append(got, k)
		s.shards[n] = true
		if shape != nil {
			if len(shape) != 2 || shape[1] != dim {
				return fmt.Errorf("decoder(qwen4_moe): n-gram table shard %s is %v, want [rows %d]", n, shape, dim)
			}
			sum += shape[0]
		}
	}
	if len(got) != s.splitParts {
		return fmt.Errorf("decoder(qwen4_moe): %sweight is absent and %d of its %d shards are present", table, len(got), s.splitParts)
	}
	if sum != 0 && sum != rows {
		return fmt.Errorf("decoder(qwen4_moe): the n-gram table's shards hold %d rows, want %d", sum, rows)
	}
	return nil
}

// qwen4NgramTableRows is the n-gram table's row count at pleIndex: each head's size is the next prime from the vocabulary
// base, each layer's heads continuing where the previous layer's stopped, the total padded to a multiple of the divisor
// (transformers' Qwen4MoeTextNGramEmbedding).
func qwen4NgramTableRows(p *archparts.Qwen4Params, pleIndex int) int {
	heads := (p.NgramSize - 1) * p.HeadsPerNgram
	skip, total, found := pleIndex*heads, 0, 0
	for n := p.NgramVocabSizeBase; found < heads; n++ {
		if !qwen4IsPrime(n) {
			continue
		}
		if skip > 0 {
			skip--
			continue
		}
		total += n
		found++
	}
	return (total + p.NgramVocabDivisor - 1) / p.NgramVocabDivisor * p.NgramVocabDivisor
}

func qwen4IsPrime(n int) bool {
	if n < 2 {
		return false
	}
	if n%2 == 0 {
		return n == 2
	}
	for d := 3; d*d <= n; d += 2 {
		if n%d == 0 {
			return false
		}
	}
	return true
}

// safetensorsIndex reads a checkpoint's safetensors header: every tensor's name and shape.
func safetensorsIndex(t *testing.T, path string) map[string][]int {
	t.Helper()
	st, err := safetensors.OpenSafetensorsMmap(path)
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()
	index := map[string][]int{}
	for _, n := range st.Names() {
		tt, err := st.Tensor(n)
		if err != nil {
			t.Fatal(err)
		}
		index[n] = tt.Shape
	}
	return index
}

// releasedIndex reads the released checkpoint's tensor names (no shapes: an index.json names tensors only).
func releasedIndex(t *testing.T) map[string][]int {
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

// TestQwen4Schema_checkpoints holds three checkpoints to the schema built from qwen4Architecture's descriptor: the micro
// and tiny ones by name and shape, the released one by name (its 333 vision tensors passed over). A descriptor that
// misreads the config (a width, a layer kind, the n-gram layer) fails here on the released model's names before any load.
func TestQwen4Schema_checkpoints(t *testing.T) {
	for _, tc := range []struct {
		name, dir, cfg string
		index          map[string][]int
		skipped        int
	}{
		{"micro", qwen4MicroDir, "config.json", safetensorsIndex(t, filepath.Join(qwen4MicroDir, "model.safetensors")), 0},
		{"tiny", qwen4TinyDir, "config.json", safetensorsIndex(t, filepath.Join(qwen4TinyDir, "model.safetensors")), 0},
		{"Qwen4-35B-A3B", qwen4RealDir, "35b-a3b.json", releasedIndex(t), 333},
	} {
		t.Run(tc.name, func(t *testing.T) {
			a, cfg := resolveQwen4(t, tc.dir, tc.cfg)
			n, err := checkQwen4Tensors(a, cfg.Qwen4.SplitNgramParts, qwen4MTPLayers(t, filepath.Join(tc.dir, tc.cfg)), tc.index)
			if err != nil {
				t.Fatal(err)
			}
			if want := len(tc.index) - tc.skipped; n != want {
				t.Errorf("checked %d tensors, want %d", n, want)
			}
		})
	}
}

// TestQwen4Schema_plants turns the schema red on each kind of damage, so TestQwen4Schema_checkpoints's passes mean something.
func TestQwen4Schema_plants(t *testing.T) {
	a, cfg := resolveQwen4(t, qwen4MicroDir, "config.json")
	parts := cfg.Qwen4.SplitNgramParts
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
			m := safetensorsIndex(t, filepath.Join(qwen4MicroDir, "model.safetensors"))
			tc.plant(m)
			if _, err := checkQwen4Tensors(a, parts, 0, m); err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Errorf("checkQwen4Tensors = %v, want an error naming %q", err, tc.want)
			}
		})
	}
	t.Run("the released index without one MTP tensor", func(t *testing.T) {
		m := releasedIndex(t)
		delete(m, "mtp.layers.0.self_attn.indexer.index_qk_proj.weight")
		ra, rcfg := resolveQwen4(t, qwen4RealDir, "35b-a3b.json")
		mtp := qwen4MTPLayers(t, filepath.Join(qwen4RealDir, "35b-a3b.json"))
		if _, err := checkQwen4Tensors(ra, rcfg.Qwen4.SplitNgramParts, mtp, m); err == nil || !strings.Contains(err.Error(), "1 missing") {
			t.Errorf("checkQwen4Tensors = %v, want the missing MTP indexer named", err)
		}
	})
}
