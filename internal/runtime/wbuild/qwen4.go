package wbuild

import (
	"fmt"
	"slices"
	"strconv"
	"strings"

	"github.com/townsendmerino/aikit/embed"
	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
	"github.com/townsendmerino/goinfer/internal/runtime/families"
)

// checkQwen4 holds a qwen4_moe safetensors checkpoint's tensors to families.CheckQwen4Tensors before anything loads, so a
// checkpoint that does not match its config fails with the schema's own error (missing, misshapen or unexpected names).
func checkQwen4(arch *darch.Architecture, st *embed.SafetensorsFile) error {
	index := make(map[string][]int)
	for _, n := range st.Names() {
		t, err := st.Tensor(n)
		if err != nil {
			return fmt.Errorf("decoder(qwen4_moe): %s: %w", n, err)
		}
		index[n] = t.Shape
	}
	_, err := families.CheckQwen4Tensors(arch, index)
	return err
}

// loadQwen4LayerThen loads layer i's qwen4_moe tensors (loadQwen4Layer), then the rest of the layer as the Qwen3.5 hybrid's.
func (b *stBuild) loadQwen4LayerThen(i int) error {
	if err := b.loadQwen4Layer(i, &b.w.Layers[i]); err != nil {
		return err
	}
	return b.loadLayer(i)
}

// loadQwen4Layer loads layer i's qwen4_moe tensors beyond the Qwen3.5 hybrid's into lw.Qwen4: both hyper-connections, the QSA
// indexer on an indexed layer, and the n-gram block on a PLE layer. The hyper-connections and the indexer norms stay f32; the
// indexer and n-gram projections take the load's quantization.
func (b *stBuild) loadQwen4Layer(i int, lw *darch.LayerWeights) error {
	a, p := b.arch, b.arch.Qwen4
	H, hc := a.HiddenDim, p.HCCount*a.HiddenDim
	x := &archparts.Qwen4LayerWeights{}
	var err error
	if x.AttnHC, err = b.loadQwen4HC(b.tn(i, "attn_hyper_connection."), true); err != nil {
		return err
	}
	if x.MLPHC, err = b.loadQwen4HC(b.tn(i, "mlp_hyper_connection."), true); err != nil {
		return err
	}
	if p.Indexed[i] {
		d := p.IndexerHeadDim
		if x.IndexQK, err = b.loadMatQ(b.tn(i, "self_attn.indexer.index_qk_proj.weight"), (p.IndexerHeads+1)*d, H); err != nil {
			return err
		}
		if x.IndexQNorm, err = b.st.TensorF32(b.tn(i, "self_attn.indexer.q_layernorm.weight"), d); err != nil {
			return err
		}
		if x.IndexKNorm, err = b.st.TensorF32(b.tn(i, "self_attn.indexer.k_layernorm.weight"), d); err != nil {
			return err
		}
	}
	if k := p.PLEIndex(i); k >= 0 {
		pre := b.tn(i, "ple.")
		e := p.PLEEmbedDim
		g := &archparts.Qwen4PLEWeights{}
		if g.KeyProj, err = b.loadMatQ(pre+"key_proj.weight", hc, e); err != nil {
			return err
		}
		if g.ValueProj, err = b.loadMatQ(pre+"value_proj.weight", H, e); err != nil {
			return err
		}
		for _, n := range []struct {
			dst  *[]float32
			name string
		}{{&g.NormKey, "norm_key"}, {&g.NormQuery, "norm_query"}, {&g.NormConv, "norm_conv"}} {
			if *n.dst, err = b.st.TensorF32(pre+n.name+".weight", hc); err != nil {
				return err
			}
		}
		if g.Conv, err = b.st.TensorF32(pre+"conv1d.weight", hc, 1, p.PLEConvKernel); err != nil {
			return err
		}
		if g.Table, err = qwen4NgramTable(b.st, pre+"ple_embedding.ngram_embedding.", p.NgramTableRows(k), p.NgramHeadDim()); err != nil {
			return err
		}
		x.PLE = g
	}
	lw.Qwen4 = x
	return nil
}

// loadQwen4HC loads the hyper-connection under prefix, f32: its grouped norm, its low-rank mixer and, when inject, its
// per-stream injection weights.
func (b *stBuild) loadQwen4HC(prefix string, inject bool) (archparts.Qwen4HC, error) {
	p := b.arch.Qwen4
	hc, r := p.HCCount*b.arch.HiddenDim, p.HCLowrank
	var h archparts.Qwen4HC
	var err error
	if h.Norm, err = b.st.TensorF32(prefix+"hc_norm.weight", hc); err != nil {
		return h, err
	}
	if h.Down, err = LoadMat(b.st, prefix+"input_mix_weight_down.weight", r, hc); err != nil {
		return h, err
	}
	if h.Up, err = LoadMat(b.st, prefix+"input_mix_weight_up.weight", hc, r); err != nil {
		return h, err
	}
	if inject {
		h.Inject, err = LoadMat(b.st, prefix+"block_inject_weight.weight", p.HCCount, hc)
	}
	return h, err
}

// loadQwen4Final loads the final hyper-connection mixer, which feeds the LM head (qwen4_moe has no final norm).
func (b *stBuild) loadQwen4Final() (*archparts.Qwen4Weights, error) {
	f, err := b.loadQwen4HC(b.mp("model.hyper_connection_mixer."), false)
	if err != nil {
		return nil, err
	}
	return &archparts.Qwen4Weights{Final: f}, nil
}

// qwen4NgramTable is the n-gram table under prefix (…ngram_embedding.), stored whole (weight) or as row shards
// (shard_<k>.weight, in k order), as a reader over the checkpoint's mapping: rows are widened to f32 one at a time, on demand.
func qwen4NgramTable(st *embed.SafetensorsFile, prefix string, rows, dim int) (*archparts.NgramTable, error) {
	names := []string{prefix + "weight"}
	if _, err := st.Tensor(names[0]); err != nil {
		names = names[:0]
		var ks []int
		for _, n := range st.Names() {
			if rest, ok := strings.CutPrefix(n, prefix+"shard_"); ok {
				if k, err := strconv.Atoi(strings.TrimSuffix(rest, ".weight")); err == nil {
					ks = append(ks, k)
				}
			}
		}
		slices.Sort(ks)
		for _, k := range ks {
			names = append(names, fmt.Sprintf("%sshard_%d.weight", prefix, k))
		}
	}
	shards := make([]archparts.NgramShard, len(names))
	for i, n := range names {
		t, err := st.Tensor(n)
		if err != nil {
			return nil, err
		}
		if len(t.Shape) != 2 || t.Shape[1] != dim {
			return nil, fmt.Errorf("decoder(qwen4_moe): n-gram table %s is %v, want [rows %d]", n, t.Shape, dim)
		}
		if shards[i], err = qwen4NgramShard(t); err != nil {
			return nil, err
		}
	}
	tbl, err := archparts.NewNgramTable(dim, shards)
	if err != nil {
		return nil, fmt.Errorf("decoder(qwen4_moe): %s: %w", prefix, err)
	}
	if tbl.Rows() != rows {
		return nil, fmt.Errorf("decoder(qwen4_moe): the n-gram table %s holds %d rows, want %d", prefix, tbl.Rows(), rows)
	}
	return tbl, nil
}

// qwen4NgramShard views t's rows in place: f32 as floats, bf16 as its bit patterns. Any other dtype, or bf16 the file
// leaves unaligned, is widened to f32 once.
func qwen4NgramShard(t embed.Tensor) (archparts.NgramShard, error) {
	switch t.DType {
	case "F32":
		v, err := t.Float32s()
		return archparts.NgramShard{F32: v}, err
	case "BF16":
		if v, err := t.Uint16s(); err == nil {
			return archparts.NgramShard{BF16: v}, nil
		}
	}
	v, err := t.SubF32(0, t.Elements())
	return archparts.NgramShard{F32: v}, err
}
