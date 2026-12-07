package families

import (
	"errors"
	"fmt"
	"slices"
	"strconv"
	"strings"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
)

// ErrNotImplemented marks a registered family whose checkpoint loads as far as its config and tensor checks but whose
// forward pass does not exist yet. decoder reports it as ErrUnsupportedModel, keeping this error's text.
var ErrNotImplemented = errors.New("not implemented yet")

// CheckQwen4Tensors holds a qwen4_moe checkpoint's tensor index (name → shape; a nil shape is unknown, as in a
// model.safetensors.index.json, which names tensors only) to the family's schema, built from a: every text-decoder
// tensor present with its shape, nothing unaccounted for. It accepts both layouts transformers writes: a text-only save
// (model.*, the experts as one tensor per expert and projection) and the released multimodal one (model.language_model.*,
// the experts fused as mlp.experts.gate_up_proj / down_proj, stored without a .weight suffix), with the n-gram table whole
// or in exactly split_ngram_parts row shards. The vision tower (model.visual.*) is passed over unread; MTP tensors (mtp.*),
// when the checkpoint has any, are held to the same schema as a decoder layer plus the MTP head's own projections and norms.
// It returns how many tensors it checked.
func CheckQwen4Tensors(a *darch.Architecture, index map[string][]int) (int, error) {
	p := a.Qwen4
	if p == nil {
		return 0, fmt.Errorf("decoder(%s): CheckQwen4Tensors on a descriptor without qwen4_moe parameters", a.Name)
	}
	prefix := "model."
	if _, ok := index["model.language_model.embed_tokens.weight"]; ok {
		prefix = "model.language_model."
	}
	_, fused := index[prefix+"layers.0.mlp.experts.gate_up_proj"]
	s := qwen4Schema{a: a, want: map[string][]int{}}

	H, hc := a.HiddenDim, p.HCCount*a.HiddenDim
	s.add(prefix+"embed_tokens.weight", a.VocabSize, H)
	if !a.TiedLMHead {
		s.add("lm_head.weight", a.VocabSize, H)
	}
	s.mixer(prefix + "hyper_connection_mixer.")
	for i := range a.NumLayers {
		s.layer(fmt.Sprintf("%slayers.%d.", prefix, i), p.Indexed[i], fused)
		if k := p.PLEIndex(i); k >= 0 {
			if err := s.ple(fmt.Sprintf("%slayers.%d.ple.", prefix, i), k, index); err != nil {
				return 0, err
			}
		}
	}
	mtp := false
	for n := range index {
		if strings.HasPrefix(n, "mtp.") {
			mtp = true
			break
		}
	}
	if mtp {
		if p.MTPLayers == 0 {
			return 0, fmt.Errorf("decoder(qwen4_moe): the checkpoint has mtp.* tensors but the config declares no MTP layers")
		}
		_, mtpFused := index["mtp.layers.0.mlp.experts.gate_up_proj"]
		s.add("mtp.fc_embedding.weight", H, H)
		s.add("mtp.fc_hidden.weight", H, H)
		s.add("mtp.pre_fc_norm_embedding.weight", H)
		s.add("mtp.pre_fc_norm_hidden.weight", hc)
		s.mixer("mtp.hyper_connection_mixer.")
		for k := range p.MTPLayers {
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
	a        *darch.Architecture
	want     map[string][]int
	optional map[string]bool
	shards   map[string]bool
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
// mixer (Qwen Sparse Attention with its indexer when indexed, else Gated DeltaNet) and its MoE block, in the fused or the
// per-expert layout.
func (s *qwen4Schema) layer(prefix string, indexed, fused bool) {
	a, p := s.a, s.a.Qwen4
	H, hc := a.HiddenDim, p.HCCount*a.HiddenDim
	for _, h := range []string{"attn_hyper_connection.", "mlp_hyper_connection."} {
		s.mixer(prefix + h)
		s.add(prefix+h+"block_inject_weight.weight", p.HCCount, hc)
	}
	if indexed {
		q, kv, hd := a.NumHeads*a.HeadDim, a.NumKVHeads*a.HeadDim, a.HeadDim
		s.add(prefix+"self_attn.q_proj.weight", 2*q, H) // [query ‖ gate] per head
		s.add(prefix+"self_attn.k_proj.weight", kv, H)
		s.add(prefix+"self_attn.v_proj.weight", kv, H)
		s.add(prefix+"self_attn.o_proj.weight", H, q)
		s.add(prefix+"self_attn.q_norm.weight", hd)
		s.add(prefix+"self_attn.k_norm.weight", hd)
		s.add(prefix+"self_attn.indexer.index_qk_proj.weight", (p.IndexerHeads+1)*p.IndexerHeadDim, H)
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
// norms, the dilated depthwise conv, and the n-gram table, whole (ple_embedding.ngram_embedding.weight) or in exactly
// NgramSplitParts row shards (…ngram_embedding.shard_<k>.weight) whose rows sum to the table's. The hash buffers transformers
// saves beside it (layer_multipliers, ngram_heads_offsets, ngram_heads_vocab_sizes) are derived from the config, so they are
// optional; when present their shapes are checked.
func (s *qwen4Schema) ple(prefix string, pleIndex int, index map[string][]int) error {
	a, p := s.a, s.a.Qwen4
	H, hc, e := a.HiddenDim, p.HCCount*a.HiddenDim, p.PLEEmbedDim
	s.add(prefix+"key_proj.weight", hc, e)
	s.add(prefix+"value_proj.weight", H, e)
	for _, n := range []string{"norm_key", "norm_query", "norm_conv"} {
		s.add(prefix+n+".weight", hc)
	}
	s.add(prefix+"conv1d.weight", hc, 1, p.PLEConvKernel)
	if s.optional == nil {
		s.optional = map[string]bool{}
	}
	for n, shape := range map[string][]int{
		"ple_embedding.layer_multipliers":       {p.NgramSize},
		"ple_embedding.ngram_heads_offsets":     {p.NgramHeads()},
		"ple_embedding.ngram_heads_vocab_sizes": {p.NgramHeads()},
	} {
		s.add(prefix+n, shape...)
		s.optional[prefix+n] = true
	}

	rows, dim := p.NgramTableRows(pleIndex), p.NgramHeadDim()
	table := prefix + "ple_embedding.ngram_embedding."
	if _, whole := index[table+"weight"]; whole {
		s.add(table+"weight", rows, dim)
		return nil
	}
	if s.shards == nil {
		s.shards = map[string]bool{}
	}
	var got []int
	for n := range index {
		rest, ok := strings.CutPrefix(n, table+"shard_")
		if !ok {
			continue
		}
		k, err := strconv.Atoi(strings.TrimSuffix(rest, ".weight"))
		if err != nil || !strings.HasSuffix(rest, ".weight") || k < 0 || k >= p.NgramSplitParts {
			return fmt.Errorf("decoder(qwen4_moe): %s is not one of the n-gram table's %d shards", n, p.NgramSplitParts)
		}
		got = append(got, k)
		s.shards[n] = true
	}
	if len(got) != p.NgramSplitParts {
		return fmt.Errorf("decoder(qwen4_moe): %sweight is absent and %d of its %d shards are present", table, len(got), p.NgramSplitParts)
	}
	sum := 0
	for n := range s.shards {
		if shape := index[n]; strings.HasPrefix(n, table) && shape != nil {
			if len(shape) != 2 || shape[1] != dim {
				return fmt.Errorf("decoder(qwen4_moe): n-gram table shard %s is %v, want [rows %d]", n, shape, dim)
			}
			sum += shape[0]
		}
	}
	if sum != 0 && sum != rows {
		return fmt.Errorf("decoder(qwen4_moe): the n-gram table's shards hold %d rows, want %d (%d heads from prime %d, padded to %d)",
			sum, rows, p.NgramHeads(), p.NgramVocabBase, p.NgramDivisor)
	}
	return nil
}
