//go:build goinfer_testhooks

package decoder

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"strings"

	"github.com/townsendmerino/aikit/v2/linalg"
)

// WriteQwen35BF16TinyGGUFForTest writes a synthetic dense Qwen3.5 GGUF (llama.cpp arch "qwen35") to path, for the tests of a
// bf16 load outside the decoder package: three Gated-DeltaNet layers and one gated full-attention layer (the 3:1 interleave
// full_attention_interval 4 computes), hidden 128, a SwiGLU of 256 and a 256-token list. Every matrix is stored BF16 (ggml type
// 30) and every norm, gate table and conv kernel f32, as a converter writes a bf16 checkpoint. The values are random, fixed by a
// seed, scaled so activations stay near one. It is written, not committed: random weights are no family's fixture. nextn 1 appends
// a NextN/MTP block as a converter writes one (blk.4: a gated softmax block, eh_proj and its three norms); the other tensors keep
// their values.
func WriteQwen35BF16TinyGGUFForTest(path string, nextn int) error {
	const (
		arch                                 = "qwen35"
		hidden, heads, kvHeads, hd, inter    = 128, 4, 2, 32, 256
		numK, keyHD, numV, valueHD, convK    = 2, 32, 4, 32, 4
		vocab, layers, interval, ropeDims    = 256, 4, 4, 8
		tU32, tF32, tStr, tArr               = 4, 6, 8, 9
		ggmlF32, ggmlBF16                    = 0, 30
		keyDim, valueDim, convDim, qDim, kvD = numK * keyHD, numV * valueHD, 2*numK*keyHD + numV*valueHD, heads * hd, kvHeads * hd
	)
	le := binary.LittleEndian
	var hdr, data bytes.Buffer
	u32 := func(b *bytes.Buffer, v uint32) { _ = binary.Write(b, le, v) }
	u64 := func(b *bytes.Buffer, v uint64) { _ = binary.Write(b, le, v) }
	str := func(b *bytes.Buffer, s string) { u64(b, uint64(len(s))); b.WriteString(s) }
	type kv struct {
		key string
		put func(*bytes.Buffer)
	}
	kvU32 := func(k string, v uint32) kv {
		return kv{arch + "." + k, func(b *bytes.Buffer) { u32(b, tU32); u32(b, v) }}
	}
	kvF32 := func(k string, v float32) kv {
		return kv{arch + "." + k, func(b *bytes.Buffer) { u32(b, tF32); u32(b, math.Float32bits(v)) }}
	}
	toks := make([]string, vocab)
	for i := range toks {
		toks[i] = string(rune('a'+i%26)) + strings.Repeat("x", i/26)
	}
	kvs := []kv{
		{"general.architecture", func(b *bytes.Buffer) { u32(b, tStr); str(b, arch) }},
		kvU32("context_length", 512), kvU32("embedding_length", hidden), kvU32("block_count", uint32(layers+nextn)),
		kvU32("attention.head_count", heads), kvU32("attention.head_count_kv", kvHeads), kvU32("attention.key_length", hd),
		kvU32("feed_forward_length", inter), kvU32("full_attention_interval", interval), kvU32("rope.dimension_count", ropeDims),
		kvU32("ssm.conv_kernel", convK), kvU32("ssm.state_size", keyHD), kvU32("ssm.group_count", numK),
		kvU32("ssm.time_step_rank", numV), kvU32("ssm.inner_size", valueDim), kvU32("nextn_predict_layers", uint32(nextn)),
		kvF32("attention.layer_norm_rms_epsilon", 1e-6), kvF32("rope.freq_base", 1e7),
		{"tokenizer.ggml.model", func(b *bytes.Buffer) { u32(b, tStr); str(b, "gpt2") }},
		{"tokenizer.ggml.tokens", func(b *bytes.Buffer) {
			u32(b, tArr)
			u32(b, tStr)
			u64(b, uint64(len(toks)))
			for _, s := range toks {
				str(b, s)
			}
		}},
	}
	type tensor struct {
		name string
		dims []uint64 // GGUF order: ne0 (the row width) first
		typ  uint32
		raw  []byte
	}
	r := rand.New(rand.NewPCG(35, 16))
	uni := func(scale float64) float32 { return float32((2*r.Float64() - 1) * scale) }
	// bf16 is an [out, in] matrix of uniform values in ±gain/sqrt(in), stored BF16.
	bf16 := func(name string, out, in int, gain float64) tensor {
		b := make([]byte, 2*out*in)
		for i := range out * in {
			le.PutUint16(b[2*i:], linalg.F32ToBF16(uni(gain/math.Sqrt(float64(in)))))
		}
		return tensor{name, []uint64{uint64(in), uint64(out)}, ggmlBF16, b}
	}
	// f32 is an f32 tensor of the given dims whose values are base plus a uniform spread.
	f32 := func(name string, dims []uint64, base, spread float64) tensor {
		n := 1
		for _, d := range dims {
			n *= int(d)
		}
		b := make([]byte, 4*n)
		for i := range n {
			le.PutUint32(b[4*i:], math.Float32bits(float32(base)+uni(spread)))
		}
		return tensor{name, dims, ggmlF32, b}
	}
	// norm is a (1+w) RMSNorm weight as the converter stores it: one plus a small w.
	norm := func(name string, n int) tensor { return f32(name, []uint64{uint64(n)}, 1, 0.1) }
	ts := []tensor{
		bf16("token_embd.weight", vocab, hidden, math.Sqrt(hidden)),
		norm("output_norm.weight", hidden),
		bf16("output.weight", vocab, hidden, 4),
	}
	for l := range layers + nextn {
		p := fmt.Sprintf("blk.%d.", l)
		ts = append(ts, norm(p+"attn_norm.weight", hidden), norm(p+"post_attention_norm.weight", hidden))
		if (l+1)%interval != 0 && l < layers { // a Gated-DeltaNet layer
			ts = append(ts,
				bf16(p+"attn_qkv.weight", convDim, hidden, 1.5),
				bf16(p+"attn_gate.weight", valueDim, hidden, 1.5),
				bf16(p+"ssm_alpha.weight", numV, hidden, 1),
				bf16(p+"ssm_beta.weight", numV, hidden, 1),
				f32(p+"ssm_conv1d.weight", []uint64{convK, convDim}, 0, 0.5),
				f32(p+"ssm_a", []uint64{numV}, -1, 0.5),
				f32(p+"ssm_dt.bias", []uint64{numV}, 0, 0.5),
				f32(p+"ssm_norm.weight", []uint64{valueHD}, 1, 0.1),
				bf16(p+"ssm_out.weight", hidden, valueDim, 1.5),
			)
		} else { // the gated softmax layer: q_proj is [query ‖ gate] per head
			ts = append(ts, bf16(p+"attn_q.weight", 2*qDim, hidden, 1.5), bf16(p+"attn_k.weight", kvD, hidden, 1.5),
				bf16(p+"attn_v.weight", kvD, hidden, 1.5), bf16(p+"attn_output.weight", hidden, qDim, 1.5),
				norm(p+"attn_q_norm.weight", hd), norm(p+"attn_k_norm.weight", hd))
		}
		ts = append(ts, bf16(p+"ffn_gate.weight", inter, hidden, 1.5), bf16(p+"ffn_up.weight", inter, hidden, 1.5),
			bf16(p+"ffn_down.weight", hidden, inter, 1.5))
		if l == layers { // the NextN/MTP block
			ts = append(ts, bf16(p+"nextn.eh_proj.weight", hidden, 2*hidden, 1.5), norm(p+"nextn.enorm.weight", hidden),
				norm(p+"nextn.hnorm.weight", hidden), norm(p+"nextn.shared_head_norm.weight", hidden))
		}
	}
	u32(&hdr, 0x46554747) // "GGUF"
	u32(&hdr, 3)
	u64(&hdr, uint64(len(ts)))
	u64(&hdr, uint64(len(kvs)))
	for _, k := range kvs {
		str(&hdr, k.key)
		k.put(&hdr)
	}
	for _, t := range ts {
		for data.Len()%32 != 0 {
			data.WriteByte(0)
		}
		str(&hdr, t.name)
		u32(&hdr, uint32(len(t.dims)))
		for _, d := range t.dims {
			u64(&hdr, d)
		}
		u32(&hdr, t.typ)
		u64(&hdr, uint64(data.Len()))
		data.Write(t.raw)
	}
	for hdr.Len()%32 != 0 {
		hdr.WriteByte(0)
	}
	return os.WriteFile(path, append(hdr.Bytes(), data.Bytes()...), 0o644)
}
