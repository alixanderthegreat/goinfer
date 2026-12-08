package testassets

import (
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
)

// RelayoutQwen4Micro writes src's micro Qwen4-MoE checkpoint (as transformers 5.26 saves it) to dst in the layout the qwen4_moe
// loader reads: per-expert gate, up and down projections fused into mlp.experts.gate_up_proj [E, 2I, H] (gate rows first) and
// mlp.experts.down_proj [E, H, I], the n-gram shards renamed ngram_embedding_parts.<k>.weight, every float tensor widened to F32
// (bf16 widens exactly), other tensors (a vision tower's) as they are. config.json, and generation_config.json and
// preprocessor_config.json when present, are copied.
func RelayoutQwen4Micro(src, dst string) error {
	for _, name := range []string{"config.json", "generation_config.json", "preprocessor_config.json"} {
		b, err := os.ReadFile(filepath.Join(src, name))
		if errors.Is(err, fs.ErrNotExist) && name != "config.json" {
			continue
		}
		if err != nil {
			return err
		}
		if err := os.WriteFile(filepath.Join(dst, name), b, 0o644); err != nil {
			return err
		}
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
