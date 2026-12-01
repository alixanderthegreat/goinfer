package quant

import (
	"fmt"
	"strings"
)

// ggml's NVFP4 (GGML_TYPE_NVFP4): blocks of 64 values as four 16-value sub-blocks, each block 4 UE4M3 scale bytes and
// then 32 bytes of nibbles. Within a sub-block, byte j holds element j (low nibble) and element j+8 (high nibble).
// ggml decodes a scale byte as e4m3 * 0.5 against E2M1 values doubled, so a byte means what it means here.
const (
	NVFP4GGMLBlockElems = 64
	NVFP4GGMLBlockBytes = 36
)

// NVFP4ToGGMLBlocks rewrites one row from the writer's layout (packed: in/2 bytes, element 2j in byte j's low nibble;
// scales: one e4m3 byte per 16 values) into ggml's block layout in dst (in/64*36 bytes). The per-tensor global scale
// is not part of a ggml block; it goes in a companion F32 tensor named by NVFP4ScaleName.
func NVFP4ToGGMLBlocks(packed, scales []byte, in int, dst []byte) error {
	if in <= 0 || in%NVFP4GGMLBlockElems != 0 {
		return fmt.Errorf("nvfp4 ggml: row width %d is not a positive multiple of %d", in, NVFP4GGMLBlockElems)
	}
	if len(packed) != in/2 || len(scales) != in/NVFP4BlockElems {
		return fmt.Errorf("nvfp4 ggml: %d packed bytes and %d scales for a row of %d", len(packed), len(scales), in)
	}
	nb := in / NVFP4GGMLBlockElems
	if len(dst) != nb*NVFP4GGMLBlockBytes {
		return fmt.Errorf("nvfp4 ggml: dst of %d bytes, want %d", len(dst), nb*NVFP4GGMLBlockBytes)
	}
	var n [16]byte
	for b := range nb {
		blk := dst[b*NVFP4GGMLBlockBytes : (b+1)*NVFP4GGMLBlockBytes]
		for s := range 4 {
			g := b*4 + s
			blk[s] = scales[g]
			src := packed[g*NVFP4PackedBytes : (g+1)*NVFP4PackedBytes]
			for j, v := range src {
				n[2*j], n[2*j+1] = v&0x0F, v>>4
			}
			qs := blk[4+8*s : 4+8*s+8]
			for j := range 8 {
				qs[j] = n[j] | n[j+8]<<4
			}
		}
	}
	return nil
}

// NVFP4ScaleName is the name of an NVFP4 weight's per-tensor F32 scale in a GGUF: the weight's name with ".weight" swapped
// for ".scale" (blk.0.attn_q.weight -> blk.0.attn_q.scale), as llama.cpp's converter writes it and its loader looks for it.
func NVFP4ScaleName(weight string) string {
	return strings.TrimSuffix(weight, ".weight") + ".scale"
}
