// Command nvfp4gguf rewrites a BF16 (or F16/F32) GGUF into an NVFP4 GGUF: ggml's GGML_TYPE_NVFP4 blocks with a
// per-tensor F32 `<name>.scale`, which llama.cpp and goinfer both load. Given an importance matrix (llama.cpp's GGUF
// imatrix format), each 16-value block's scale is chosen for the lowest importance-weighted error
// (quant.NVFP4QuantizeRow); without one it is the standard recipe.
//
//	nvfp4gguf -in MODEL-BF16.gguf [-imatrix FILE] -out MODEL-NVFP4.gguf [-j N]
//
// Quantized: 2-D attention, feed-forward, linear-attention output and MTP projection weights whose rows are a multiple
// of 64 wide. Everything else (embeddings, the output head, norms, conv and SSM parameters) is copied byte for byte,
// as is all metadata. It prints one line per quantized tensor and exits 2 on any error.
package main

import (
	"encoding/binary"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"runtime"
	"strings"
	"sync"

	"github.com/townsendmerino/goinfer/decoder/quant"
	"github.com/townsendmerino/goinfer/internal/runtime/ggufrw"
	"github.com/townsendmerino/goinfer/internal/runtime/imatrix"
)

func main() {
	in := flag.String("in", "", "source GGUF (BF16, F16 or F32 weights)")
	imat := flag.String("imatrix", "", "importance matrix (llama.cpp GGUF imatrix); empty for the standard recipe")
	out := flag.String("out", "", "NVFP4 GGUF to write")
	jobs := flag.Int("j", runtime.NumCPU(), "rows quantized in parallel")
	flag.Parse()
	if *in == "" || *out == "" || flag.NArg() != 0 {
		fmt.Fprintln(os.Stderr, "usage: nvfp4gguf -in MODEL.gguf [-imatrix FILE] -out OUT.gguf [-j N]")
		os.Exit(2)
	}
	if err := run(*in, *imat, *out, *jobs, os.Stdout); err != nil {
		fmt.Fprintln(os.Stderr, "nvfp4gguf:", err)
		os.Exit(2)
	}
}

func run(inPath, imatPath, outPath string, jobs int, log io.Writer) error {
	src, err := ggufrw.Open(inPath)
	if err != nil {
		return err
	}
	defer src.Close()
	var imp *imatrix.File
	if imatPath != "" {
		if imp, err = imatrix.ReadFile(imatPath); err != nil {
			return err
		}
	}
	f, err := os.Create(outPath)
	if err != nil {
		return err
	}
	if err := rewrite(src, imp, f, jobs, log); err != nil {
		f.Close()
		os.Remove(outPath)
		return err
	}
	return f.Close()
}

// quantizedKinds are the weight kinds rewritten as NVFP4, by the name's last component before ".weight".
var quantizedKinds = map[string]bool{
	"attn_q": true, "attn_k": true, "attn_v": true, "attn_output": true, "attn_qkv": true, "attn_gate": true,
	"ffn_gate": true, "ffn_up": true, "ffn_down": true, "ssm_out": true, "eh_proj": true,
}

// selected reports whether a tensor is rewritten as NVFP4.
func selected(t ggufrw.Tensor) bool {
	if !strings.HasPrefix(t.Name, "blk.") || !strings.HasSuffix(t.Name, ".weight") || len(t.Dims) != 2 {
		return false
	}
	if t.Type != ggufrw.TypeBF16 && t.Type != ggufrw.TypeF16 && t.Type != ggufrw.TypeF32 {
		return false
	}
	base := strings.TrimSuffix(t.Name, ".weight")
	kind := base[strings.LastIndexByte(base, '.')+1:]
	return quantizedKinds[kind] && t.Dims[0]%quant.NVFP4GGMLBlockElems == 0
}

func elemSize(typ uint32) uint64 {
	if typ == ggufrw.TypeF32 {
		return 4
	}
	return 2
}

func rewrite(src *ggufrw.File, imp *imatrix.File, w io.Writer, jobs int, log io.Writer) error {
	var outs []ggufrw.Out
	var nQuant, nKept, nNoImp int
	for _, t := range src.Tensors {
		if !selected(t) {
			outs = append(outs, ggufrw.Out{Name: t.Name, Dims: t.Dims, Type: t.Type, Size: t.Span, Write: func(w io.Writer) error {
				_, err := io.Copy(w, src.Data(t, t.Span))
				return err
			}})
			nKept++
			continue
		}
		in, rows := int(t.Dims[0]), int(t.Dims[1])
		var importance []float32
		if imp != nil {
			if e := imp.Lookup(t.Name); e != nil && e.NMat == 1 && e.NPerRow == in {
				importance = e.Mean(0)
			}
			if importance == nil {
				nNoImp++
			}
		}
		global := new(float32)
		size := uint64(rows) * uint64(in/quant.NVFP4GGMLBlockElems) * quant.NVFP4GGMLBlockBytes
		outs = append(outs,
			ggufrw.Out{Name: t.Name, Dims: t.Dims, Type: ggufrw.TypeNVFP4, Size: size, Write: func(w io.Writer) error {
				g, err := quantizeTensor(src, t, importance, jobs, w)
				*global = g
				if err == nil {
					fmt.Fprintf(log, "%s [%d,%d] nvfp4 global %.4g importance %v\n", t.Name, rows, in, g, importance != nil)
				}
				return err
			}},
			ggufrw.Out{Name: t.Name + ".scale", Dims: []uint64{1}, Type: ggufrw.TypeF32, Size: 4, Write: func(w io.Writer) error {
				_, err := w.Write(binary.LittleEndian.AppendUint32(nil, math.Float32bits(*global)))
				return err
			}})
		nQuant++
	}
	fmt.Fprintf(log, "%d tensors to NVFP4, %d kept", nQuant, nKept)
	if imp != nil {
		fmt.Fprintf(log, ", %d quantized without importance (no matching imatrix entry)", nNoImp)
	}
	fmt.Fprintln(log)
	return ggufrw.Write(w, src, outs)
}

// quantizeTensor reads one weight, quantizes its rows in parallel at the tensor's global scale, and writes them as
// ggml NVFP4 blocks. It returns the global scale.
func quantizeTensor(src *ggufrw.File, t ggufrw.Tensor, importance []float32, jobs int, w io.Writer) (float32, error) {
	in, rows := int(t.Dims[0]), int(t.Dims[1])
	es := elemSize(t.Type)
	raw := make([]byte, uint64(in*rows)*es)
	if _, err := io.ReadFull(src.Data(t, uint64(len(raw))), raw); err != nil {
		return 0, err
	}
	vals := make([]float32, in*rows)
	for i := range vals {
		switch t.Type {
		case ggufrw.TypeF32:
			vals[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[4*i:]))
		case ggufrw.TypeBF16:
			vals[i] = math.Float32frombits(uint32(binary.LittleEndian.Uint16(raw[2*i:])) << 16)
		default:
			vals[i] = f16ToF32(binary.LittleEndian.Uint16(raw[2*i:]))
		}
	}
	raw = nil
	var amax float32
	for _, v := range vals {
		amax = max(amax, float32(math.Abs(float64(v))))
	}
	global := quant.NVFP4TensorGlobalScale(amax)
	rowBytes := in / quant.NVFP4GGMLBlockElems * quant.NVFP4GGMLBlockBytes
	out := make([]byte, rows*rowBytes)
	var wg sync.WaitGroup
	var mu sync.Mutex
	var firstErr error
	next := make(chan int)
	for range max(1, jobs) {
		wg.Add(1)
		go func() {
			defer wg.Done()
			packed, scales := make([]byte, in/2), make([]byte, in/quant.NVFP4BlockElems)
			for r := range next {
				err := quant.NVFP4QuantizeRow(vals[r*in:(r+1)*in], importance, global, packed, scales)
				if err == nil {
					err = quant.NVFP4ToGGMLBlocks(packed, scales, in, out[r*rowBytes:(r+1)*rowBytes])
				}
				if err != nil {
					mu.Lock()
					if firstErr == nil {
						firstErr = fmt.Errorf("row %d: %w", r, err)
					}
					mu.Unlock()
				}
			}
		}()
	}
	for r := range rows {
		next <- r
	}
	close(next)
	wg.Wait()
	if firstErr != nil {
		return 0, firstErr
	}
	_, err := w.Write(out)
	return global, err
}

func f16ToF32(h uint16) float32 {
	sign := uint32(h>>15) << 31
	exp := uint32(h>>10) & 0x1F
	mant := uint32(h) & 0x3FF
	switch {
	case exp == 0 && mant == 0:
		return math.Float32frombits(sign)
	case exp == 0:
		v := float32(math.Ldexp(float64(mant), -24))
		if sign != 0 {
			v = -v
		}
		return v
	case exp == 0x1F:
		return math.Float32frombits(sign | 0x7F800000 | mant<<13)
	default:
		return math.Float32frombits(sign | (exp+112)<<23 | mant<<13)
	}
}
