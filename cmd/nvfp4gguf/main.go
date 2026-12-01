// Command nvfp4gguf rewrites a BF16 (or F16/F32) GGUF into an NVFP4 GGUF: ggml's GGML_TYPE_NVFP4 blocks with a
// per-tensor F32 scale named as llama.cpp names it (blk.0.attn_q.weight -> blk.0.attn_q.scale), which llama.cpp and
// goinfer both load. Given an importance matrix (llama.cpp's GGUF imatrix format), each 16-value block's scale is chosen
// for the lowest importance-weighted error
// (quant.NVFP4QuantizeRow); without one it is the standard recipe.
//
//	nvfp4gguf -in MODEL-BF16.gguf [-imatrix FILE] [-head bf16|q6_k] -out MODEL-NVFP4.gguf [-j N]
//
// Quantized: 2-D attention, feed-forward, linear-attention output and MTP projection weights whose rows are a multiple
// of 64 wide. With -head q6_k the output head (output.weight) becomes ggml Q6_K, quantized as llama-quantize does it
// (weighted by the imatrix's output.weight entry when there is one). Everything else (embeddings, norms, conv and SSM
// parameters, and the head by default) is copied byte for byte, as is all metadata. It prints one line per quantized
// tensor and exits 2 on any error.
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
	"github.com/townsendmerino/goinfer/internal/runtime/f16"
	"github.com/townsendmerino/goinfer/internal/runtime/ggufrw"
	"github.com/townsendmerino/goinfer/internal/runtime/imatrix"
)

func main() {
	in := flag.String("in", "", "source GGUF (BF16, F16 or F32 weights)")
	imat := flag.String("imatrix", "", "importance matrix (llama.cpp GGUF imatrix); empty for the standard recipe")
	out := flag.String("out", "", "NVFP4 GGUF to write")
	head := flag.String("head", headBF16, "the output head: bf16 (copied as it is) or q6_k")
	jobs := flag.Int("j", runtime.NumCPU(), "rows quantized in parallel")
	flag.Parse()
	if *in == "" || *out == "" || flag.NArg() != 0 || (*head != headBF16 && *head != headQ6K) {
		fmt.Fprintln(os.Stderr, "usage: nvfp4gguf -in MODEL.gguf [-imatrix FILE] [-head bf16|q6_k] -out OUT.gguf [-j N]")
		os.Exit(2)
	}
	if err := run(*in, *imat, *out, *head, *jobs, os.Stdout); err != nil {
		fmt.Fprintln(os.Stderr, "nvfp4gguf:", err)
		os.Exit(2)
	}
}

const (
	headBF16 = "bf16"
	headQ6K  = "q6_k"
	// headName is the output head's tensor name in llama.cpp's GGUF naming.
	headName = "output.weight"
	typeQ6K  = 14 // GGML_TYPE_Q6_K
)

func run(inPath, imatPath, outPath, head string, jobs int, log io.Writer) error {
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
	if err := rewrite(src, imp, f, head, jobs, log); err != nil {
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
	if !floatType(t.Type) {
		return false
	}
	base := strings.TrimSuffix(t.Name, ".weight")
	kind := base[strings.LastIndexByte(base, '.')+1:]
	return quantizedKinds[kind] && t.Dims[0]%quant.NVFP4GGMLBlockElems == 0
}

// importanceFor returns the imatrix's per-column importance for a 2-D weight, or nil when there is no imatrix, no entry
// or an entry of another width.
func importanceFor(imp *imatrix.File, t ggufrw.Tensor) []float32 {
	if imp == nil {
		return nil
	}
	if e := imp.Lookup(t.Name); e != nil && e.NMat == 1 && e.NPerRow == int(t.Dims[0]) {
		return e.Mean(0)
	}
	return nil
}

func floatType(typ uint32) bool {
	return typ == ggufrw.TypeBF16 || typ == ggufrw.TypeF16 || typ == ggufrw.TypeF32
}

func rewrite(src *ggufrw.File, imp *imatrix.File, w io.Writer, head string, jobs int, log io.Writer) error {
	var outs []ggufrw.Out
	var nQuant, nKept, nNoImp int
	for _, t := range src.Tensors {
		if head == headQ6K && t.Name == headName && len(t.Dims) == 2 && floatType(t.Type) && t.Dims[0]%quant.Q6KBlockElems == 0 {
			in, rows := int(t.Dims[0]), int(t.Dims[1])
			importance := importanceFor(imp, t)
			rowBytes := in / quant.Q6KBlockElems * quant.Q6KBlockBytes
			outs = append(outs, ggufrw.Out{Name: t.Name, Dims: t.Dims, Type: typeQ6K, Size: uint64(rows * rowBytes), Write: func(w io.Writer) error {
				vals, err := readF32(src, t)
				if err != nil {
					return err
				}
				out, err := encodeRows(rows, rowBytes, jobs, func(r int, dst []byte) error {
					return quant.Q6KQuantizeRow(vals[r*in:(r+1)*in], importance, dst)
				})
				if err != nil {
					return err
				}
				fmt.Fprintf(log, "%s [%d,%d] q6_k importance %v\n", t.Name, rows, in, importance != nil)
				_, err = w.Write(out)
				return err
			}})
			nQuant++
			continue
		}
		if !selected(t) {
			outs = append(outs, ggufrw.Out{Name: t.Name, Dims: t.Dims, Type: t.Type, Size: t.Span, Write: func(w io.Writer) error {
				_, err := io.Copy(w, src.Data(t, t.Span))
				return err
			}})
			nKept++
			continue
		}
		in, rows := int(t.Dims[0]), int(t.Dims[1])
		importance := importanceFor(imp, t)
		if imp != nil && importance == nil {
			nNoImp++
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
			ggufrw.Out{Name: quant.NVFP4ScaleName(t.Name), Dims: []uint64{1}, Type: ggufrw.TypeF32, Size: 4, Write: func(w io.Writer) error {
				_, err := w.Write(binary.LittleEndian.AppendUint32(nil, math.Float32bits(*global)))
				return err
			}})
		nQuant++
	}
	fmt.Fprintf(log, "%d tensors quantized, %d kept", nQuant, nKept)
	if imp != nil {
		fmt.Fprintf(log, ", %d quantized without importance (no matching imatrix entry)", nNoImp)
	}
	fmt.Fprintln(log)
	return ggufrw.Write(w, src, outs)
}

// readF32 reads a BF16, F16 or F32 tensor whole, widened to f32.
func readF32(src *ggufrw.File, t ggufrw.Tensor) ([]float32, error) {
	n := int(t.Elems())
	es := 2
	if t.Type == ggufrw.TypeF32 {
		es = 4
	}
	raw := make([]byte, n*es)
	if _, err := io.ReadFull(src.Data(t, uint64(len(raw))), raw); err != nil {
		return nil, err
	}
	vals := make([]float32, n)
	for i := range vals {
		switch t.Type {
		case ggufrw.TypeF32:
			vals[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[4*i:]))
		case ggufrw.TypeBF16:
			vals[i] = math.Float32frombits(uint32(binary.LittleEndian.Uint16(raw[2*i:])) << 16)
		default:
			vals[i] = f16.ToF32(binary.LittleEndian.Uint16(raw[2*i:]))
		}
	}
	return vals, nil
}

// encodeRows runs enc for every row in parallel, each into its own rowBytes of the result.
func encodeRows(rows, rowBytes, jobs int, enc func(r int, dst []byte) error) ([]byte, error) {
	out := make([]byte, rows*rowBytes)
	var wg sync.WaitGroup
	var mu sync.Mutex
	var firstErr error
	next := make(chan int)
	for range max(1, jobs) {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for r := range next {
				if err := enc(r, out[r*rowBytes:(r+1)*rowBytes]); err != nil {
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
	return out, firstErr
}

// quantizeTensor reads one weight, quantizes its rows in parallel at the tensor's global scale, and writes them as
// ggml NVFP4 blocks. It returns the global scale.
func quantizeTensor(src *ggufrw.File, t ggufrw.Tensor, importance []float32, jobs int, w io.Writer) (float32, error) {
	in, rows := int(t.Dims[0]), int(t.Dims[1])
	vals, err := readF32(src, t)
	if err != nil {
		return 0, err
	}
	var amax float32
	for _, v := range vals {
		amax = max(amax, float32(math.Abs(float64(v))))
	}
	global := quant.NVFP4TensorGlobalScale(amax)
	rowBytes := in / quant.NVFP4GGMLBlockElems * quant.NVFP4GGMLBlockBytes
	out, err := encodeRows(rows, rowBytes, jobs, func(r int, dst []byte) error {
		packed, scales := make([]byte, in/2), make([]byte, in/quant.NVFP4BlockElems)
		if err := quant.NVFP4QuantizeRow(vals[r*in:(r+1)*in], importance, global, packed, scales); err != nil {
			return err
		}
		return quant.NVFP4ToGGMLBlocks(packed, scales, in, dst)
	})
	if err != nil {
		return 0, err
	}
	_, err = w.Write(out)
	return global, err
}
