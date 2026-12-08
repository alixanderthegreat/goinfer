package archparts

import (
	"fmt"
	"io"
	"sync"

	"github.com/townsendmerino/aikit/v2/mmap"
)

// KQuantSrc is the GGUF tensor an int8 matmul of a q4k load was re-quantized from: kind "q5k", "q6k" or "iq3s", and the source
// row of destination row r: start+r for a plain load or a fused split (perm nil), else perm[r] (a RoPE permutation).
type KQuantSrc struct {
	Tensor string
	Kind   string
	Start  int
	Perm   []int32
	// File and Offset locate an iq3s tensor's blocks: the GGUF file (a split set's shard) and the byte offset of its first block,
	// read from the file's header once the load has its path (the load's reader has no IQ3_S accessor). Dims is the tensor's
	// GGUF dims. All three are empty for q5k and q6k, which the load's reader serves.
	File   string
	Offset int64
	Dims   []int
	// int8Bytes and nativeBytes are the weight's int8 copy (rows and per-row scales) and the file's blocks for it: what a lane
	// that uploads the blocks saves on the device (kquantSavings).
	Int8Bytes, NativeBytes int64
	// ColTile is a q4k source's column tiling: {numKHeads, numVPerK, headDim} when the file's columns are a Qwen3.5 DeltaNet
	// out_proj's V-head-tiled order (the int8 copy's are un-tiled), so a lane that uploads the blocks must feed the weight its
	// input in tiled order (V head h at (h % numVPerK)·numKHeads + h / numVPerK). Zero for every other source.
	ColTile [3]int
}

// KQuantBlockBytes is a native kind's bytes per 256 weights: a Q5_K, Q6_K or IQ3_S block. Any other kind is 0.
func KQuantBlockBytes(kind string) int {
	switch kind {
	case "q4k":
		return 144
	case "q5k":
		return 176
	case "q6k":
		return 210
	case "iq3s":
		return 110
	}
	return 0
}

// Src is destination row r's source row.
func (s KQuantSrc) Src(r int) int {
	if s.Perm != nil {
		return int(s.Perm[r])
	}
	return s.Start + r
}

// KQuantRows maps rows destination rows to their source rows (rowSrc(r) / in): start for a run start, start+1, ... (perm nil),
// else every row's source in perm.
func KQuantRows(rows, in int, rowSrc func(r int) int) (start int, perm []int32) {
	start = rowSrc(0) / in
	for r := range rows {
		if rowSrc(r)/in != start+r {
			perm = make([]int32, rows)
			for i := range perm {
				perm[i] = int32(rowSrc(i) / in)
			}
			return start, perm
		}
	}
	return start, nil
}

// KQuantServes reports whether a raw accessor's answer (dims, ok; its caller has already handled an error) for a weight of rows
// destination rows over in columns, mapped by src, is one KQuantReader.Rows will serve: stored as the kind asked, two dims whose
// columns are in (positive, a multiple of 256), and every source row inside the tensor (a run, or a permutation of exactly rows
// entries).
// noteKQuant records only such a source and Rows checks the same, both with the weight's own columns and rows, so a recorded
// weight is one the lane uploads natively.
func KQuantServes(dims []int, ok bool, in int, src KQuantSrc, rows int) bool {
	if !ok || len(dims) != 2 || dims[0] != in || in <= 0 || in%256 != 0 || rows <= 0 {
		return false
	}
	if src.Perm == nil {
		return src.Start >= 0 && src.Start+rows <= dims[1]
	}
	if len(src.Perm) != rows {
		return false
	}
	for _, r := range src.Perm {
		if r < 0 || int(r) >= dims[1] {
			return false
		}
	}
	return true
}

// KQuantMu guards every Weights.kquant while a load records into it: parallelLayers builds layers on several goroutines.
// Package-level because Weights is copied by value in places, and loads are few.
var KQuantMu sync.Mutex

// IQ3SCandidate reports whether a tensor of GGUF dims, n bytes in its file, has IQ3_S's 110 bytes per 256 weights in rows of
// whole blocks. Q3_K's blocks are the same size: ResolveIQ3S settles which it is from the file's header.
func IQ3SCandidate(dims []int, n int) bool {
	return len(dims) == 2 && dims[0] > 0 && dims[0]%256 == 0 && n == dims[0]/256*dims[1]*KQuantBlockBytes("iq3s")
}

// LocateIQ3S settles the "iq3s" records of kq (a Weights' KQuant) from where the model's files put their IQ3_S tensors: one
// found keeps its file and the byte offset of its first block, and any other record of that kind (a Q3_K tensor) is dropped,
// so the lane keeps its int8 copy.
func LocateIQ3S(kq map[*int8]KQuantSrc, found func(name string) (file string, offset int64, ok bool)) {
	KQuantMu.Lock()
	defer KQuantMu.Unlock()
	for k, s := range kq {
		if s.Kind != "iq3s" {
			continue
		}
		var ok bool
		if s.File, s.Offset, ok = found(s.Tensor); !ok {
			delete(kq, k)
			continue
		}
		kq[k] = s
	}
}

// KQuantFiles maps the files an IQ3_S source's blocks are read from (KQuantSrc.File), each once, until Close. Safe for
// concurrent use.
type KQuantFiles struct {
	mu   sync.Mutex
	maps map[string][]byte
}

// Raw is src's blocks, every row of its tensor, and the tensor's GGUF dims: Q5_K and Q6_K from q5 and q6 (the load's reader),
// IQ3_S from its file, mapped here.
func (k *KQuantFiles) Raw(src KQuantSrc, q4, q5, q6 func(string) ([]int, []byte, bool, error)) (dims []int, raw []byte, ok bool, err error) {
	switch src.Kind {
	case "q4k":
		return q4(src.Tensor)
	case "q5k":
		return q5(src.Tensor)
	case "q6k":
		return q6(src.Tensor)
	case "iq3s":
		return k.iq3s(src)
	}
	return nil, nil, false, fmt.Errorf("%q has kind %q", src.Tensor, src.Kind)
}

func (k *KQuantFiles) iq3s(src KQuantSrc) (dims []int, raw []byte, ok bool, err error) {
	if src.File == "" || len(src.Dims) != 2 {
		return nil, nil, false, nil
	}
	k.mu.Lock()
	defer k.mu.Unlock()
	m, ok := k.maps[src.File]
	if !ok {
		if m, err = mmap.MapReadOnly(src.File); err != nil {
			return nil, nil, false, err
		}
		if k.maps == nil {
			k.maps = map[string][]byte{}
		}
		k.maps[src.File] = m
	}
	n := int64(src.Dims[0]/256) * int64(src.Dims[1]) * int64(KQuantBlockBytes("iq3s"))
	if src.Offset < 0 || src.Offset+n > int64(len(m)) {
		return nil, nil, false, fmt.Errorf("%q's %d bytes at %d run past %s (%d bytes)", src.Tensor, n, src.Offset, src.File, len(m))
	}
	return src.Dims, m[src.Offset : src.Offset+n], true, nil
}

// Close unmaps every file k mapped, and closes also (the reader's own mapping of the model) when closeAlso is set.
func (k *KQuantFiles) Close(closeAlso bool, also io.Closer) error {
	k.mu.Lock()
	defer k.mu.Unlock()
	var first error
	if closeAlso {
		first = also.Close()
	}
	for p, m := range k.maps {
		if err := mmap.Unmap(m); err != nil && first == nil {
			first = err
		}
		delete(k.maps, p)
	}
	return first
}
