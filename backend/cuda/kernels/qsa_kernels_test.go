//go:build cuda

package kernels

import (
	"compress/gzip"
	"encoding/json"
	"flag"
	"fmt"
	"maps"
	"math"
	"math/rand/v2"
	"os"
	"slices"
	"testing"
	"time"

	gc "github.com/eitamring/gocudrv/cuda"

	"github.com/townsendmerino/goinfer/backend/cuda/internal/launchgeom"
	"github.com/townsendmerino/goinfer/internal/runtime/normact"
	"github.com/townsendmerino/goinfer/internal/runtime/rope"
)

// The Qwen Sparse Attention kernels (qsa.cu) against a CPU reference on random inputs, and the top-k against the micro golden's
// own scores and selections. qsaRefIndex and qsaRefAttend transcribe the CPU indexer and its attention (the indexer as
// select_compression_indices defines it: complete blocks only are candidates, the top Budget/Block of them by Σ_h relu(q_h·k)/√d,
// equal scores taking the lower block, plus the query's own unfinished block outside the budget), built on the same norm and
// rotation the CPU forward uses.

var (
	adQSA      = [2]adMod{{"qsa", qsaPTX}, {"qsa_kv16", qsaKV16PTX}}
	qsaTiming  = flag.Bool("qsa.timing", false, "TestQSAKernels_timing: time the QSA kernels at a few context lengths")
	qsaGolden  = "../../../decoder/testdata/qwen4_moe-tiny/golden.json.gz"
	qsaMicro   = qsaGeom{name: "micro", heads: 4, dim: 16, rhalf: 4, block: 4, budget: 12, nH: 4, nKV: 2, hd: 32, theta: 1e4, addOne: true}
	qsaRealish = qsaGeom{name: "real", heads: 4, dim: 128, rhalf: 32, block: 4, budget: 2048, nH: 16, nKV: 2, hd: 256, theta: 1e7, addOne: true}
)

// qsaGeom is one QSA layer's shapes: the indexer's heads, head dim, rotated half-width, block and budget in tokens, and the
// attention's query heads, KV heads and head dim.
type qsaGeom struct {
	name                             string
	heads, dim, rhalf, block, budget int
	nH, nKV, hd                      int
	theta                            float64
	addOne                           bool
}

const qsaEps = 1e-6

func (g qsaGeom) invFreq() []float64 {
	f := make([]float64, g.rhalf)
	for i := range f {
		f[i] = 1 / math.Pow(g.theta, float64(2*i)/float64(2*g.rhalf))
	}
	return f
}

func (g qsaGeom) ldqk() int { return (g.heads + 1) * g.dim }

// qsaRefState is the reference indexer's state: each complete block's compressed key and the unfinished block's raw rows.
type qsaRefState struct{ blocks, tail []float32 }

// qsaRefSel is one query's selection: the chosen complete blocks (ascending), the first position of its unfinished block, and
// every complete block's score.
type qsaRefSel struct {
	blocks []int
	tail   int
	scores []float32
}

// qsaRefIndex advances st by the row at pos (qk: [heads+1][dim]) and returns the row's normed, rotated query heads and its
// selection.
func qsaRefIndex(g qsaGeom, qn, kn []float32, invF []float64, st *qsaRefState, qk []float32, pos int) ([]float32, qsaRefSel) {
	q := slices.Clone(qk[:g.heads*g.dim])
	k := qk[g.heads*g.dim:]
	normact.RMS(q, qn, g.heads, g.dim, qsaEps, g.addOne)
	rope.Apply(q, g.heads, g.dim, pos, invF, 1)
	st.tail = append(st.tail, k...)
	if len(st.tail) == g.block*g.dim {
		key := make([]float32, g.dim)
		for r := range g.block {
			for j := range g.dim {
				key[j] += st.tail[r*g.dim+j]
			}
		}
		for j := range key {
			key[j] /= float32(g.block)
		}
		normact.RMS(key, kn, 1, g.dim, qsaEps, g.addOne)
		rope.Apply(key, 1, g.dim, pos+1-g.block, invF, 1)
		st.blocks = append(st.blocks, key...)
		st.tail = st.tail[:0]
	}
	complete := len(st.blocks) / g.dim
	sel := qsaRefSel{tail: complete * g.block, scores: make([]float32, complete)}
	inv := float32(1 / math.Sqrt(float64(g.dim)))
	for b := range complete {
		kb := st.blocks[b*g.dim : (b+1)*g.dim]
		var s float32
		for h := range g.heads {
			var dot float32
			for j, v := range q[h*g.dim : (h+1)*g.dim] {
				dot += v * kb[j]
			}
			s += max(dot, 0)
		}
		sel.scores[b] = s * inv
	}
	sel.blocks = qsaRefTop(sel.scores, g.budget/g.block)
	return q, sel
}

// qsaRefTop is the indices of the k highest scores, ascending; every index when there are k or fewer. Equal scores keep the
// lower index.
func qsaRefTop(scores []float32, k int) []int {
	idx := make([]int, len(scores))
	for i := range idx {
		idx[i] = i
	}
	if len(idx) > k {
		slices.SortStableFunc(idx, func(a, b int) int {
			switch {
			case scores[a] > scores[b]:
				return -1
			case scores[a] < scores[b]:
				return 1
			}
			return 0
		})
		idx = idx[:k]
		slices.Sort(idx)
	}
	return idx
}

// positions is the key positions sel attends for the query at pos: the chosen blocks, then the unfinished block up to pos.
func (s qsaRefSel) positions(block, pos int) []int {
	var out []int
	for _, b := range s.blocks {
		for j := range block {
			out = append(out, b*block+j)
		}
	}
	for t := s.tail; t <= pos; t++ {
		out = append(out, t)
	}
	return out
}

// qsaRefAttend is the attention of q ([nH][hd]) over keys and vals ([positions][nKV*hd]) at positions, dots and softmax in float64.
func qsaRefAttend(g qsaGeom, q, keys, vals []float32, positions []int, scale float64) []float32 {
	ctx := make([]float32, g.nH*g.hd)
	scores := make([]float64, len(positions))
	group, stride := g.nH/g.nKV, g.nKV*g.hd
	for h := range g.nH {
		kvh := h / group
		qh := q[h*g.hd : (h+1)*g.hd]
		mx := math.Inf(-1)
		for i, p := range positions {
			kr := keys[p*stride+kvh*g.hd:]
			var dot float64
			for d, v := range qh {
				dot += float64(v) * float64(kr[d])
			}
			scores[i] = dot * scale
			mx = max(mx, scores[i])
		}
		var sum float64
		for i := range scores {
			scores[i] = math.Exp(scores[i] - mx)
			sum += scores[i]
		}
		out := ctx[h*g.hd : (h+1)*g.hd]
		for i, p := range positions {
			wgt := float32(scores[i] / sum)
			vr := vals[p*stride+kvh*g.hd:]
			for d := range out {
				out[d] += wgt * vr[d]
			}
		}
	}
	return ctx
}

func qsaRand(rng *rand.Rand, n int, amp float32) []float32 {
	v := make([]float32, n)
	for i := range v {
		v[i] = (rng.Float32()*2 - 1) * amp
	}
	return v
}

func qsaU32(r *adRig, vals []uint32) *gc.Buffer[uint32] {
	r.t.Helper()
	b := mustAlloc[uint32](r.t, r.cx, max(len(vals), 1))
	r.free = append(r.free, func() { b.Close() })
	adUpload(r, b, vals)
	return b
}

func qsaF64(r *adRig, vals []float64) *gc.Buffer[float64] {
	r.t.Helper()
	b := mustAlloc[float64](r.t, r.cx, max(len(vals), 1))
	r.free = append(r.free, func() { b.Close() })
	adUpload(r, b, vals)
	return b
}

func qsaReadU32(r *adRig, b *gc.Buffer[uint32], n int) []uint32 {
	r.t.Helper()
	out := make([]uint32, n)
	if err := gc.CopyDtoH(r.bg, out, b); err != nil {
		r.t.Fatalf("D2H: %v", err)
	}
	return out
}

func qsaSMs(t *testing.T) int {
	t.Helper()
	dev, err := gc.GetDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	n, err := dev.Attribute(gc.DeviceAttributeMultiprocessorCount)
	if err != nil {
		t.Fatal(err)
	}
	return n
}

// qsaLayer is one QSA layer on the device: the indexer's weights and state (compressed keys, tail slots) and a paged KV cache
// whose block table is a permutation, so every read goes through it.
type qsaLayer struct {
	r       *adRig
	m       adMod
	g       qsaGeom
	f16     bool
	sms     int
	qn, kn  *gc.Buffer[float32]
	invF    *gc.Buffer[float64]
	keys    *gc.Buffer[float32]
	tail    *gc.Buffer[float32]
	kc, vc  gc.KernelArg
	kvt     gc.KernelArg
	scale   float32
	idxInv  float32
	capKeys int
}

// newQSALayer allocates the layer for capKeys positions; keys and vals ([capKeys][nKV*hd], logical order) fill the cache.
func newQSALayer(r *adRig, g qsaGeom, f16 bool, qn, kn []float32, keys, vals []float32, capKeys int, rng *rand.Rand) *qsaLayer {
	kvDim := g.nKV * g.hd
	nb := (capKeys + kvBlockRows - 1) / kvBlockRows
	perm := rng.Perm(nb)
	table := make([]int32, nb)
	kp, vp := make([]float32, (nb+1)*kvBlockRows*kvDim), make([]float32, (nb+1)*kvBlockRows*kvDim)
	for lb := range nb {
		table[lb] = int32(perm[lb] + 1) // block 0 stays the zero block
		for j := range kvBlockRows {
			p := lb*kvBlockRows + j
			if p >= capKeys {
				break
			}
			copy(kp[(int(table[lb])*kvBlockRows+j)*kvDim:], keys[p*kvDim:(p+1)*kvDim])
			copy(vp[(int(table[lb])*kvBlockRows+j)*kvDim:], vals[p*kvDim:(p+1)*kvDim])
		}
	}
	return &qsaLayer{r: r, m: adQSA[map[bool]int{false: 0, true: 1}[f16]], g: g, f16: f16, sms: qsaSMs(r.t),
		qn: r.f32(qn), kn: r.f32(kn), invF: qsaF64(r, g.invFreq()),
		keys: r.zeros((capKeys/g.block + 1) * g.dim), tail: r.zeros(g.block * g.dim),
		kc: r.kv(kp, f16), vc: r.kv(vp, f16), kvt: gc.Arg(r.i32(table)),
		scale: float32(1 / math.Sqrt(float64(g.hd))), idxInv: float32(1 / math.Sqrt(float64(g.dim))), capKeys: capKeys}
}

// qsaOut is what one call leaves: the indexer's queries, every row's scores ([M][ldS]) and selection bitmap ([M][W]), and the
// attention's context ([M][nH*hd]).
type qsaOut struct {
	qo, scores, ctx []float32
	sel             []uint32
	ldS, W          int
}

// qsaCallBufs are one call's device buffers, kept so a timing loop can relaunch without allocating.
type qsaCallBufs struct {
	qk, qo, scores, q, ctx, part *gc.Buffer[float32]
	sel, emask                   *gc.Buffer[uint32]
	ent, ecount                  *gc.Buffer[int32]
}

// qsaPlan is one call's shapes, as the resident will derive them.
type qsaPlan struct {
	startPos, M                    int
	nBlk, ldS, W, R, tiles, entCap int
	splits, bFirst, bEnd, tailRow0 int
	kBudget                        int
	scoreGridX, scoreGridY         int
}

func (l *qsaLayer) plan(startPos, M int) qsaPlan {
	g := l.g
	p := qsaPlan{startPos: startPos, M: M, kBudget: g.budget / g.block}
	p.nBlk = (startPos + M) / g.block
	p.ldS = max(p.nBlk, 1)
	p.W = launchgeom.QSASelWords(p.nBlk)
	p.R = launchgeom.QSATileRows(g.nH / g.nKV)
	p.tiles = (M + p.R - 1) / p.R
	p.entCap = launchgeom.QSAEntCap(min(p.R, M), p.kBudget, p.nBlk)
	p.splits = launchgeom.QSASplits(p.tiles, g.nKV, p.entCap*g.block, l.sms)
	p.bFirst, p.bEnd = startPos/g.block, (startPos+M)/g.block
	p.tailRow0 = max(p.bEnd*g.block-startPos, 0)
	p.scoreGridX = (p.nBlk + launchgeom.QSAScoreBlocks - 1) / launchgeom.QSAScoreBlocks
	p.scoreGridY = (M + launchgeom.QSAScoreRows - 1) / launchgeom.QSAScoreRows
	return p
}

func (l *qsaLayer) alloc(p qsaPlan) *qsaCallBufs {
	g, r := l.g, l.r
	return &qsaCallBufs{
		qk: r.zeros(p.M * g.ldqk()), qo: r.zeros(p.M * g.heads * g.dim), scores: r.zeros(p.M * p.ldS),
		q: r.zeros(p.M * g.nH * g.hd), ctx: r.zeros(p.M * g.nH * g.hd), part: r.zeros(max(p.splits, 2) * p.M * g.nH * (g.hd + 2)),
		sel: qsaU32(r, make([]uint32, p.M*p.W)), emask: qsaU32(r, make([]uint32, p.tiles*p.entCap)),
		ent: r.i32(make([]int32, p.tiles*p.entCap)), ecount: r.i32(make([]int32, p.tiles)),
	}
}

// launchIndexer runs the indexer's five kernels for one call; sync waits after each (the rig's launch does).
func (l *qsaLayer) launchIndexer(p qsaPlan, b *qsaCallBufs, launch func(string, gc.LaunchConfig, ...gc.KernelArg)) {
	g := l.g
	ad := func(v int) gc.KernelArg { return adI(v) }
	one := 0
	if g.addOne {
		one = 1
	}
	launch("qsa_idx_query", adCfg(p.M, 1, 1, g.heads*g.dim, 0), gc.Arg(b.qk), ad(g.ldqk()), gc.Arg(l.qn), gc.Arg(l.invF), ad(g.heads),
		ad(g.dim), ad(g.rhalf), ad(p.startPos), gc.ArgValue(qsaEps), ad(one), gc.ArgValue(1.0), gc.Arg(b.qo))
	if p.bEnd > p.bFirst {
		launch("qsa_idx_compress", adCfg(p.bEnd-p.bFirst, 1, 1, g.dim, 0), gc.Arg(b.qk), ad(g.ldqk()), ad(g.heads*g.dim), gc.Arg(l.tail),
			gc.Arg(l.kn), gc.Arg(l.invF), ad(g.dim), ad(g.rhalf), ad(g.block), ad(p.startPos), ad(p.bFirst), gc.ArgValue(qsaEps), ad(one),
			gc.ArgValue(1.0), gc.Arg(l.keys))
	}
	if p.tailRow0 < p.M {
		launch("qsa_idx_tail", adCfg(p.M-p.tailRow0, 1, 1, g.dim, 0), gc.Arg(b.qk), ad(g.ldqk()), ad(g.heads*g.dim), ad(g.dim), ad(g.block),
			ad(p.startPos), ad(p.tailRow0), gc.Arg(l.tail))
	}
	if p.nBlk > 0 {
		launch("qsa_idx_scores", adCfg(p.scoreGridX, p.scoreGridY, 1, launchgeom.QSAThreads, 0), gc.Arg(b.qo), gc.Arg(l.keys), ad(g.heads),
			ad(g.dim), ad(g.block), ad(p.startPos), ad(p.M), gc.ArgValue(l.idxInv), ad(p.ldS), gc.Arg(b.scores))
	}
	launch("qsa_topk", adCfg(p.M, 1, 1, launchgeom.QSAThreads, 0), gc.Arg(b.scores), ad(p.ldS), ad(p.startPos), ad(g.block), ad(p.kBudget),
		ad(p.W), gc.Arg(b.sel))
}

// launchAttention runs the union and the sparse attention (and the combine when split) for one call.
func (l *qsaLayer) launchAttention(p qsaPlan, b *qsaCallBufs, launch func(string, gc.LaunchConfig, ...gc.KernelArg)) {
	g := l.g
	ad := func(v int) gc.KernelArg { return adI(v) }
	launch("qsa_union", adCfg(p.tiles, 1, 1, launchgeom.QSAThreads, 0), gc.Arg(b.sel), ad(p.W), ad(p.M), ad(p.R), ad(p.entCap),
		gc.Arg(b.ent), gc.Arg(b.emask), gc.Arg(b.ecount))
	launch("attn_qsa_rows", adCfg(g.nKV, p.tiles, p.splits, launchgeom.QSAThreads, int(launchgeom.QSAAttnShmem(g.hd))), gc.Arg(b.q), l.kc, l.vc,
		l.kvt, gc.Arg(b.ent), gc.Arg(b.emask), gc.Arg(b.ecount), ad(p.entCap), ad(g.nH), ad(g.nKV), ad(g.hd), ad(p.startPos), ad(p.M), ad(p.R),
		ad(g.block), gc.ArgValue(l.scale), gc.Arg(b.ctx), gc.Arg(b.part))
	if p.splits > 1 {
		launch("attn_qsa_combine", adCfg(g.nH, p.M, 1, g.hd, 0), gc.Arg(b.part), ad(p.splits), ad(g.nH), ad(g.hd), gc.Arg(b.ctx))
	}
}

// call runs one call over rows [startPos, startPos+M): qk ([M][heads+1][dim]) and q ([M][nH][hd]).
func (l *qsaLayer) call(startPos, M int, qk, q []float32) qsaOut {
	r := l.r
	p := l.plan(startPos, M)
	b := l.alloc(p)
	adUpload(r, b.qk, qk)
	adUpload(r, b.q, q)
	launch := func(k string, cfg gc.LaunchConfig, args ...gc.KernelArg) { r.launch(l.m, k, cfg, args...) }
	l.launchIndexer(p, b, launch)
	l.launchAttention(p, b, launch)
	return qsaOut{qo: r.read(b.qo, M*l.g.heads*l.g.dim), scores: r.read(b.scores, M*p.ldS), ctx: r.read(b.ctx, M*l.g.nH*l.g.hd),
		sel: qsaReadU32(r, b.sel, M*p.W), ldS: p.ldS, W: p.W}
}

// qsaDecodeSel turns row bitmap words for the query at pos into its chosen complete blocks and whether its unfinished block is
// attended; it reports a set bit past the unfinished block.
func qsaDecodeSel(words []uint32, block, pos int) (blocks []int, tail bool, stray int) {
	nC := (pos + 1) / block
	stray = -1
	for w, word := range words {
		for bit := range 32 {
			if word>>bit&1 == 0 {
				continue
			}
			switch b := w*32 + bit; {
			case b < nC:
				blocks = append(blocks, b)
			case b == nC:
				tail = true
			default:
				stray = b
			}
		}
	}
	return blocks, tail, stray
}

// qsaParity drives one geometry over a chunk plan (each entry a call's row count; 1 is a decode step) and holds every row's
// indexer queries and scores, its selection exactly, and the sampled rows' attention to the reference.
func qsaParity(t *testing.T, g qsaGeom, f16 bool, chunks []int, every int, seed uint64) {
	r, _ := newAdRig(t)
	defer r.release()
	rng := rand.New(rand.NewPCG(seed, 0x9e3))
	T := 0
	for _, c := range chunks {
		T += c
	}
	kvDim := g.nKV * g.hd
	qn, kn := qsaRand(rng, g.dim, 0.5), qsaRand(rng, g.dim, 0.5)
	qkAll := qsaRand(rng, T*g.ldqk(), 1)
	qAll := qsaRand(rng, T*g.nH*g.hd, 1)
	keys, vals := qsaRand(rng, T*kvDim, 1), qsaRand(rng, T*kvDim, 1)
	if f16 {
		for i := range keys {
			keys[i], vals[i] = f16rne(keys[i]), f16rne(vals[i])
		}
	}
	l := newQSALayer(r, g, f16, qn, kn, keys, vals, T, rng)
	invF := g.invFreq()
	var st qsaRefState
	var exactQ, exactS, nS, nAttn int
	var worstQ, worstS, worstCtx float64
	start := 0
	for ci, M := range chunks {
		got := l.call(start, M, qkAll[start*g.ldqk():(start+M)*g.ldqk()], qAll[start*g.nH*g.hd:(start+M)*g.nH*g.hd])
		for i := range M {
			pos := start + i
			qRef, sel := qsaRefIndex(g, qn, kn, invF, &st, qkAll[pos*g.ldqk():(pos+1)*g.ldqk()], pos)
			for j, v := range qRef {
				gv := got.qo[i*len(qRef)+j]
				if gv == v {
					exactQ++
				}
				worstQ = max(worstQ, math.Abs(float64(gv-v))/max(math.Abs(float64(v)), 1e-3))
			}
			gs := got.scores[i*got.ldS : i*got.ldS+len(sel.scores)]
			for b, v := range sel.scores {
				nS++
				if gs[b] == v {
					exactS++
				}
				worstS = max(worstS, math.Abs(float64(gs[b]-v))/max(math.Abs(float64(v)), 1e-3))
			}
			blocks, tail, stray := qsaDecodeSel(got.sel[i*got.W:(i+1)*got.W], g.block, pos)
			wantTail := sel.tail <= pos
			if stray >= 0 || tail != wantTail || !slices.Equal(blocks, sel.blocks) {
				t.Fatalf("%s chunk %d (rows %d..%d) pos %d: selection blocks %v tail %v (stray bit %d), want blocks %v tail %v",
					g.name, ci, start, start+M-1, pos, blocks, tail, stray, sel.blocks, wantTail)
			}
			if onGPU := qsaRefTop(gs, g.budget/g.block); !slices.Equal(blocks, onGPU) {
				t.Fatalf("%s pos %d: the kernel's top-k of its own scores is %v, the reference's top-k of them %v", g.name, pos, blocks, onGPU)
			}
			if M == 1 || i == 0 || i == M-1 || pos%every == 0 {
				want := qsaRefAttend(g, qAll[pos*g.nH*g.hd:(pos+1)*g.nH*g.hd], keys, vals, sel.positions(g.block, pos), float64(l.scale))
				gotCtx := got.ctx[i*g.nH*g.hd : (i+1)*g.nH*g.hd]
				for j, v := range want {
					worstCtx = max(worstCtx, math.Abs(float64(gotCtx[j]-v)))
				}
				nAttn++
			}
		}
		start += M
	}
	t.Logf("%s f16=%v, %d positions in %d calls: indexer q %d/%d bit-equal (worst rel %.2g); scores %d/%d bit-equal (worst rel %.2g); every selection equal; attention on %d rows, worst |Δ| %.3g",
		g.name, f16, T, len(chunks), exactQ, T*g.heads*g.dim, worstQ, exactS, nS, worstS, nAttn, worstCtx)
	if worstQ > 1e-5 || worstS > 1e-5 {
		t.Errorf("indexer: worst relative error q %.3g, scores %.3g, want at most 1e-5", worstQ, worstS)
	}
	if worstCtx > 2e-5 {
		t.Errorf("attention: worst |Δ| %.3g over values in [-1, 1], want at most 2e-5", worstCtx)
	}
}

// TestQSAKernels_microParity: the micro model's shapes (4 indexer heads of 16, budget 3 blocks, 4/2 heads of 32) over 64
// positions, as one prefill and as prefill chunks with decode steps between, on both cache types. Past position 15 the top-k
// chooses, and a row that completes a block can drop it.
func TestQSAKernels_microParity(t *testing.T) {
	for _, f16 := range []bool{false, true} {
		qsaParity(t, qsaMicro, f16, []int{64}, 1, 1)
		qsaParity(t, qsaMicro, f16, []int{5, 1, 1, 1, 9, 1, 30, 1, 1, 1, 1, 13}, 1, 2)
	}
	g := qsaMicro
	g.addOne = false
	qsaParity(t, g, false, []int{3, 1, 40, 1, 2, 1}, 1, 3)
}

// TestQSAKernels_realShapes: the released model's shapes (4 indexer heads of 128, budget 512 blocks, 16/2 heads of 256) past the
// budget: prefill chunks that cross it and decode steps after, each row's selection exact.
func TestQSAKernels_realShapes(t *testing.T) {
	qsaParity(t, qsaRealish, true, []int{1500, 1, 1, 1, 600, 1, 1, 1, 1, 517, 1, 1, 1, 1, 1}, 37, 4)
	qsaParity(t, qsaRealish, false, []int{2049, 1, 1, 1, 1, 66, 1, 1}, 41, 5)
}

// qsaGoldenFile is the part of the micro golden the top-k is held to: per QSA layer, every position's scores over the blocks
// (null where transformers masked one), the blocks it chose and its unfinished block's positions.
type qsaGoldenFile struct {
	Indexer []struct {
		Layer         int          `json:"layer"`
		Budget        int          `json:"budget"`
		CompressRatio int          `json:"compress_ratio"`
		Scores        [][]*float32 `json:"scores"`
		Blocks        [][]int      `json:"blocks"`
		Tail          [][]int      `json:"tail"`
	} `json:"indexer"`
}

// qsaSameUpToTies reports whether two choices of equal size differ only among blocks scoring exactly the lowest chosen score.
// torch.topk leaves the order of equal scores unspecified, and indexer scores tie exactly at 0 when every head's dot is negative;
// the kernel, like the CPU reference, takes the lower block.
func qsaSameUpToTies(got, want []int, scores []float32) bool {
	if len(got) != len(want) || len(got) == 0 {
		return false
	}
	kth := scores[got[0]]
	for _, b := range append(slices.Clone(got), want...) {
		kth = min(kth, scores[b])
	}
	for _, b := range got {
		if !slices.Contains(want, b) && scores[b] != kth {
			return false
		}
	}
	for _, b := range want {
		if !slices.Contains(got, b) && scores[b] != kth {
			return false
		}
	}
	return true
}

// TestQSAKernels_microGoldenSelection feeds transformers' own indexer scores for the micro model's two QSA layers to qsa_topk and
// holds every position's selection to the blocks and tail transformers chose, up to the order of exactly equal scores, including
// the positions whose just-completed block lost the top-k.
func TestQSAKernels_microGoldenSelection(t *testing.T) {
	f, err := os.Open(qsaGolden)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	zr, err := gzip.NewReader(f)
	if err != nil {
		t.Fatal(err)
	}
	var gold qsaGoldenFile
	if err := json.NewDecoder(zr).Decode(&gold); err != nil {
		t.Fatal(err)
	}
	if len(gold.Indexer) != 2 {
		t.Fatalf("golden has %d QSA layers, want 2", len(gold.Indexer))
	}
	r, _ := newAdRig(t)
	defer r.release()
	dropped, ties := 0, 0
	for _, li := range gold.Indexer {
		T, block, K := len(li.Scores), li.CompressRatio, li.Budget/li.CompressRatio
		ldS := len(li.Scores[0])
		flat := make([]float32, T*ldS)
		for p, row := range li.Scores {
			for b, v := range row {
				if v != nil && b < (p+1)/block {
					flat[p*ldS+b] = *v
				} else if b < (p+1)/block {
					t.Fatalf("layer %d pos %d: block %d is a candidate with no score", li.Layer, p, b)
				}
			}
		}
		W := launchgeom.QSASelWords(T / block)
		sel := qsaU32(r, make([]uint32, T*W))
		r.launch(adQSA[0], "qsa_topk", adCfg(T, 1, 1, launchgeom.QSAThreads, 0), gc.Arg(r.f32(flat)), adI(ldS), adI(0), adI(block), adI(K), adI(W), gc.Arg(sel))
		words := qsaReadU32(r, sel, T*W)
		for p := range T {
			blocks, tail, stray := qsaDecodeSel(words[p*W:(p+1)*W], block, p)
			wantTail := len(li.Tail[p]) > 0
			same := slices.Equal(blocks, li.Blocks[p])
			if !same && qsaSameUpToTies(blocks, li.Blocks[p], flat[p*ldS:p*ldS+(p+1)/block]) {
				ties++
				same = true
			}
			if stray >= 0 || tail != wantTail || !same {
				t.Errorf("layer %d pos %d: blocks %v tail %v (stray %d), transformers chose %v tail %v", li.Layer, p, blocks, tail, stray, li.Blocks[p], li.Tail[p])
			}
			if nC := (p + 1) / block; (p+1)%block == 0 && !slices.Contains(blocks, nC-1) {
				dropped++
			}
		}
	}
	if dropped == 0 {
		t.Errorf("no position dropped its just-completed block: the golden no longer exercises that case")
	}
	t.Logf("%d QSA layers x %d positions: every selection equals transformers' (%d of them up to equal scores); %d positions dropped their own completed block",
		len(gold.Indexer), len(gold.Indexer[0].Scores), ties, dropped)
}

// TestQSAKernels_timing times one layer's QSA at the released model's shapes on an f16 cache: a decode step and a 512-row prefill
// chunk ending at each context length, every kernel launched back to back and the stream synchronised once per repetition.
// Opt-in (-qsa.timing): it needs ~0.5 GB of device memory at 40k.
func TestQSAKernels_timing(t *testing.T) {
	if !*qsaTiming {
		t.Skip("-qsa.timing not set")
	}
	g := qsaRealish
	for _, ctxLen := range []int{2048, 10240, 40960} {
		r, _ := newAdRig(t)
		rng := rand.New(rand.NewPCG(uint64(ctxLen), 7))
		kvDim := g.nKV * g.hd
		keys, vals := qsaRand(rng, ctxLen*kvDim, 1), qsaRand(rng, ctxLen*kvDim, 1)
		l := newQSALayer(r, g, true, qsaRand(rng, g.dim, 0.5), qsaRand(rng, g.dim, 0.5), keys, vals, ctxLen, rng)
		adUpload(r, l.keys, qsaRand(rng, (ctxLen/g.block+1)*g.dim, 1))
		for _, M := range []int{1, 512} {
			p := l.plan(ctxLen-M, M)
			b := l.alloc(p)
			adUpload(r, b.qk, qsaRand(rng, M*g.ldqk(), 1))
			adUpload(r, b.q, qsaRand(rng, M*g.nH*g.hd, 1))
			times := map[string]time.Duration{}
			var order []string
			for rep := range 25 {
				run := func(k string, cfg gc.LaunchConfig, args ...gc.KernelArg) {
					t0 := time.Now()
					r.launch(l.m, k, cfg, args...)
					if rep >= 5 {
						if _, ok := times[k]; !ok {
							order = append(order, k)
						}
						times[k] += time.Since(t0)
					}
				}
				// the indexer would overwrite the tail slots and keys it reads; rows past ctxLen-M are rewritten identically.
				l.launchIndexer(p, b, run)
				l.launchAttention(p, b, run)
			}
			line := ""
			for _, k := range order {
				line += fmt.Sprintf(" %s %.1fµs", k, float64((times[k]/20).Nanoseconds())/1e3)
			}
			// The same launches back to back on the stream, synchronised once per repetition.
			queue := func(k string, cfg gc.LaunchConfig, args ...gc.KernelArg) {
				if err := r.fn(l.m, k).LaunchOn(r.bg, r.st, cfg, args...); err != nil {
					t.Fatalf("%s: %v", k, err)
				}
			}
			var pipe time.Duration
			for rep := range 25 {
				t0 := time.Now()
				l.launchIndexer(p, b, queue)
				l.launchAttention(p, b, queue)
				if err := r.st.Synchronize(r.bg); err != nil {
					t.Fatal(err)
				}
				if rep >= 5 {
					pipe += time.Since(t0)
				}
			}
			t.Logf("ctx %d, %d row(s): %.1fµs per layer call queued back to back (splits %d, union cap %d); each launch synchronised:%s",
				ctxLen, M, float64((pipe/20).Nanoseconds())/1e3, p.splits, p.entCap, line)
		}
		r.release()
	}
}

// qsaHostUnion is qsa_union on the host: for each tile of R rows of sel (each row's chosen blocks, ascending, its unfinished
// block included), the ascending union with a row mask per block, padded to entCap a tile.
func qsaHostUnion(sel [][]int, R, entCap int) (ent []int32, mask []uint32, count []int32) {
	for row0 := 0; row0 < len(sel); row0 += R {
		masks := map[int]uint32{}
		for r := row0; r < min(row0+R, len(sel)); r++ {
			for _, b := range sel[r] {
				masks[b] |= 1 << (r - row0)
			}
		}
		ids := slices.Sorted(maps.Keys(masks))
		te, tm := make([]int32, entCap), make([]uint32, entCap)
		for i, b := range ids {
			te[i], tm[i] = int32(b), masks[b]
		}
		ent, mask, count = append(ent, te...), append(mask, tm...), append(count, int32(len(ids)))
	}
	return ent, mask, count
}

// adCasesQSA: attn_qsa_rows (qsa.cu) at three head geometries, for decode and prefill rows below and past a 512-block budget,
// unsplit and at the splits launchgeom.QSASplits gives a 40-multiprocessor device; attn_qsa_combine folds the splits inside the
// case. Each row's selection is fixed by a seeded draw, its unfinished block included.
func adCasesQSA() []adCase {
	const block, budget = 4, 512
	var cs []adCase
	for kvi, m := range adQSA {
		for _, g := range []struct{ hd, nH, nKV int }{{64, 4, 2}, {128, 8, 2}, {256, 16, 2}} {
			for _, sm := range [][2]int{{0, 1}, {130, 1}, {2100, 1}, {0, 17}, {2030, 24}} {
				f16, startPos, M := kvi == 1, sm[0], sm[1]
				R := launchgeom.QSATileRows(g.nH / g.nKV)
				tiles, nBlk := (M+R-1)/R, (startPos+M)/block
				entCap := launchgeom.QSAEntCap(min(R, M), budget, nBlk)
				for _, splits := range slices.Compact([]int{1, launchgeom.QSASplits(tiles, g.nKV, entCap*block, 40)}) {
					cs = append(cs, adCase{"attn_qsa_rows", fmt.Sprintf("attn_qsa_rows/%s/hd%d/s%d_m%d/split%d", adKVNames[kvi], g.hd, startPos, M, splits),
						func(r *adRig) [][]float32 {
							rng := rand.New(rand.NewPCG(uint64(startPos), uint64(M)))
							sel := make([][]int, M)
							for i := range M {
								pos := startPos + i
								nC := (pos + 1) / block
								blocks := rng.Perm(nC)
								if nC > budget {
									blocks = blocks[:budget]
								}
								slices.Sort(blocks)
								if (pos+1)%block != 0 {
									blocks = append(blocks, nC)
								}
								sel[i] = blocks
							}
							ent, mask, count := qsaHostUnion(sel, R, entCap)
							keys, kvDim := startPos+M, g.nKV*g.hd
							q := r.f32(adRand(M*g.nH*g.hd, 111, 1))
							kc, vc := r.kv(adRand(keys*kvDim, 112, 1), f16), r.kv(adRand(keys*kvDim, 113, 1), f16)
							ctx, part := r.zeros(M*g.nH*g.hd), r.zeros(max(splits, 2)*M*g.nH*(g.hd+2))
							r.launch(m, "attn_qsa_rows", adCfg(g.nKV, tiles, splits, launchgeom.QSAThreads, int(launchgeom.QSAAttnShmem(g.hd))), gc.Arg(q), kc, vc,
								r.kvt(keys), gc.Arg(r.i32(ent)), gc.Arg(qsaU32(r, mask)), gc.Arg(r.i32(count)), adI(entCap), adI(g.nH), adI(g.nKV), adI(g.hd),
								adI(startPos), adI(M), adI(R), adI(block), gc.ArgValue(adScale(g.hd)), gc.Arg(ctx), gc.Arg(part))
							if splits > 1 {
								r.launch(m, "attn_qsa_combine", adCfg(g.nH, M, 1, g.hd, 0), gc.Arg(part), adI(splits), adI(g.nH), adI(g.hd), gc.Arg(ctx))
							}
							return [][]float32{r.read(ctx, M*g.nH*g.hd)}
						}})
				}
			}
		}
	}
	return cs
}
