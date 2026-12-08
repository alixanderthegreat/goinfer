//go:build cuda && goinfer_testhooks

package cuda

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"

	gc "github.com/eitamring/gocudrv/cuda"
	"github.com/townsendmerino/goinfer/decoder"
)

// Qwen4-MoE on CUDA against the CPU forward (internal/runtime/qwen4), both tiny fixtures, at int4 (the resident MoE GEMVs take int4
// expert stacks). One token sequence, decoded token by token on both, logits compared at every position. The sequence is long
// enough for the indexer to choose among blocks (past budget/compress_ratio of them), and it carries the end-of-sequence id three
// times, so the n-gram block's history restarts mid-run.
//
// Each fixture runs twice. "dense" sets the indexer budget past the sequence and routes every token to every expert, on both
// sides, so nothing in the forward is a discrete choice: there the bar is the one the DeltaNet families hold
// (TestQwen35ResidentParityCUDA), worst cosine >= 0.95 and drift <= 0.02, and it is what holds the wiring. "as-is" runs the
// fixture's own top-k routing and block selection. The resident's int8 activations move the hidden state by the floor the dense
// run shows, and on these random-weight fixtures that is enough to flip a near-tied expert or indexer block now and then (the CPU's
// own golden test, decoder.TestQwen4MoeMicroGolden, meets indexer ties): a flip dips one or a few positions and the run recovers,
// where a wiring error compounds. So there the bar is the argmax on 85% of positions, cosine >= 0.99 on 85% of them, and the
// last 8 positions at cosine >= 0.99.
//
// Then, in both, the prefill: after Reset, a prompt runs through ForwardNoLogits (the head skipped, as the sequential prefill runs
// it) and decode continues from its end against the CPU's logits at the same positions. And a replay: the first run's opening
// tokens after Reset must reproduce its own logits, which nothing but state left over from the first sequence can break.
func TestQwen4ResidentParityCUDA(t *testing.T) {
	if err := gc.Init(); err != nil {
		t.Skipf("cuInit failed (no driver): %v", err)
	}
	if _, err := gc.GetDevice(0); err != nil {
		t.Skipf("no CUDA device: %v", err)
	}
	for _, fx := range []struct {
		name  string
		eos   int
		micro bool // the micro checkpoint, written in the loader's layout first (qwen4RelayoutMicroCUDA)
	}{{"qwen4-moe-tiny", 2, false}, {"qwen4_moe-tiny", 255, true}} {
		for _, dense := range []bool{true, false} {
			t.Run(fx.name+map[bool]string{true: "/dense", false: "/as-is"}[dense], func(t *testing.T) {
				src := "../../decoder/testdata/" + fx.name
				if _, err := os.Stat(src + "/model.safetensors"); err != nil {
					t.Skipf("no qwen4_moe fixture at %s: %v", src, err)
				}
				dir := t.TempDir()
				var err error
				if fx.micro {
					err = qwen4RelayoutMicroCUDA(src, dir)
				} else {
					err = os.CopyFS(dir, os.DirFS(src))
				}
				if err == nil && dense {
					err = qwen4DenseConfig(dir, 4096)
				}
				if err != nil {
					t.Fatal(err)
				}
				qwen4ResidentParityCUDA(t, dir, fx.eos, dense)
			})
		}
	}
}

// qwen4DenseConfig rewrites dir's config so nothing in the forward is a discrete choice: the indexer budget past budget positions,
// and every expert routed.
func qwen4DenseConfig(dir string, budget int) error {
	path := filepath.Join(dir, "config.json")
	raw, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	var c map[string]any
	if err := json.Unmarshal(raw, &c); err != nil {
		return err
	}
	tc := c
	if x, ok := c["text_config"].(map[string]any); ok {
		tc = x
	}
	if tc["num_experts"] == nil || tc["indexer_budget"] == nil {
		return fmt.Errorf("%s has no num_experts or indexer_budget", path)
	}
	tc["indexer_budget"], tc["num_experts_per_tok"] = budget, tc["num_experts"]
	if raw, err = json.Marshal(c); err != nil {
		return err
	}
	return os.WriteFile(path, raw, 0o644)
}

const qwen4ParityTokens = 128

// eos is the fixture's end-of-sequence id (its config's eos_token_id); dense selects the strict bars.
func qwen4ResidentParityCUDA(t *testing.T, ckpt string, eos int, dense bool) {
	mRes, err := decoder.Load(ckpt, decoder.Options{Backend: "cuda", Quant: "int4"})
	if err != nil {
		t.Fatalf("load cuda: %v", err)
	}
	defer mRes.Close()
	rf := mRes.ResidentForwardForTest()
	if rf == nil {
		t.Fatalf("qwen4_moe did not go resident: decode path %q; decline: %s", mRes.DecodePath(), mRes.ResidentDecline())
	}
	t.Logf("resident decode path: %s", mRes.DecodePath())
	mCPU, err := decoder.Load(ckpt, decoder.Options{Backend: "cpu", Quant: "int4"})
	if err != nil {
		t.Fatalf("load cpu: %v", err)
	}
	defer mCPU.Close()
	_, _, _, _, _, _, vocab := mCPU.Dims()
	tok := func(i int) int {
		if i == 40 || i == 77 || i == 78 {
			return eos
		}
		return (i*131 + 7) % vocab
	}

	cache := mCPU.NewCache(qwen4ParityTokens + 1)
	want, got := make([][]float32, qwen4ParityTokens), make([][]float32, qwen4ParityTokens)
	rf.Reset()
	worst, first, agree, close := 1.0, 1.0, 0, 0
	tail := 1.0 // the worst cosine over the last 8 positions
	var firstRun [][]float32
	for i := range qwen4ParityTokens {
		lc, err := mCPU.ForwardForTest(tok(i), cache)
		if err != nil {
			t.Fatalf("cpu forward[%d]: %v", i, err)
		}
		want[i] = slices.Clone(lc)
		lr, err := rf.Forward(mRes.EmbedResidentForTest(tok(i)), i)
		if err != nil {
			t.Fatalf("resident forward[%d]: %v", i, err)
		}
		got[i] = slices.Clone(lr)
		if len(firstRun) < 16 {
			firstRun = append(firstRun, got[i])
		}
		if argmaxF32(lc) == argmaxF32(lr) {
			agree++
		}
		cos, maxAbs := cosF32(lc, lr)
		if i == 0 {
			first = cos
		}
		worst = min(worst, cos)
		if cos >= 0.99 {
			close++
		}
		if i >= qwen4ParityTokens-8 {
			tail = min(tail, cos)
		}
		if i+1 == 1 || i+1 == 16 || i+1 == 64 || i+1 == qwen4ParityTokens || cos < 0.99 {
			t.Logf("  tok %4d: cosine=%.6f maxAbs=%.4g", i+1, cos, maxAbs)
		}
	}
	t.Logf("  decode: worst cosine over %d tokens %.6f (tok1 %.6f, drift %.4f, last 8 %.6f); cosine >= 0.99 on %d; argmax agree %d/%d",
		qwen4ParityTokens, worst, first, first-worst, tail, close, agree, qwen4ParityTokens)
	switch {
	case dense && first-worst > 0.02:
		t.Errorf("cosine drifts over the run: tok1 %.6f, worst %.6f", first, worst)
	case dense && worst < 0.95:
		t.Errorf("worst cosine %.6f < 0.95", worst)
	case !dense && (agree < qwen4ParityTokens*85/100 || close < qwen4ParityTokens*85/100 || tail < 0.99):
		t.Errorf("argmax agrees on %d and cosine >= 0.99 holds on %d of %d positions (want 85%% each), the last 8 at worst %.6f (want 0.99)",
			agree, close, qwen4ParityTokens, tail)
	}

	// Prefill: the prompt's rows through the head-less path, then decode from its end.
	noLogits, ok := rf.(interface {
		ForwardNoLogits(embedding []float32, pos int) error
	})
	if !ok {
		t.Fatalf("the resident has no ForwardNoLogits")
	}
	const prompt = 50
	rf.Reset()
	for i := range prompt {
		if err := noLogits.ForwardNoLogits(mRes.EmbedResidentForTest(tok(i)), i); err != nil {
			t.Fatalf("resident prefill[%d]: %v", i, err)
		}
	}
	worstPrefill, worstSelf := 1.0, 1.0
	for i := prompt; i < prompt+30; i++ {
		lr, err := rf.Forward(mRes.EmbedResidentForTest(tok(i)), i)
		if err != nil {
			t.Fatalf("resident decode after prefill[%d]: %v", i, err)
		}
		cos, _ := cosF32(want[i], lr)
		worstPrefill = min(worstPrefill, cos)
		self, _ := cosF32(got[i], lr)
		worstSelf = min(worstSelf, self)
	}
	t.Logf("  after a %d-token prefill: worst cosine over 30 decoded tokens %.6f against the CPU, %.9f against the decode run",
		prompt, worstPrefill, worstSelf)
	if dense && worstPrefill < 0.95 {
		t.Errorf("decode after the prefill: worst cosine %.6f < 0.95", worstPrefill)
	}
	if worstSelf < 0.9999999 {
		t.Errorf("decode after the prefill differs from decoding the same tokens (worst self-cosine %.9f): the head-less rows left "+
			"different state", worstSelf)
	}

	rf.Reset()
	worstReplay := 1.0
	for i := range len(firstRun) {
		lr, err := rf.Forward(mRes.EmbedResidentForTest(tok(i)), i)
		if err != nil {
			t.Fatalf("resident replay[%d]: %v", i, err)
		}
		cos, _ := cosF32(firstRun[i], lr)
		worstReplay = min(worstReplay, cos)
	}
	t.Logf("  replay after Reset: worst self-cosine %.9f", worstReplay)
	if worstReplay < 0.9999999 {
		t.Errorf("replaying the opening tokens after Reset gives different logits (worst self-cosine %.9f): state carried over", worstReplay)
	}
}

// qwen4RelayoutMicroCUDA is decoder's qwen4RelayoutMicro (decoder/qwen4_test.go): src's checkpoint written to dst in the layout the
// qwen4_moe loader reads, per-expert projections fused into mlp.experts.gate_up_proj [E, 2I, H] and mlp.experts.down_proj [E, H, I],
// the n-gram shards renamed ngram_embedding_parts.<k>.weight, every float tensor widened to F32, config.json copied.
func qwen4RelayoutMicroCUDA(src, dst string) error {
	cfg, err := os.ReadFile(filepath.Join(src, "config.json"))
	if err != nil {
		return err
	}
	if err := os.WriteFile(filepath.Join(dst, "config.json"), cfg, 0o644); err != nil {
		return err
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
	experts := map[string]int{}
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
	hdrOut := map[string]any{}
	var body []byte
	for _, k := range slices.Sorted(maps.Keys(out)) {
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
