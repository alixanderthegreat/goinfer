//go:build pending

package embeddinggemma2

// The spec for #96: the encoder hands a whole batch to an accelerator that can run one, instead of one forward per
// input. These tests stay behind the pending tag until the encoder passes them; then the tag comes off.
//
// What they ask for:
//   - BatchAccelerator: an Accelerator that also runs ForwardBatch, one call for many inputs.
//   - EncodeBatchCounted, EncodeTasks and EncodeTasksTruncated tokenize every input first, then call ForwardBatch, in
//     as few calls as SetMaxBatchTokens allows, never Forward.
//   - The vectors and token counts are what the inputs give one at a time.
//   - An accelerator without ForwardBatch, and the CPU path, work as before.

import (
	"errors"
	"slices"
	"strings"
	"testing"
)

// batchFake runs the tiny model's CPU forward behind the Accelerator and BatchAccelerator methods, and counts the
// calls. The CUDA accelerator's own ForwardBatch is specified in backend/cuda/internal/eg2cuda.
type batchFake struct {
	m        *Model
	forwards int
	batches  [][]int // each ForwardBatch call's input lengths
	fail     error   // ForwardBatch returns it
	short    bool    // ForwardBatch returns one output too few
}

func (f *batchFake) Name() string { return "batch-fake" }
func (f *batchFake) Close() error { return nil }
func (f *batchFake) Forward(ids []int, keep bool) ([]float32, [][]float32, error) {
	f.forwards++
	return f.m.ForwardCPU(ids, keep)
}
func (f *batchFake) ForwardEmbeds(x []float32, T int, keep bool) ([]float32, [][]float32, error) {
	f.forwards++
	return f.m.ForwardEmbedsCPU(x, T, keep)
}
func (f *batchFake) ForwardBatch(ids [][]int) ([][]float32, error) {
	var lens []int
	for _, x := range ids {
		lens = append(lens, len(x))
	}
	f.batches = append(f.batches, lens)
	if f.fail != nil {
		return nil, f.fail
	}
	var out [][]float32
	for _, x := range ids {
		h, _, err := f.m.ForwardCPU(x, false)
		if err != nil {
			return nil, err
		}
		out = append(out, h)
	}
	if f.short {
		out = out[:len(out)-1]
	}
	return out, nil
}

var _ BatchAccelerator = (*batchFake)(nil)

// plainFake is an accelerator with no ForwardBatch.
type plainFake struct{ batchFake }

func (p *plainFake) ForwardBatch() {} // not the interface's signature: plainFake is not a BatchAccelerator

// batchEncoder is the tiny model behind the weightless tokenizer of truncate_test.go, with a query and a document
// prompt, so mixed-prompt inputs give different ids.
func batchEncoder(t *testing.T) *Encoder {
	t.Helper()
	m, _ := loadTiny(t)
	return &Encoder{m: m, tok: mergingTokenizer(t), prompts: map[string]string{"query": "q: ", "document": ": "}, bos: 2, eos: 1}
}

// Texts of different lengths, all of whose ids are inside the tiny model's 256-token vocabulary.
var batchTexts = []string{"Hi", "Hi Hi Hi Hi Hi", "H", "Hi Hi", "iH iH iH", "Hi Hi Hi", "i", "Hi Hi Hi Hi Hi Hi Hi"}

func batchQueries() []bool {
	q := make([]bool, len(batchTexts))
	for i := range q {
		q[i] = i%3 == 0
	}
	return q
}

// TestBatch_oneCall: EncodeBatchCounted over mixed lengths and mixed query/document inputs makes one ForwardBatch call
// and no Forward call, and gives each input the vector and the token count it gets alone on the CPU.
func TestBatch_oneCall(t *testing.T) {
	cpu := batchEncoder(t)
	e := batchEncoder(t)
	f := &batchFake{m: e.m}
	e.accel = f
	qs := batchQueries()
	vecs, counts, err := e.EncodeBatchCounted(batchTexts, qs, 0)
	if err != nil {
		t.Fatal(err)
	}
	if f.forwards != 0 || len(f.batches) != 1 || len(f.batches[0]) != len(batchTexts) {
		t.Fatalf("%d Forward calls and ForwardBatch calls of %v: want no Forward and one ForwardBatch of all %d inputs",
			f.forwards, f.batches, len(batchTexts))
	}
	if len(vecs) != len(batchTexts) || len(counts) != len(batchTexts) {
		t.Fatalf("%d vectors and %d counts for %d inputs", len(vecs), len(counts), len(batchTexts))
	}
	for i, text := range batchTexts {
		want, n, err := cpu.EmbedText(text, queryDoc(qs[i]))
		if err != nil {
			t.Fatal(err)
		}
		if counts[i] != n || f.batches[0][i] != n {
			t.Errorf("input %d: count %d, batched %d ids; alone it has %d", i, counts[i], f.batches[0][i], n)
		}
		if !slices.Equal(vecs[i], want) {
			t.Errorf("input %d (%q, query %v): the batched vector is not the one it gets alone", i, text, qs[i])
		}
	}
}

// TestBatch_tasks: EncodeTasks and EncodeTasksTruncated batch the same way, under one named prompt.
func TestBatch_tasks(t *testing.T) {
	cpu := batchEncoder(t)
	for _, truncated := range []bool{false, true} {
		e := batchEncoder(t)
		f := &batchFake{m: e.m}
		e.accel = f
		encode := e.EncodeTasks
		if truncated {
			encode = e.EncodeTasksTruncated
		}
		vecs, counts, err := encode(batchTexts, "query")
		if err != nil {
			t.Fatal(err)
		}
		if f.forwards != 0 || len(f.batches) != 1 {
			t.Fatalf("truncated %v: %d Forward calls, ForwardBatch calls %v", truncated, f.forwards, f.batches)
		}
		want, wantN, err := cpu.EncodeTasks(batchTexts, "query")
		if err != nil {
			t.Fatal(err)
		}
		for i := range batchTexts {
			if counts[i] != wantN[i] || !slices.Equal(vecs[i], want[i]) {
				t.Errorf("truncated %v, input %d: count %d (want %d), vector equal %v", truncated, i, counts[i], wantN[i],
					slices.Equal(vecs[i], want[i]))
			}
		}
	}
	// Truncation still cuts before the batch: a lowered limit cuts the long input, and its count is the cut length.
	e := batchEncoder(t)
	f := &batchFake{m: e.m}
	e.accel = f
	if err := e.SetMaxTokens(6); err != nil {
		t.Fatal(err)
	}
	_, counts, err := e.EncodeTasksTruncated(batchTexts, "query")
	if err != nil {
		t.Fatal(err)
	}
	for i, n := range counts {
		if n > 6 || f.batches[0][i] != n {
			t.Errorf("input %d: count %d, batched %d ids, with a limit of 6", i, n, f.batches[0][i])
		}
	}
}

// TestBatch_chunks: SetMaxBatchTokens bounds the ids in one ForwardBatch call; an input longer than the bound goes in
// a call of its own. Every input is sent exactly once, in order, and the results come back in input order.
func TestBatch_chunks(t *testing.T) {
	cpu := batchEncoder(t)
	e := batchEncoder(t)
	f := &batchFake{m: e.m}
	e.accel = f
	const bound = 12
	if err := e.SetMaxBatchTokens(bound); err != nil {
		t.Fatal(err)
	}
	qs := batchQueries()
	vecs, counts, err := e.EncodeBatchCounted(batchTexts, qs, 0)
	if err != nil {
		t.Fatal(err)
	}
	if len(f.batches) < 2 {
		t.Fatalf("ForwardBatch calls %v: want the inputs split under a bound of %d tokens", f.batches, bound)
	}
	var sent []int
	for _, b := range f.batches {
		sum := 0
		for _, n := range b {
			sum += n
		}
		if sum > bound && len(b) > 1 {
			t.Errorf("a call of %v: %d tokens, over the bound of %d", b, sum, bound)
		}
		sent = append(sent, b...)
	}
	if !slices.Equal(sent, counts) {
		t.Errorf("inputs sent as %v, counts %v: want each input once, in order", sent, counts)
	}
	for i, text := range batchTexts {
		want, _, _ := cpu.EmbedText(text, queryDoc(qs[i]))
		if !slices.Equal(vecs[i], want) {
			t.Errorf("input %d: chunked, the vector is not the one it gets alone", i)
		}
	}
}

// TestSetMaxBatchTokens: the bound takes any positive count.
func TestSetMaxBatchTokens(t *testing.T) {
	e := &Encoder{}
	for _, n := range []int{0, -1} {
		if err := e.SetMaxBatchTokens(n); err == nil {
			t.Errorf("SetMaxBatchTokens(%d) took it", n)
		}
	}
	if err := e.SetMaxBatchTokens(1); err != nil {
		t.Errorf("SetMaxBatchTokens(1): %v", err)
	}
}

// TestBatch_plainAccelerator: an accelerator without ForwardBatch gets one Forward per input, as before.
func TestBatch_plainAccelerator(t *testing.T) {
	cpu := batchEncoder(t)
	e := batchEncoder(t)
	p := &plainFake{batchFake{m: e.m}}
	e.accel = p
	qs := batchQueries()
	vecs, _, err := e.EncodeBatchCounted(batchTexts, qs, 0)
	if err != nil {
		t.Fatal(err)
	}
	if p.forwards != len(batchTexts) {
		t.Errorf("%d Forward calls for %d inputs", p.forwards, len(batchTexts))
	}
	for i, text := range batchTexts {
		want, _, _ := cpu.EmbedText(text, queryDoc(qs[i]))
		if !slices.Equal(vecs[i], want) {
			t.Errorf("input %d: not the vector it gets alone", i)
		}
	}
}

// TestBatch_cpu: with no accelerator the encoder gives what it gives today.
func TestBatch_cpu(t *testing.T) {
	e := batchEncoder(t)
	qs := batchQueries()
	vecs, counts, err := e.EncodeBatchCounted(batchTexts, qs, 0)
	if err != nil {
		t.Fatal(err)
	}
	for i, text := range batchTexts {
		want, n, _ := e.EmbedText(text, queryDoc(qs[i]))
		if counts[i] != n || !slices.Equal(vecs[i], want) {
			t.Errorf("input %d: count %d (want %d), vector equal %v", i, counts[i], n, slices.Equal(vecs[i], want))
		}
	}
}

// TestBatch_errors: an input over the token limit fails the request naming it, before anything runs; a ForwardBatch
// error comes back; an accelerator that returns the wrong number of outputs is an error, not a panic or a short result;
// no inputs is no call.
func TestBatch_errors(t *testing.T) {
	e := batchEncoder(t)
	f := &batchFake{m: e.m}
	e.accel = f
	if err := e.SetMaxTokens(6); err != nil {
		t.Fatal(err)
	}
	_, _, err := e.EncodeBatchCounted(batchTexts, nil, 0)
	if err == nil || !strings.Contains(err.Error(), "input 1") {
		t.Errorf("input 1 over a limit of 6: %v; want an error naming input 1", err)
	}
	if len(f.batches) != 0 || f.forwards != 0 {
		t.Errorf("ran %v batches and %d forwards before refusing", f.batches, f.forwards)
	}

	e = batchEncoder(t)
	boom := errors.New("device lost")
	f = &batchFake{m: e.m, fail: boom}
	e.accel = f
	if _, _, err := e.EncodeBatchCounted(batchTexts, nil, 0); !errors.Is(err, boom) {
		t.Errorf("ForwardBatch failing: %v; want its error wrapped", err)
	}

	e = batchEncoder(t)
	e.accel = &batchFake{m: e.m, short: true}
	if v, _, err := e.EncodeBatchCounted(batchTexts, nil, 0); err == nil {
		t.Errorf("ForwardBatch one output short: %d vectors, no error", len(v))
	}

	e = batchEncoder(t)
	f = &batchFake{m: e.m}
	e.accel = f
	v, n, err := e.EncodeBatchCounted(nil, nil, 0)
	if err != nil || len(v) != 0 || len(n) != 0 || len(f.batches) != 0 {
		t.Errorf("no inputs: %v %v %v, %d calls", v, n, err, len(f.batches))
	}
}
