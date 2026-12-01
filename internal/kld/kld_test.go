package kld

import (
	"bytes"
	"encoding/binary"
	"errors"
	"io"
	"math"
	"strings"
	"testing"
)

// fixture writes a base file of nChunk chunks of nCtx tokens over a vocabulary of nVocab, each scored row from logitsAt.
func fixture(t *testing.T, nCtx, nVocab, nChunk int, logitsAt func(c, i int) []float32) []byte {
	t.Helper()
	h := Header{NCtx: nCtx, NVocab: nVocab, NChunk: nChunk}
	toks := make([]int32, nChunk*nCtx)
	for i := range toks {
		toks[i] = int32((i*7 + 3) % nVocab)
	}
	var buf bytes.Buffer
	w, err := NewWriter(&buf, h, toks)
	if err != nil {
		t.Fatal(err)
	}
	for c := range nChunk {
		for i := range h.Scored() {
			if err := w.WriteRow(logitsAt(c, i)); err != nil {
				t.Fatal(err)
			}
		}
	}
	if err := w.Flush(); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

// TestFormat_llamaCppLayout: the bytes are llama.cpp's: magic, three int32s, the tokens, then per scored position a row
// of 2*((n_vocab+1)/2)+4 uint16s, two float32s first. An odd vocabulary pads the row to even.
func TestFormat_llamaCppLayout(t *testing.T) {
	const nCtx, nVocab, nChunk = 8, 5, 2
	raw := fixture(t, nCtx, nVocab, nChunk, func(c, i int) []float32 { return []float32{0, 1, 2, 3, float32(c + i)} })
	h := Header{nCtx, nVocab, nChunk}
	if h.First() != 4 || h.Scored() != 3 || h.RowLen() != 10 {
		t.Fatalf("first %d scored %d rowlen %d; want 4, 3, 10", h.First(), h.Scored(), h.RowLen())
	}
	want := 8 + 12 + 4*nChunk*nCtx + 2*nChunk*h.Scored()*h.RowLen()
	if len(raw) != want {
		t.Fatalf("%d bytes, want %d", len(raw), want)
	}
	if string(raw[:8]) != "_logits_" {
		t.Errorf("magic %q", raw[:8])
	}
	for i, v := range []int32{nCtx, nVocab, nChunk} {
		if got := int32(binary.LittleEndian.Uint32(raw[8+4*i:])); got != v {
			t.Errorf("header int %d = %d, want %d", i, got, v)
		}
	}
	row0 := raw[8+12+4*nChunk*nCtx:]
	if pad := binary.LittleEndian.Uint16(row0[2*(4+nVocab):]); pad != 0 {
		t.Errorf("padding slot holds %d, want 0", pad)
	}
}

// TestEncodeRow_llamaCppRules: log-probabilities over [max-16, max], 65535 steps, anything lower stored as 0; a flat row
// has scale 0 and all zeros; rounding is to nearest, half to even.
func TestEncodeRow_llamaCppRules(t *testing.T) {
	logits := []float32{0, -1, -20, 2}
	h := Header{NVocab: len(logits)}
	dst := make([]uint16, h.RowLen())
	EncodeRow(logits, dst)
	row := Row{dst, len(logits)}
	scale, minLP := row.Scale(), row.MinLogProb()
	if want := float32(16) / 65535; scale != want {
		t.Errorf("scale %g, want 16/65535", scale)
	}
	lse := 2 + math.Log(1+math.Exp(-2)+math.Exp(-3)+math.Exp(-22))
	for i, l := range logits {
		exact := float64(l) - lse
		got := float64(row.LogProb(i))
		if l == -20 {
			if dst[4+i] != 0 || math.Abs(got-float64(minLP)) > 0 {
				t.Errorf("a logit 22 below the top is stored as %d, want 0 (the floor)", dst[4+i])
			}
			continue
		}
		if math.Abs(got-exact) > float64(scale)/2+1e-6 {
			t.Errorf("token %d: log-prob %g, want %g within half a step", i, got, exact)
		}
	}
	if dst[4+3] != 65535 {
		t.Errorf("the top token is stored as %d, want 65535", dst[4+3])
	}

	flat := []float32{1, 1, 1}
	d := make([]uint16, Header{NVocab: 3}.RowLen())
	EncodeRow(flat, d)
	if r := (Row{d, 3}); r.Scale() != 0 || d[4] != 0 || d[5] != 0 || d[6] != 0 {
		t.Errorf("flat row: scale %g, q %v", r.Scale(), d[4:])
	}
	if math.Abs(float64((Row{d, 3}).MinLogProb())+math.Log(3)) > 1e-6 {
		t.Errorf("flat row min log-prob %g, want -ln 3", (Row{d, 3}).MinLogProb())
	}

	for f, want := range map[float32]int32{2.5: 2, 3.5: 4, 2.4: 2, 2.6: 3, 0: 0, 65534.5: 65534} {
		if got := nearestInt(f); got != want {
			t.Errorf("nearestInt(%g) = %d, want %d", f, got, want)
		}
	}
}

// TestReader_roundTrip: what the writer wrote, the reader gives back chunk by chunk, then io.EOF.
func TestReader_roundTrip(t *testing.T) {
	const nCtx, nVocab, nChunk = 10, 7, 3
	logitsAt := func(c, i int) []float32 {
		l := make([]float32, nVocab)
		for v := range l {
			l[v] = float32(math.Sin(float64(c*31+i*7+v))) * 3
		}
		return l
	}
	r, err := NewReader(bytes.NewReader(fixture(t, nCtx, nVocab, nChunk, logitsAt)))
	if err != nil {
		t.Fatal(err)
	}
	if r.Header != (Header{nCtx, nVocab, nChunk}) || len(r.Tokens) != nCtx*nChunk || r.ChunkTokens(1)[0] != r.Tokens[nCtx] {
		t.Fatalf("header %+v, %d tokens", r.Header, len(r.Tokens))
	}
	for want := range nChunk {
		rows := 0
		c, err := r.Chunk(func(i int, row Row) error {
			var sum float64
			for v := range nVocab {
				sum += math.Exp(float64(row.LogProb(v)))
			}
			if math.Abs(sum-1) > 1e-3 || i != rows {
				t.Errorf("chunk %d row %d: probabilities sum to %g", want, i, sum)
			}
			rows++
			return nil
		})
		if err != nil || c != want || rows != r.Scored() {
			t.Fatalf("chunk %d: got chunk %d, %d rows, %v", want, c, rows, err)
		}
	}
	if _, err := r.Chunk(func(int, Row) error { return nil }); err != io.EOF {
		t.Errorf("after the last chunk: %v, want io.EOF", err)
	}
}

func TestReader_refusesBadFiles(t *testing.T) {
	good := fixture(t, 8, 5, 1, func(c, i int) []float32 { return []float32{0, 1, 2, 3, 4} })
	for name, raw := range map[string][]byte{
		"bad magic":        append([]byte("_logitz_"), good[8:]...),
		"short header":     good[:14],
		"tokens cut":       good[:8+12+8],
		"token past vocab": func() []byte { b := bytes.Clone(good); binary.LittleEndian.PutUint32(b[20:], 99); return b }(),
	} {
		if _, err := NewReader(bytes.NewReader(raw)); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
	r, err := NewReader(bytes.NewReader(good[:len(good)-3]))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := r.Chunk(func(int, Row) error { return nil }); !errors.Is(err, io.ErrUnexpectedEOF) {
		t.Errorf("a cut row: %v, want io.ErrUnexpectedEOF", err)
	}
}

// row encodes logits into a Row, as a base file would hold them.
func row(logits []float32) Row {
	d := make([]uint16, Header{NVocab: len(logits)}.RowLen())
	EncodeRow(logits, d)
	return Row{d, len(logits)}
}

// TestStats_sameModelIsNearZero: scoring the base's own logits gives KL at the 16-bit storage's noise, the same top
// token everywhere, and PPL(Q) = PPL(base) to that noise.
func TestStats_sameModelIsNearZero(t *testing.T) {
	var s Stats
	for i := range 50 {
		l := make([]float32, 64)
		for v := range l {
			l[v] = float32(math.Cos(float64(i*13+v*v))) * 5
		}
		l[(i*11)%64] = 8 // a clear top (the rest lie in ±5): within one 16-bit step a near-tie stores as a tie, and the stored side takes the lower index
		s.Add(l, row(l), (i*5)%64)
	}
	r := s.Report()
	if r.KLD < -1e-5 || r.KLD > 1e-5 || r.SameTop != 1 || math.Abs(r.PPLRatio-1) > 1e-3 || r.N != 50 {
		t.Errorf("KLD %g, same top %g, PPL ratio %g, n %d; want ~0, 1, ~1, 50", r.KLD, r.SameTop, r.PPLRatio, r.N)
	}
}

// TestStats_knownKL: against a two-token-wide shift the KL is computed exactly in float64; the accumulator agrees to the
// storage's resolution, and the same-top count follows the argmax of each side (ties to the lowest index, as llama.cpp).
func TestStats_knownKL(t *testing.T) {
	base := []float32{2, 1, 0, -1}
	cand := []float32{1, 2, 0, -1}
	var s Stats
	s.Add(cand, row(base), 0)
	lse := func(l []float32) float64 {
		var z float64
		for _, v := range l {
			z += math.Exp(float64(v))
		}
		return math.Log(z)
	}
	lb, lc := lse(base), lse(cand)
	var want float64
	for i := range base {
		pb := float64(base[i]) - lb
		want += math.Exp(pb) * (pb - (float64(cand[i]) - lc))
	}
	r := s.Report()
	if math.Abs(r.KLD-want) > 1e-3 {
		t.Errorf("KLD %g, want %g", r.KLD, want)
	}
	if r.SameTop != 0 {
		t.Errorf("same top %g: base's top is token 0, the candidate's token 1", r.SameTop)
	}
	if nll := float64(cand[0]) - lc; math.Abs(math.Log(r.PPL)+nll) > 1e-5 {
		t.Errorf("PPL %g, want exp(%g)", r.PPL, -nll)
	}

	var tie Stats
	tie.Add([]float32{3, 3, 0}, row([]float32{3, 3, 0}), 1)
	if tie.Report().SameTop != 1 {
		t.Error("a tie at the top on both sides counts as the same top (lowest index on each)")
	}
}

// TestReport_llamaCppFormulas: no uncertainty for 10 positions or fewer; the percentile interpolates between neighbours.
func TestReport_llamaCppFormulas(t *testing.T) {
	if _, u := meanUnc(10, 30, 10); u != 0 {
		t.Errorf("uncertainty at n=10: %g, want 0", u)
	}
	if m, u := meanUnc(11, 13, 11); m != 1 || math.Abs(u-math.Sqrt((13.0/11-1)/10)) > 1e-12 {
		t.Errorf("meanUnc(11, 13, 11) = %g, %g", m, u)
	}
	v := []float32{0, 10, 20, 30, 40}
	for f, want := range map[float32]float64{0: 0, 1: 40, 0.5: 20, 0.9: 36, 0.125: 5} {
		if got := percentile(v, f); math.Abs(got-want) > 1e-5 {
			t.Errorf("percentile(%g) = %g, want %g", f, got, want)
		}
	}
	if median([]float32{1, 2, 3, 4}) != 2.5 || median([]float32{1, 5, 9}) != 5 {
		t.Error("median")
	}
}

// TestReport_writesLlamaCppLines: the summary prints the lines llama-perplexity prints, so the two diff line by line.
func TestReport_writesLlamaCppLines(t *testing.T) {
	var s Stats
	for i := range 20 {
		b := []float32{float32(i % 3), 1, 0, -1}
		c := []float32{1, float32(i % 2), 0, -1}
		s.Add(c, row(b), i%4)
	}
	var out strings.Builder
	if err := s.Report().Write(&out); err != nil {
		t.Fatal(err)
	}
	for _, line := range []string{"Mean PPL(Q)                   : ", "Mean    KLD: ", "99.9%   KLD: ", " 0.1%   KLD: ",
		"Median  KLD: ", "Minimum KLD: ", "Mean    Δp: ", "75.0%   Δp: ", "RMS Δp    : ", "Same top p: "} {
		if !strings.Contains(out.String(), "\n"+line) && !strings.HasPrefix(out.String(), line) {
			t.Errorf("no line starting %q in\n%s", line, out.String())
		}
	}
}
