package qwen4

import (
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/program"
)

// TestNgramIDs_restartsAfterEOS holds the n-gram hash to its definition: order n XORs the token and the n-1 before it,
// each times its multiplier, a token before an EOS (or before the start) reads as the EOS, and each head takes its own
// prime modulus and offset.
func TestNgramIDs_restartsAfterEOS(t *testing.T) {
	const eos = 9
	p := &program.NgramParams{EOS: eos, Order: 3, PerOrder: 2, Multipliers: []int64{3, 5, 7},
		Sizes: []int{11, 13, 17, 19}, Offsets: []int{0, 11, 24, 41}}
	want := func(back ...int) []int {
		var ids []int
		for n := 2; n <= 3; n++ {
			mixed := int64(back[0]) * 3
			for k := 1; k < n; k++ {
				mixed ^= int64(back[k]) * p.Multipliers[k]
			}
			for range 2 {
				h := len(ids)
				ids = append(ids, int(mixed%int64(p.Sizes[h]))+p.Offsets[h])
			}
		}
		return ids
	}
	for _, c := range []struct {
		name string
		ctx  []int
		tok  int
		back []int
	}{
		{"first token", nil, 4, []int{4, eos, eos}},
		{"second token", []int{4}, 6, []int{6, 4, eos}},
		{"full context", []int{4, 6}, 2, []int{2, 6, 4}},
		{"just after an EOS", []int{4, eos}, 2, []int{2, eos, eos}},
		{"two after an EOS", []int{eos, 5}, 2, []int{2, 5, eos}},
	} {
		got := make([]int, 4)
		NgramIDs(p, c.ctx, c.tok, got)
		if w := want(c.back...); !slices.Equal(got, w) {
			t.Errorf("%s: ids %v, want %v (the token and those before it read as %v)", c.name, got, w, c.back)
		}
	}
}

// TestTopBlocks keeps every block at or under the budget, otherwise the k highest ascending, equal scores taking the
// lower block first.
func TestTopBlocks(t *testing.T) {
	for _, c := range []struct {
		scores []float32
		k      int
		want   []int
	}{
		{nil, 3, []int{}},
		{[]float32{0.1, 0.5}, 3, []int{0, 1}},
		{[]float32{0.1, 0.5, 0.3, 0.9}, 2, []int{1, 3}},
		{[]float32{0, 0.7, 0, 0}, 3, []int{0, 1, 2}},
	} {
		if got := TopBlocks(c.scores, c.k); !slices.Equal(got, c.want) {
			t.Errorf("TopBlocks(%v, %d) = %v, want %v", c.scores, c.k, got, c.want)
		}
	}
}

// TestSelectionPositions lists the chosen blocks' positions, then the unfinished block's up to the query.
func TestSelectionPositions(t *testing.T) {
	s := Selection{Blocks: []int{0, 2}, Tail: 12}
	if got, want := s.Positions(4, 13), []int{0, 1, 2, 3, 8, 9, 10, 11, 12, 13}; !slices.Equal(got, want) {
		t.Errorf("Positions = %v, want %v", got, want)
	}
	s = Selection{Blocks: []int{1}, Tail: 8}
	if got, want := s.Positions(4, 7), []int{4, 5, 6, 7}; !slices.Equal(got, want) {
		t.Errorf("Positions after a block completes = %v, want %v", got, want)
	}
}

// TestNgramWindow_dilatedTaps holds the ring to the dilated conv's reads: tap j sees the input (K-1-j)·dil positions back.
func TestNgramWindow_dilatedTaps(t *testing.T) {
	p := &program.NgramParams{ConvK: 3, Dil: 2, Order: 3}
	var st NgramState
	st.push(p, 0, 1)
	for pos := range 7 {
		if pos > 0 {
			st.push(p, 0, 1)
		}
		for j := range p.ConvK - 1 {
			back := (p.ConvK - 1 - j) * p.Dil
			want := float32(pos - back + 1) // position q's input is q+1, so a zero is the empty window
			if pos-back < 0 {
				want = 0
			}
			if got := st.win[st.row(j*p.Dil)]; got != want {
				t.Errorf("position %d tap %d: read %v, want the input %d back (%v)", pos, j, got, back, want)
			}
		}
		st.slide([]float32{float32(pos + 1)})
	}
}
