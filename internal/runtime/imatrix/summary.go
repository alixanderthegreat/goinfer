package imatrix

import "math"

// Summary describes one weight's importance profile, pooled over its matrices by row count.
type Summary struct {
	Name    string
	NPerRow int
	Rows    float64 // rows accumulated, over all matrices
	Mean    float64 // mean over columns of the per-column mean x²: the tensor's input energy per column
	Max     float64 // the largest per-column mean x²
	Top1    float64 // share of the total energy in the busiest 1% of columns (0.01 means none stand out)
}

// Profile returns the per-column mean x² pooled over e's matrices, weighted by each matrix's rows. It is nil when no
// matrix saw a row.
func (e *Entry) Profile() []float64 {
	var rows float64
	out := make([]float64, e.NPerRow)
	for m := 0; m < e.NMat; m++ {
		c := float64(e.Counts[m])
		if c <= 0 {
			continue
		}
		rows += c
		for j, v := range e.Sum2[m*e.NPerRow : (m+1)*e.NPerRow] {
			out[j] += float64(v)
		}
	}
	if rows == 0 {
		return nil
	}
	for j := range out {
		out[j] /= rows
	}
	return out
}

// Summarize returns e's summary. A weight that saw no rows has zero figures.
func (e *Entry) Summarize() Summary {
	s := Summary{Name: e.Name, NPerRow: e.NPerRow}
	for _, c := range e.Counts {
		s.Rows += float64(c)
	}
	p := e.Profile()
	if p == nil {
		return s
	}
	var total float64
	for _, v := range p {
		total += v
		s.Max = math.Max(s.Max, v)
	}
	s.Mean = total / float64(len(p))
	if total > 0 {
		k := max(1, len(p)/100)
		top := append([]float64(nil), p...)
		partialSortDesc(top, k)
		var t float64
		for _, v := range top[:k] {
			t += v
		}
		s.Top1 = t / total
	}
	return s
}

// Bins pools a per-column profile into n bins of equal width by their mean, for plotting; a profile shorter than n
// keeps one bin per column.
func Bins(p []float64, n int) []float64 {
	if n <= 0 || len(p) == 0 {
		return nil
	}
	if len(p) <= n {
		return append([]float64(nil), p...)
	}
	out := make([]float64, n)
	for i := range out {
		lo, hi := i*len(p)/n, (i+1)*len(p)/n
		var s float64
		for _, v := range p[lo:hi] {
			s += v
		}
		out[i] = s / float64(hi-lo)
	}
	return out
}

// Comparison is how one weight's profile differs between two importance matrices.
type Comparison struct {
	Name   string
	Cosine float64 // cosine similarity of the two per-column profiles: 1 means the same columns matter, in the same proportion
	Ratio  float64 // b's mean energy over a's
}

// Compare pairs the weights two files share and compares their profiles. Weights in only one file, or with no rows in
// either, are left out.
func Compare(a, b *File) []Comparison {
	var out []Comparison
	for _, ea := range a.Entries {
		eb := b.Lookup(ea.Name)
		if eb == nil || eb.NPerRow != ea.NPerRow {
			continue
		}
		pa, pb := ea.Profile(), eb.Profile()
		if pa == nil || pb == nil {
			continue
		}
		var dot, na, nb, sa, sb float64
		for j := range pa {
			dot += pa[j] * pb[j]
			na += pa[j] * pa[j]
			nb += pb[j] * pb[j]
			sa += pa[j]
			sb += pb[j]
		}
		c := Comparison{Name: ea.Name}
		if na > 0 && nb > 0 {
			c.Cosine = dot / math.Sqrt(na*nb)
		}
		if sa > 0 {
			c.Ratio = sb / sa
		}
		out = append(out, c)
	}
	return out
}

// partialSortDesc moves the k largest values of v to its front, in no particular order among themselves.
func partialSortDesc(v []float64, k int) {
	lo, hi := 0, len(v)-1
	for lo < hi {
		p := v[(lo+hi)/2]
		i, j := lo, hi
		for i <= j {
			for v[i] > p {
				i++
			}
			for v[j] < p {
				j--
			}
			if i <= j {
				v[i], v[j] = v[j], v[i]
				i++
				j--
			}
		}
		switch {
		case k-1 <= j:
			hi = j
		case k-1 >= i:
			lo = i
		default:
			return
		}
	}
}
