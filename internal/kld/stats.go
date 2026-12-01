package kld

import (
	"fmt"
	"io"
	"math"
	"slices"
	"strings"
)

// Stats accumulates llama.cpp's --kl-divergence statistics over scored positions (perplexity.cpp's
// kl_divergence_result, with the same float32/float64 split, so the numbers agree with llama.cpp's to its printing).
type Stats struct {
	sumNLL, sumNLL2, sumNLLBase, sumNLLBase2, sumNLLNLLBase float64
	sumKLD, sumKLD2                                         float64
	sumPDiff, sumPDiff2, sumPDiff4                          float64
	maxPDiff                                                float32
	sameTop, count                                          int
	klds, pDiffs                                            []float32
}

// Add scores one position: the model's logits (n_vocab) against the base row, for the token that came next.
func (s *Stats) Add(logits []float32, base Row, tok int) {
	maxL, imax := logits[0], 0
	for i, v := range logits[1:] {
		if v > maxL {
			maxL, imax = v, i+1
		}
	}
	var sumExp float64
	for _, v := range logits {
		sumExp += float64(expf(v - maxL))
	}
	logSumExp := float32(math.Log(sumExp))
	scale, minLP := base.Scale(), base.MinLogProb()

	nll := maxL + logSumExp - logits[tok]
	s.sumNLL += float64(nll)
	s.sumNLL2 += float64(nll) * float64(nll)
	nllBase := -(scale*float32(base.raw[4+tok]) + minLP)
	s.sumNLLBase += float64(nllBase)
	s.sumNLLBase2 += float64(nllBase) * float64(nllBase)
	s.sumNLLNLLBase += float64(nll) * float64(nllBase)

	maxL += logSumExp
	var sum float64
	imaxBase, pMax := -1, float32(0)
	for i := range logits {
		pLogBase := scale*float32(base.raw[4+i]) + minLP
		if i == 0 || pLogBase > pMax {
			pMax, imaxBase = pLogBase, i
		}
		if pLogBase > -16 {
			sum += float64(expf(pLogBase)) * float64(pLogBase-logits[i]+maxL)
		}
	}
	s.sumKLD += sum
	s.sumKLD2 += sum * sum
	s.count++
	if imax == imaxBase {
		s.sameTop++
	}
	s.klds = append(s.klds, float32(sum))

	pDiff := expf(-nll) - expf(-nllBase)
	s.pDiffs = append(s.pDiffs, pDiff)
	s.sumPDiff += float64(pDiff)
	d2 := float64(pDiff) * float64(pDiff)
	s.sumPDiff2 += d2
	s.sumPDiff4 += d2 * d2
	s.maxPDiff = max(s.maxPDiff, float32(math.Abs(float64(pDiff))))
}

// Count is the number of positions scored.
func (s *Stats) Count() int { return s.count }

// meanUnc is llama.cpp's mean_and_uncertainty: no uncertainty for 10 positions or fewer.
func meanUnc(sum, sum2 float64, n int) (float64, float64) {
	if n < 1 {
		return 0, 0
	}
	f := sum / float64(n)
	df := sum2/float64(n) - f*f
	if df > 0 && n > 10 {
		return f, math.Sqrt(df / float64(n-1))
	}
	return f, 0
}

func covariance(a, b, ab float64, n int) float64 {
	if n < 10 {
		return 0
	}
	return (ab/float64(n) - (a/float64(n))*(b/float64(n))) / float64(n-1)
}

// Report is what llama-perplexity --kl-divergence prints at the end, as numbers.
type Report struct {
	N                                int
	PPL, PPLUnc, PPLBase, PPLBaseUnc float64
	LogPPLCor                        float64
	LogPPLRatio, LogPPLRatioUnc      float64
	PPLRatio, PPLRatioUnc            float64
	PPLDiff, PPLDiffUnc              float64
	KLD, KLDUnc, KLDMedian           float64
	KLDPct                           map[string]float64 // "max", "99.9", "99.0", "95.0", "90.0", "10.0", "5.0", "1.0", "0.1", "min"
	PDiff, PDiffUnc, PDiffMedian     float64
	PDiffPct                         map[string]float64 // as KLDPct, plus "75.0" and "25.0"
	PDiffRMS, PDiffRMSUnc            float64
	SameTop, SameTopUnc              float64
}

// percentile is llama.cpp's: linear between the two nearest sorted values.
func percentile(v []float32, f float32) float64 {
	if f <= 0 {
		return float64(v[0])
	}
	if f >= 1 {
		return float64(v[len(v)-1])
	}
	p := f * float32(len(v)-1)
	ip := int(p)
	p -= float32(ip)
	return float64((1-p)*v[ip] + p*v[min(ip+1, len(v)-1)])
}

func median(v []float32) float64 {
	n := len(v)
	if n%2 == 0 {
		return float64(0.5 * (v[n/2] + v[n/2-1]))
	}
	return float64(v[n/2])
}

var pctKeys = []struct {
	key string
	f   float32
}{{"99.9", 0.999}, {"99.0", 0.990}, {"95.0", 0.950}, {"90.0", 0.900}, {"75.0", 0.750}, {"25.0", 0.250}, {"10.0", 0.100}, {"5.0", 0.050}, {"1.0", 0.010}, {"0.1", 0.001}}

// Report computes the summary. It needs at least one scored position.
func (s *Stats) Report() Report {
	r := Report{N: s.count}
	if s.count == 0 {
		return r
	}
	lp, lpu := meanUnc(s.sumNLL, s.sumNLL2, s.count)
	lb, lbu := meanUnc(s.sumNLLBase, s.sumNLLBase2, s.count)
	r.PPL, r.PPLBase = math.Exp(lp), math.Exp(lb)
	r.PPLUnc, r.PPLBaseUnc = r.PPL*lpu, r.PPLBase*lbu
	cov := covariance(s.sumNLL, s.sumNLLBase, s.sumNLLNLLBase, s.count)
	r.LogPPLCor = cov / (lpu * lbu) // NaN at no uncertainty, as llama.cpp prints it
	r.LogPPLRatio = lp - lb
	r.LogPPLRatioUnc = math.Sqrt(lpu*lpu + lbu*lbu - 2*cov)
	r.PPLRatio = math.Exp(r.LogPPLRatio)
	r.PPLRatioUnc = r.PPLRatio * r.LogPPLRatioUnc
	pplCov := r.PPL * r.PPLBase * cov
	r.PPLDiff = r.PPL - r.PPLBase
	r.PPLDiffUnc = math.Sqrt(r.PPLUnc*r.PPLUnc + r.PPLBaseUnc*r.PPLBaseUnc - 2*pplCov)

	r.KLD, r.KLDUnc = meanUnc(s.sumKLD, s.sumKLD2, s.count)
	k := slices.Clone(s.klds)
	slices.Sort(k)
	r.KLDMedian = median(k)
	r.KLDPct = map[string]float64{"max": float64(k[len(k)-1]), "min": float64(k[0])}
	for _, p := range pctKeys {
		if p.key != "75.0" && p.key != "25.0" {
			r.KLDPct[p.key] = percentile(k, p.f)
		}
	}

	r.PDiff, r.PDiffUnc = meanUnc(s.sumPDiff, s.sumPDiff2, s.count)
	d := slices.Clone(s.pDiffs)
	slices.Sort(d)
	r.PDiffMedian = median(d)
	r.PDiffPct = map[string]float64{"max": float64(d[len(d)-1]), "min": float64(d[0])}
	for _, p := range pctKeys {
		r.PDiffPct[p.key] = percentile(d, p.f)
	}
	mse, mseUnc := meanUnc(s.sumPDiff2, s.sumPDiff4, s.count)
	r.PDiffRMS = math.Sqrt(mse)
	r.PDiffRMSUnc = 0.5 / r.PDiffRMS * mseUnc
	r.SameTop = float64(s.sameTop) / float64(s.count)
	r.SameTopUnc = math.Sqrt(r.SameTop * (1 - r.SameTop) / float64(s.count-1))
	return r
}

// Write prints the report in llama-perplexity's layout and number formats, so the two tools' outputs diff line by line.
func (r Report) Write(w io.Writer) error {
	b := &strings.Builder{}
	f := func(format string, a ...any) { fmt.Fprintf(b, format, a...) }
	f("====== Perplexity statistics ======\n")
	f("Mean PPL(Q)                   : %10.6f ± %10.6f\n", r.PPL, r.PPLUnc)
	f("Mean PPL(base)                : %10.6f ± %10.6f\n", r.PPLBase, r.PPLBaseUnc)
	f("Cor(ln(PPL(Q)), ln(PPL(base))): %6.2f%%\n", 100*r.LogPPLCor)
	f("Mean ln(PPL(Q)/PPL(base))     : %10.6f ± %10.6f\n", r.LogPPLRatio, r.LogPPLRatioUnc)
	f("Mean PPL(Q)/PPL(base)         : %10.6f ± %10.6f\n", r.PPLRatio, r.PPLRatioUnc)
	f("Mean PPL(Q)-PPL(base)         : %10.6f ± %10.6f\n", r.PPLDiff, r.PPLDiffUnc)
	f("\n====== KL divergence statistics ======\n")
	f("Mean    KLD: %10.6f ± %10.6f\n", r.KLD, r.KLDUnc)
	f("Maximum KLD: %10.6f\n", r.KLDPct["max"])
	for _, k := range []string{"99.9", "99.0", "95.0", "90.0"} {
		f("%4s%%   KLD: %10.6f\n", k, r.KLDPct[k])
	}
	f("Median  KLD: %10.6f\n", r.KLDMedian)
	for _, k := range []string{"10.0", "5.0", "1.0", "0.1"} {
		f("%4s%%   KLD: %10.6f\n", k, r.KLDPct[k])
	}
	f("Minimum KLD: %10.6f\n", r.KLDPct["min"])
	f("\n====== Token probability statistics ======\n")
	f("Mean    Δp: %6.3f ± %5.3f %%\n", 100*r.PDiff, 100*r.PDiffUnc)
	f("Maximum Δp: %6.3f%%\n", 100*r.PDiffPct["max"])
	for _, k := range []string{"99.9", "99.0", "95.0", "90.0", "75.0"} {
		f("%4s%%   Δp: %6.3f%%\n", k, 100*r.PDiffPct[k])
	}
	f("Median  Δp: %6.3f%%\n", 100*r.PDiffMedian)
	for _, k := range []string{"25.0", "10.0", "5.0", "1.0", "0.1"} {
		f("%4s%%   Δp: %6.3f%%\n", k, 100*r.PDiffPct[k])
	}
	f("Minimum Δp: %6.3f%%\n", 100*r.PDiffPct["min"])
	f("RMS Δp    : %6.3f ± %5.3f %%\n", 100*r.PDiffRMS, 100*r.PDiffRMSUnc)
	f("Same top p: %6.3f ± %5.3f %%\n", 100*r.SameTop, 100*r.SameTopUnc)
	_, err := io.WriteString(w, b.String())
	return err
}
