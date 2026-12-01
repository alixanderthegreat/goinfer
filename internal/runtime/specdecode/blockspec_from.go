package specdecode

import (
	"fmt"
	"slices"

	"github.com/townsendmerino/goinfer/internal/runtime/sampling"
)

// PrefillDraft carries a drafter through a prompt prefill its caller runs pass by pass, for RunBlockSpecFrom after it: Arm before
// the first pass, Fuse after each, Disarm when the caller gives the resident up. A nil *PrefillDraft drafts nothing.
type PrefillDraft struct {
	Env  BlockSpecEnv // Host, RD and HiddenDim serve the prefill; the rest, the decode
	Taps []int
	// Held is the sequence the drafter's context holds, nil when it is not known to hold any; called once, by Arm, which changes it.
	Held func() []int
	// Synced reports whether the drafter's context held the rows before the prefill's first, so holds the whole prompt once fused.
	Synced        bool
	armed, failed bool
}

// Arm readies the drafter for a prefill of ids from row from: its context cut to from when it holds ids that far, else emptied, so
// it drafts from the prefill's rows alone, which costs acceptance, not output.
func (d *PrefillDraft) Arm(ids []int, from int) {
	if d == nil {
		return
	}
	held := d.Held()
	d.Synced = from == 0 || len(held) >= from && len(ids) >= from && slices.Equal(held[:from], ids[:from])
	if !d.Synced {
		from = 0
	}
	d.Env.RD.TruncateContext(from)
	d.armed = d.Env.Host.SetBatchedCapture(d.Taps) == nil
}

// Fuse moves a prefill pass's n captured rows into the drafter's context; a capture short of them ends the drafting.
func (d *PrefillDraft) Fuse(n int) {
	if !d.Ready() {
		return
	}
	capt := d.Env.Host.BatchedCapture()
	d.failed = len(capt) == 0 || slices.ContainsFunc(capt, func(c []float32) bool { return len(c) < n*d.Env.HiddenDim }) ||
		fuseCaptures(d.Env.Ctx, d.Env.RD, d.Env.HiddenDim, capt, n) != nil
}

// Disarm drops the taps.
func (d *PrefillDraft) Disarm() {
	if d != nil && d.armed {
		_ = d.Env.Host.SetBatchedCapture(nil)
		d.armed = false
	}
}

// Ready reports whether the drafter holds every row prefilled since Arm.
func (d *PrefillDraft) Ready() bool { return d != nil && d.armed && !d.failed }

// RunBlockSpecFrom is RunBlockSpec's round loop for a prompt its caller prefilled, the drafter's context holding the prompt's
// captured rows (PrefillDraft): last is the prompt's last row's logits, which the first token is taken from, by argmax or Sampler.
// out counts against MaxTokens from that first token, and a MaxTokens of 0 or less makes none. A greedy verify takes each row's
// argmax (Fold's recurrent-safe verify, else the host's), a sampled one Fold's logits, as runBlockSpecSampled does. A stopped
// acceptance guard narrows the rounds to one row, a decode through the verify. pos counts the rows in the KV:
// len(prompt)+len(out)-1 when out's last token is not in it yet, which FinishBlockSpecTrailing forwards.
func RunBlockSpecFrom(env BlockSpecEnv, prompt []int, last []float32) (out []int, rounds, pos int, completed bool, err error) {
	host, rd, fold := env.Host, env.RD, env.Fold
	lv, _ := fold.(LogitsVerifier)
	if env.Sampler != nil && lv == nil {
		return nil, 0, 0, false, fmt.Errorf("%w: a sampled verify needs the resident's recurrent-safe verify with logits", ErrUnsupported)
	}
	hs, _ := env.Sampler.(HistorySampler)
	needHist := hs != nil && hs.NeedsHistory()
	var hist []int
	if needHist {
		hist = slices.Clone(prompt)
	}
	pos = len(prompt)
	if env.MaxTokens <= 0 {
		return nil, 0, pos, true, nil
	}
	anchor := sampling.Argmax(last)
	if env.Sampler != nil {
		anchor = env.Sampler.DrawTarget(last, hist)
	}
	if env.EOS[anchor] {
		return nil, 0, pos, true, nil
	}
	out = []int{anchor}
	if needHist {
		hist = append(hist, anchor)
	}
	if env.Emit != nil && !env.Emit(out) {
		return out, 0, pos, false, nil
	}
	guard := guardFor(rd, env.GuardTrip)
	for len(out) < env.MaxTokens {
		w := BlockSpecRoundWidth(env.Width, env.MaxTokens, len(out), pos, env.CtxCap())
		if w < 1 {
			break
		}
		if guard.Stopped() {
			w = 1
		}
		var drafted []int
		if w > 1 {
			blockIn := make([][]float32, w)
			blockIn[0] = env.Embed(anchor)
			for i := 1; i < w; i++ {
				blockIn[i] = env.Embed(env.MaskID)
			}
			trunk, e := rd.DraftBlock(blockIn)
			if e != nil {
				return out, rounds, pos, false, e
			}
			if drafted, e = rd.DraftTokens(trunk[1:]); e != nil {
				return out, rounds, pos, false, e
			}
		}
		vin := make([][]float32, 0, 1+len(drafted))
		vin = append(vin, env.Embed(anchor))
		for _, id := range drafted {
			vin = append(vin, env.Embed(id))
		}
		var tgt []int
		var logits [][]float32
		var e error
		switch {
		case env.Sampler != nil:
			logits, e = lv.VerifyLastNLogits(vin, pos)
		case fold != nil:
			tgt, e = fold.VerifyLastNArgmax(vin, pos)
		default:
			tgt, e = host.PrefillLastNArgmax(vin, pos)
		}
		if e != nil {
			return out, rounds, pos, false, e
		}
		capt := host.BatchedCapture()
		rounds++

		var accepted, next int
		if env.Sampler != nil {
			accepted, _, next = verifyNgramPositions(drafted, logits, nil, true, needHist, env.Sampler, hist, nil, rounds, 0)
		} else {
			for i, d := range drafted {
				if tgt[i] != d {
					break
				}
				accepted = i + 1
			}
			next = tgt[accepted]
		}
		burst := append(slices.Clone(drafted[:accepted]), next)
		stop := false
		for i, id := range burst {
			if env.EOS[id] {
				burst, stop = burst[:i], true
				break
			}
		}
		rows := 1 + min(accepted, len(burst))
		if fold != nil {
			if e := fold.FoldVerified(rows); e != nil {
				return out, rounds, pos, false, e
			}
		}
		out = append(out, burst...)
		if needHist {
			hist = append(hist[:len(prompt)+len(out)-len(burst)], burst...)
		}
		if env.Emit != nil && len(burst) > 0 && !env.Emit(burst) {
			return out, rounds, pos, false, nil
		}
		pos += rows
		if e := fuseCaptures(env.Ctx, rd, env.HiddenDim, capt, rows); e != nil {
			return out, rounds, pos, false, e
		}
		if stop {
			break
		}
		anchor = next
		if env.OnRound != nil {
			env.OnRound(w, 1+accepted)
		}
		guard.Observe(1 + accepted)
	}
	return out, rounds, pos, true, nil
}
