package specdecode

import (
	"context"
	"errors"
	"fmt"
	"slices"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/decoder/resident"
	"github.com/townsendmerino/goinfer/internal/runtime/program"
)

// ErrUnsupported is returned when the backend cannot host a block drafter.
var ErrUnsupported = errors.New("decoder: backend does not support block-drafting speculation")

// ErrResidentBusy is returned when another generation already holds the model's single shared resident KV.
var ErrResidentBusy = errors.New("decoder: resident KV is busy with another generation")

// RecurrentSpecMaxRows is the widest verify a RecurrentSpecAvailable arena is sized for.
const RecurrentSpecMaxRows = 16

// BlockSpecFuseRows is the most rows one FuseContext call takes.
const BlockSpecFuseRows = 512

// DefaultVerifyWidth is the default verify width for block-drafting speculation.
const DefaultVerifyWidth = 8

// BreakEvenTokensPerRound is the acceptance below which the guard disables block drafting.
const BreakEvenTokensPerRound = 2.5

// GuardWindow is how many rounds to observe before judging block-drafting acceptance.
const GuardWindow = 6

// RecurrentArenaBytes is the device memory a RecurrentSpecAvailable resident keeps for verify passes of up to rows rows.
func RecurrentArenaBytes(a *darch.Architecture, rows int) int64 {
	if a == nil || a.Qwen35 == nil || rows < 1 || a.SlidingWindow > 0 || a.Qwen35.KeyHeadDim > 128 || a.Qwen35.ValueHeadDim > 128 {
		return 0
	}
	nDN := 0
	if a.Qwen4 != nil {
		return qwen4ArenaBytes(a, rows)
	}
	for l := range a.NumLayers {
		for _, o := range a.LayerOps(l, false) {
			switch {
			case o.Kind == program.OpDeltaNet:
				nDN++
			case o.Kind.Recurrent():
				return 0
			}
		}
	}
	if nDN == 0 {
		return 0
	}
	g := a.Qwen35
	keyDim, valueDim := g.NumKeyHeads*g.KeyHeadDim, g.NumValueHeads*g.ValueHeadDim
	convDim := 2*keyDim + valueDim
	floats := 2*int64(nDN)*int64(rows)*int64(2*convDim+2*keyDim+2*g.NumValueHeads) + int64(rows)*int64(valueDim)
	const align = 2 << 20
	return (floats*4 + align - 1) / align * align
}

// qwen4ArenaBytes is RecurrentArenaBytes for a Qwen4-MoE model, whose layers are one recurrent operation each: the DeltaNet layers'
// rows as on Qwen3.5, and per bank each n-gram block's normed rows (streams·hidden) and each QSA layer's indexer keys (indexer head
// dim), the arena the CUDA resident allocates (backend/cuda recurrent_spec.go).
func qwen4ArenaBytes(a *darch.Architecture, rows int) int64 {
	g, q := a.Qwen35, a.Qwen4
	nDN, nPLE := 0, 0
	for l := range a.NumLayers {
		if a.IsLinearLayer(l) {
			nDN++
		}
		if q.PLEIndexOf(l) >= 0 {
			nPLE++
		}
	}
	if nDN == 0 {
		return 0
	}
	nQSA := a.NumLayers - nDN
	keyDim, valueDim := g.NumKeyHeads*g.KeyHeadDim, g.NumValueHeads*g.ValueHeadDim
	convDim := 2*keyDim + valueDim
	r := int64(rows)
	floats := 2*int64(nDN)*r*int64(2*convDim+2*keyDim+2*g.NumValueHeads) + r*int64(valueDim) +
		2*int64(nPLE)*r*int64(q.HCCount*a.HiddenDim) + 2*int64(nQSA)*r*int64(q.IndexerHeadDim)
	const align = 2 << 20
	return (floats*4 + align - 1) / align * align
}

// BlockSpecRoundWidth clamps a round's verify width to what is left of both budgets.
func BlockSpecRoundWidth(width, maxTokens, emitted, pos, ctxCap int) int {
	if maxTokens > 0 {
		if left := maxTokens - emitted; left < width {
			width = left
		}
	}
	if ctxCap > 0 && pos+width > ctxCap {
		width = ctxCap - pos
	}
	return width
}

// BreakEvenDrafter is a block drafter that names its own break-even: the tokens per round below which drafting with it costs
// more than it saves. A drafter that does not say is held to BreakEvenTokensPerRound.
type BreakEvenDrafter interface {
	BreakEvenTokensPerRound() float64
}

// AcceptanceGuard disables a block drafter that is not paying for itself, per generation.
type AcceptanceGuard struct {
	rounds    int
	tokens    int
	stopped   bool
	trip      bool
	breakEven float64
}

// NewAcceptanceGuard constructs an AcceptanceGuard (tripForTest forces tripping at GuardWindow).
func NewAcceptanceGuard(tripForTest bool) AcceptanceGuard {
	return AcceptanceGuard{trip: tripForTest, breakEven: BreakEvenTokensPerRound}
}

// guardFor is NewAcceptanceGuard at rd's own break-even, when it names one.
func guardFor(rd resident.BlockDrafter, tripForTest bool) AcceptanceGuard {
	g := NewAcceptanceGuard(tripForTest)
	if b, ok := rd.(BreakEvenDrafter); ok {
		g.breakEven = b.BreakEvenTokensPerRound()
	}
	return g
}

// Stopped reports whether the guard has tripped and fallen back to plain decode.
func (g *AcceptanceGuard) Stopped() bool { return g.stopped }

// Observe records a round and reports whether block drafting should continue.
func (g *AcceptanceGuard) Observe(committed int) bool {
	if g.stopped {
		return false
	}
	g.rounds++
	g.tokens += committed
	if g.rounds >= GuardWindow {
		if g.trip || float64(g.tokens)/float64(g.rounds) < g.breakEven {
			g.stopped = true
			return false
		}
	}
	return true
}

// BlockSpecEnv carries the narrow host operations RunBlockSpec needs to drive a block-drafting generation loop.
type BlockSpecEnv struct {
	// Ctx is the request's: once it ends, the prompt's seed stops between its passes and between the batches it fuses into the
	// drafter (nil: it runs to the end).
	Ctx           context.Context
	Host          resident.DrafterHost
	RD            resident.BlockDrafter
	Fold          resident.RuntimeSubsystem // nil when not recurrent
	HiddenDim     int
	MaskID        int
	Width         int
	MaxTokens     int
	ReuseFrom     int
	EOS           map[int]bool
	GuardTrip     bool
	Embed         func(id int) []float32
	SeedAnchor    func(embs [][]float32, pos int) (int, error)
	CanFastGreedy bool
	FastGreedy    func(emb []float32, pos int) (int, error)
	CtxCap        func() int
	OnRound       func(width, committed int)
	Emit          func([]int) bool

	// Sampler, when set, verifies by sampling rather than argmax (runBlockSpecSampled): a draft is accepted with the probability the
	// sampler gives it, and a rejected one is resampled from what remains, as the n-gram loop verifies (verifyNgramPositions), so
	// the output follows the sampler's distribution exactly. It needs Fold to return logits (LogitsVerifier). A sampler that reads
	// the sequence so far says so (HistorySampler).
	Sampler NgramSampler
	// Cuts, in ascending order past ReuseFrom, split the prompt's prefill: the rows before each Q run as a pass of their own and At(Q)
	// keeps the state there (residency.Host.AcquireSpec), before the rest is seeded.
	Cuts []Cut
}

// Cut is a prefill mark (residency.SpecCut is the same type).
type Cut = struct {
	Q  int
	At func(pos int)
}

// StopSet is the set of ids that end a block-drafting generation: the model's end-of-generation ids and the request's stop ids.
func StopSet(eosIDs, stopIDs []int) map[int]bool {
	eos := make(map[int]bool, len(eosIDs)+len(stopIDs))
	for _, e := range slices.Concat(eosIDs, stopIDs) {
		eos[e] = true
	}
	return eos
}

// seedCuts prefills the prompt up to each cut as a pass of its own, hands its captured rows to the drafter, calls the cut, and moves
// ReuseFrom to it, so the seed that follows starts there.
func seedCuts(env *BlockSpecEnv, prompt []int) error {
	for _, c := range env.Cuts {
		if err := ctxErr(env.Ctx); err != nil {
			return err
		}
		seg := prompt[env.ReuseFrom:c.Q]
		embs := make([][]float32, len(seg))
		for i, id := range seg {
			embs[i] = env.Embed(id)
		}
		if _, err := env.SeedAnchor(embs, env.ReuseFrom); err != nil {
			return err
		}
		if err := fuseCaptures(env.Ctx, env.RD, env.Host.BatchedCapture(), len(seg), len(seg)); err != nil {
			return err
		}
		keepHead(env.RD, prompt[:c.Q]) // the target keeps its state here, so a restore of it finds the drafter's
		c.At(c.Q)
		env.ReuseFrom = c.Q
	}
	return nil
}

// HistorySampler is a sampler that reports whether it reads the sequence so far (repetition penalties, logit bias).
type HistorySampler interface {
	NeedsHistory() bool
}

// LogitsVerifier is a recurrent-safe verify (resident.RuntimeSubsystem.VerifyLastNArgmax) that returns every row's logits.
type LogitsVerifier interface {
	VerifyLastNLogits(embeddings [][]float32, startPos int) ([][]float32, error)
}

// ctxErr is ctx's error, nil for a nil ctx.
func ctxErr(ctx context.Context) error {
	if ctx == nil {
		return nil
	}
	return ctx.Err()
}

// fuseCaptures moves the first n of a pass's ran captured rows into the drafter's context in batches of BlockSpecFuseRows, stopping
// between batches once ctx ends. Each tap's row width is its length over ran: a tap need not be the hidden width (a Qwen4-MoE
// target's last-layer tap is its hc streams).
func fuseCaptures(ctx context.Context, rd resident.BlockDrafter, capt [][]float32, ran, n int) error {
	widths, width := make([]int, len(capt)), 0
	for t, tp := range capt {
		if ran < n || ran < 1 || len(tp)%ran != 0 {
			return fmt.Errorf("decoder: capture tap %d holds %d floats, not whole rows of a %d-row pass (fusing %d)", t, len(tp), ran, n)
		}
		widths[t] = len(tp) / ran
		width += widths[t]
	}
	for lo := 0; lo < n; lo += BlockSpecFuseRows {
		if err := ctxErr(ctx); err != nil {
			return err
		}
		hi := min(lo+BlockSpecFuseRows, n)
		cat := make([][]float32, 0, hi-lo)
		for i := lo; i < hi; i++ {
			row := make([]float32, 0, width)
			for t, tp := range capt {
				row = append(row, tp[i*widths[t]:(i+1)*widths[t]]...)
			}
			cat = append(cat, row)
		}
		fused, e := rd.FuseContext(cat)
		if e != nil {
			return e
		}
		if e := rd.ExtendContext(fused); e != nil {
			return e
		}
	}
	return nil
}

// keepHead hands a drafter that keeps its own context (resident.DrafterSnapshotter) the prompt it has just been fed, as far as its context
// reaches, so a later generation that restores the target's snapshot of this prompt can restore the drafter's context with it.
func keepHead(rd resident.BlockDrafter, prompt []int) {
	if ds, ok := rd.(resident.DrafterSnapshotter); ok {
		ds.KeepContext(prompt[:min(len(prompt), rd.ContextLen())])
	}
}

// RunBlockSpec executes the core block-drafting speculative generation loop (after capture setup and resident claim).
// completed is true only when the generation ran to completion (not stopped early by emit returning false or immediate seed EOS).
func RunBlockSpec(env BlockSpecEnv, prompt []int) (out []int, rounds int, pos int, seamOff bool, completed bool, err error) {
	if err := seedCuts(&env, prompt); err != nil {
		return nil, 0, 0, false, false, err
	}
	if env.Sampler != nil {
		return runBlockSpecSampled(env, prompt)
	}
	host, rd, fold := env.Host, env.RD, env.Fold
	suffix := prompt[env.ReuseFrom:]
	embs := make([][]float32, len(suffix))
	for i, id := range suffix {
		embs[i] = env.Embed(id)
	}
	if err := ctxErr(env.Ctx); err != nil {
		return nil, 0, 0, false, false, err
	}
	anchor, err := env.SeedAnchor(embs, env.ReuseFrom)
	if err != nil {
		return nil, 0, 0, false, false, err
	}
	if err := fuseCaptures(env.Ctx, rd, host.BatchedCapture(), len(suffix), len(suffix)); err != nil {
		return nil, 0, 0, false, false, err
	}
	keepHead(rd, prompt)
	pos = len(prompt)
	if env.EOS[anchor] {
		return out, rounds, pos, false, false, nil
	}
	out = append(out, anchor)
	if env.Emit != nil && !env.Emit([]int{anchor}) {
		return out, rounds, pos, false, false, nil
	}

	guard := guardFor(rd, env.GuardTrip)
	for env.MaxTokens <= 0 || len(out) < env.MaxTokens {
		if env.EOS[anchor] {
			break
		}
		if guard.Stopped() {
			if !seamOff {
				if fold != nil {
					if e := fold.FlushFold(); e != nil {
						return out, rounds, pos, seamOff, false, e
					}
				}
				if e := host.SetBatchedCapture(nil); e != nil {
					return out, rounds, pos, seamOff, false, e
				}
				seamOff = true
			}
			var e error
			if env.CanFastGreedy {
				anchor, e = env.FastGreedy(env.Embed(anchor), pos)
			} else {
				var one []int
				one, e = host.PrefillLastNArgmax([][]float32{env.Embed(anchor)}, pos)
				if e == nil {
					anchor = one[0]
				}
			}
			if e != nil {
				return out, rounds, pos, seamOff, false, e
			}
			pos++
			if env.EOS[anchor] {
				break
			}
			out = append(out, anchor)
			if env.Emit != nil && !env.Emit([]int{anchor}) {
				return out, rounds, pos, seamOff, false, nil
			}
			continue
		}
		w := BlockSpecRoundWidth(env.Width, env.MaxTokens, len(out), pos, env.CtxCap())
		if w < 1 {
			break
		}
		blockIn := make([][]float32, w)
		blockIn[0] = env.Embed(anchor)
		for i := 1; i < w; i++ {
			blockIn[i] = env.Embed(env.MaskID)
		}
		trunk, e := rd.DraftBlock(blockIn)
		if e != nil {
			return out, rounds, pos, seamOff, false, e
		}
		drafted, e := rd.DraftTokens(trunk[1:])
		if e != nil {
			return out, rounds, pos, seamOff, false, e
		}
		vin := make([][]float32, 0, 1+len(drafted))
		vin = append(vin, env.Embed(anchor))
		for _, id := range drafted {
			vin = append(vin, env.Embed(id))
		}
		var tgt []int
		if fold != nil {
			tgt, e = fold.VerifyLastNArgmax(vin, pos)
		} else {
			tgt, e = host.PrefillLastNArgmax(vin, pos)
		}
		if e != nil {
			return out, rounds, pos, seamOff, false, e
		}
		capt := host.BatchedCapture()
		rounds++

		accepted := 0
		for i, d := range drafted {
			if tgt[i] != d {
				break
			}
			accepted = i + 1
		}
		burst := make([]int, 0, accepted+1)
		burst = append(burst, drafted[:accepted]...)
		next := tgt[accepted]
		burst = append(burst, next)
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
				return out, rounds, pos, seamOff, false, e
			}
		}
		out = append(out, burst...)
		if env.Emit != nil && !stop && !env.Emit(burst) {
			return out, rounds, pos, seamOff, false, nil
		}
		pos += rows
		if e := fuseCaptures(env.Ctx, rd, capt, len(vin), rows); e != nil {
			return out, rounds, pos, seamOff, false, e
		}
		if stop {
			if env.Emit != nil && len(burst) > 0 {
				env.Emit(burst)
			}
			break
		}
		anchor = next
		if env.OnRound != nil {
			env.OnRound(w, 1+accepted)
		}
		guard.Observe(1 + accepted)
	}
	return out, rounds, pos, seamOff, true, nil
}

// runBlockSpecSampled is RunBlockSpec verifying by sampling (BlockSpecEnv.Sampler). The first generated token is sampled too, so
// the seed prefills the prompt but its last token, and the first round verifies from that token: its first row's logits are the
// first token's distribution. Each round's rows commit as in RunBlockSpec, and pos and the trailing token keep its meaning. A
// guard that trips leaves rounds of one row, a sampled decode through the verify, rather than a greedy fallback.
func runBlockSpecSampled(env BlockSpecEnv, prompt []int) (out []int, rounds int, pos int, seamOff bool, completed bool, err error) {
	host, rd, fold := env.Host, env.RD, env.Fold
	lv, ok := fold.(LogitsVerifier)
	switch {
	case fold == nil || !ok:
		return nil, 0, 0, false, false, fmt.Errorf("%w: a sampled verify needs the resident's recurrent-safe verify with logits", ErrUnsupported)
	case len(prompt) < 2 || env.ReuseFrom > len(prompt)-1:
		return nil, 0, 0, false, false, fmt.Errorf("%w: a sampled verify starts from the prompt's last token, which a prompt of %d (%d reused) leaves none of",
			ErrUnsupported, len(prompt), env.ReuseFrom)
	}
	if suffix := prompt[env.ReuseFrom : len(prompt)-1]; len(suffix) > 0 {
		embs := make([][]float32, len(suffix))
		for i, id := range suffix {
			embs[i] = env.Embed(id)
		}
		if _, err := env.SeedAnchor(embs, env.ReuseFrom); err != nil {
			return nil, 0, 0, false, false, err
		}
		if err := fuseCaptures(env.Ctx, rd, host.BatchedCapture(), len(suffix), len(suffix)); err != nil {
			return nil, 0, 0, false, false, err
		}
		keepHead(rd, prompt)
	}
	pos = len(prompt) - 1
	anchor := prompt[pos]
	hs, _ := env.Sampler.(HistorySampler)
	needHist := hs != nil && hs.NeedsHistory()
	var hist []int
	if needHist {
		hist = slices.Clone(prompt)
	}

	guard := guardFor(rd, env.GuardTrip)
	for env.MaxTokens <= 0 || len(out) < env.MaxTokens {
		w := BlockSpecRoundWidth(env.Width, env.MaxTokens, len(out), pos, env.CtxCap())
		if w < 1 {
			break
		}
		if guard.Stopped() {
			w = 1
		}
		blockIn := make([][]float32, w)
		blockIn[0] = env.Embed(anchor)
		for i := 1; i < w; i++ {
			blockIn[i] = env.Embed(env.MaskID)
		}
		trunk, e := rd.DraftBlock(blockIn)
		if e != nil {
			return out, rounds, pos, false, false, e
		}
		drafted, e := rd.DraftTokens(trunk[1:])
		if e != nil {
			return out, rounds, pos, false, false, e
		}
		vin := make([][]float32, 0, 1+len(drafted))
		vin = append(vin, env.Embed(anchor))
		for _, id := range drafted {
			vin = append(vin, env.Embed(id))
		}
		logits, e := lv.VerifyLastNLogits(vin, pos)
		if e != nil {
			return out, rounds, pos, false, false, e
		}
		capt := host.BatchedCapture()
		rounds++

		accepted, _, next := verifyNgramPositions(drafted, logits, nil, true, needHist, env.Sampler, hist, nil, rounds, 0)
		burst := append(slices.Clone(drafted[:accepted]), next)
		stop := false
		for i, id := range burst {
			if env.EOS[id] {
				burst, stop = burst[:i], true
				break
			}
		}
		rows := 1 + min(accepted, len(burst))
		if e := fold.FoldVerified(rows); e != nil {
			return out, rounds, pos, false, false, e
		}
		out = append(out, burst...)
		if needHist {
			hist = append(hist[:len(prompt)+len(out)-len(burst)], burst...)
		}
		if env.Emit != nil && len(burst) > 0 && !env.Emit(burst) {
			return out, rounds, pos, false, false, nil
		}
		pos += rows
		if e := fuseCaptures(env.Ctx, rd, capt, len(vin), rows); e != nil {
			return out, rounds, pos, false, false, e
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
	return out, rounds, pos, false, true, nil
}

// FinishBlockSpecTrailing forwards the single trailing emitted token if room permits, returning how many tokens of out are committed.
func FinishBlockSpecTrailing(env BlockSpecEnv, prompt, out []int, pos int, seamOff bool) int {
	keep := len(out)
	if len(prompt)+len(out) <= pos {
		return keep
	}
	keep = max(0, pos-len(prompt))
	ctxCap := env.CtxCap()
	if len(prompt)+len(out) == pos+1 && (ctxCap <= 0 || pos < ctxCap) {
		emb := env.Embed(out[len(out)-1])
		var e error
		if !seamOff {
			if _, e = env.Host.PrefillLastNArgmax([][]float32{emb}, pos); e == nil {
				e = fuseCaptures(env.Ctx, env.RD, env.Host.BatchedCapture(), 1, 1)
			}
		} else if env.CanFastGreedy {
			_, e = env.FastGreedy(emb, pos)
		} else {
			_, e = env.Host.PrefillLastNArgmax([][]float32{emb}, pos)
		}
		if e == nil {
			keep = len(out)
		}
	}
	return keep
}
