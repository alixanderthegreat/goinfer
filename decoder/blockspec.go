package decoder

import (
	"context"
	"errors"
	"fmt"
	"sync/atomic"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/residency"
	"github.com/townsendmerino/goinfer/internal/runtime/specdecode"
)

var (
	errBlockSpecUnsupported  = specdecode.ErrUnsupported
	errBlockSpecResidentBusy = specdecode.ErrResidentBusy
)

// ErrBlockSpecUnsupported reports whether err is the unsupported-backend decline.
func ErrBlockSpecUnsupported(err error) bool { return errors.Is(err, specdecode.ErrUnsupported) }

// ErrBlockSpecResidentBusy reports whether err is the concurrent-claim decline.
func ErrBlockSpecResidentBusy(err error) bool { return errors.Is(err, specdecode.ErrResidentBusy) }

// RecurrentSpecMaxRows is the widest verify a RecurrentSpecAvailable arena is sized for.
const RecurrentSpecMaxRows = specdecode.RecurrentSpecMaxRows

const (
	defaultVerifyWidth = specdecode.DefaultVerifyWidth
)

// RecurrentSpecArenaBytes is the device memory a RecurrentSpecAvailable resident keeps for verify passes of up to rows rows.
func RecurrentSpecArenaBytes(a *darch.Architecture, rows int) int64 {
	return specdecode.RecurrentArenaBytes(a, rows)
}

func recurrentSpecReserve(a *darch.Architecture, drafter bool) int64 {
	if !drafter {
		return 0
	}
	return specdecode.RecurrentArenaBytes(a, RecurrentSpecMaxRows)
}

// BlockSpecCapable reports whether this model can run block-drafting speculation.
func (m *Model) BlockSpecCapable() bool {
	return m.resident != nil && m.resRuntime().DrafterHostAvailable()
}

// BlockSpecOptions tunes block-drafting speculation.
type BlockSpecOptions struct {
	VerifyWidth int
	MaxTokens   int
	StopIDs     []int
	OnRound     func(width, committed int)
	scope       KVScope
	sampler     specdecode.NgramSampler // nil for greedy
}

// BlockSpec is an attached block drafter, ready to serve many generations.
type BlockSpec struct {
	m     *Model
	host  ResidentDrafterHost
	rd    ResidentBlockDrafter
	dw    BlockDrafterWeights
	taps  []int
	width int
	held  []int // the sequence the drafter's context holds after the last generation
	// reused is how many leading prompt tokens the last generation skipped (Generation.PrefillReused).
	reused int
}

// VerifyWidthInUse is the verify width GenerateStream and default Generate run at.
func (s *BlockSpec) VerifyWidthInUse() int {
	return s.verifyWidth(BlockSpecOptions{})
}

// SetVerifyWidth sets the verify width GenerateStream and default Generate run at.
func (s *BlockSpec) SetVerifyWidth(w int) error {
	if w != 0 && w < 2 {
		return fmt.Errorf("decoder: block-spec verify width %d: want 0 (the default) or at least 2", w)
	}
	v := w
	if v == 0 {
		v = defaultVerifyWidth
	}
	v = min(v, s.dw.BlockSize())
	if !s.m.specRollbackSafeVia(s.recurrentFold(v), v) {
		return fmt.Errorf("decoder: block-spec verify width %d (%d after the drafter's block of %d) cannot roll back on this model (a recurrent model past its resident's fold rows, or a staged sliding window)",
			w, v, s.dw.BlockSize())
	}
	s.width = w
	return nil
}

// NewBlockSpec attaches a block drafter to this model's resident target.
func (m *Model) NewBlockSpec(dw BlockDrafterWeights, taps []int) (*BlockSpec, error) {
	_, done, err := m.enterCall(context.Background())
	if err != nil {
		return nil, err
	}
	defer done()
	out, err := m.newBlockSpec(dw, taps)
	return out, m.closeErr(context.Background(), err)
}

func (m *Model) newBlockSpec(dw BlockDrafterWeights, taps []int) (*BlockSpec, error) {
	if err := m.SpecDecodeConflict(); err != nil {
		return nil, err
	}
	host, rt, ok := m.blockSpecHost()
	if !ok {
		return nil, errBlockSpecUnsupported
	}
	if sw, ok := dw.(StreamedDrafterWeights); ok && sw.Streamed() && !rt.CanStreamDrafterRows() {
		return nil, fmt.Errorf("decoder: this resident cannot take a drafter opened to stream its matrices (OpenDFlashDrafter); load it with LoadDFlashDrafter")
	}
	if err := m.prepareRecurrentSpec(host, dw); err != nil {
		return nil, err
	}
	rd, err := rt.AttachBlockDrafter(dw)
	if err != nil {
		return nil, err
	}
	return &BlockSpec{m: m, host: host, rd: rd, dw: dw, taps: taps}, nil
}

func (m *Model) blockSpecHost() (host ResidentDrafterHost, rt ResidentRuntimeSubsystem, ok bool) {
	rt = m.resRuntime()
	if !rt.DrafterHostAvailable() {
		return nil, nil, false
	}
	host, ok = drafterHostOf(m.resident)
	return host, rt, ok
}

func (m *Model) prepareRecurrentSpec(host ResidentDrafterHost, dw BlockDrafterWeights) error {
	if !m.hasRecurrentState() {
		return nil
	}
	rt := SubsystemsOf(host).Runtime
	if !rt.RecurrentSpecAvailable() {
		return fmt.Errorf("decoder: this model has recurrent state and its resident cannot verify without writing it (no RecurrentSpecAvailable)")
	}
	if RecurrentSpecArenaBytes(m.w.Arch, 1) == 0 {
		return fmt.Errorf("decoder: the fold path does not serve this model (a recurrent layer that is not Gated DeltaNet, heads past 128, or a sliding window)")
	}
	rows := min(dw.BlockSize(), RecurrentSpecMaxRows)
	if rows < 2 {
		return fmt.Errorf("decoder: a drafter block of %d positions verifies no draft", dw.BlockSize())
	}
	if err := rt.PrepareRecurrentSpec(rows); err != nil {
		return fmt.Errorf("decoder: this model has recurrent state and its resident's fold path declined: %w", err)
	}
	if !m.specRollbackSafeVia(rt, rows) {
		return fmt.Errorf("decoder: the resident's fold path holds %d rows, and this drafter verifies up to %d", rt.RecurrentSpecRows(), rows)
	}
	return nil
}

func (s *BlockSpec) recurrentFold(width int) ResidentRuntimeSubsystem {
	if !s.m.hasRecurrentState() {
		return nil
	}
	rt := SubsystemsOf(s.host).Runtime
	if !rt.RecurrentSpecAvailable() || !s.m.specRollbackSafeVia(rt, width) {
		return nil
	}
	return rt
}

func (s *BlockSpec) verifyWidth(opt BlockSpecOptions) int {
	width := opt.VerifyWidth
	if width <= 0 {
		width = s.width
	}
	if width <= 0 {
		width = defaultVerifyWidth
	}
	if bs := s.dw.BlockSize(); width > bs {
		width = bs
	}
	if s.m.hasRecurrentState() && width > RecurrentSpecMaxRows {
		width = RecurrentSpecMaxRows
	}
	return width
}

// Generate runs greedy generation with the attached drafter.
func (s *BlockSpec) Generate(prompt []int, opt BlockSpecOptions) ([]int, int, error) {
	return s.generate(context.Background(), prompt, opt, nil)
}

func (s *BlockSpec) seedAnchor(ctx context.Context, embs [][]float32, pos int) (int, error) {
	if canStep(s.host, stepBatch{Pass: passRows, Emb: stepProbe, Out: outArgmax}) {
		sr, err := stepOn(s.host, stepBatch{Pass: passRows, Ctx: ctx, Emb: embs, Pos: pos, Out: outArgmax})
		return sr.ID, err
	}
	ids, err := s.host.PrefillLastNArgmax(embs, pos)
	if err != nil {
		return 0, err
	}
	return ids[len(ids)-1], nil
}

func (s *BlockSpec) generate(ctx context.Context, prompt []int, opt BlockSpecOptions, emit func([]int) bool) (out []int, rounds int, err error) {
	m, host, rd := s.m, s.host, s.rd
	width := s.verifyWidth(opt)
	if width < 2 {
		return nil, 0, fmt.Errorf("decoder: block-spec verify width %d is too narrow", width)
	}
	if ctxCap := m.ResidentContextCap(); ctxCap > 0 {
		switch left := ctxCap - len(prompt); {
		case left == 0:
			return nil, 0, nil
		case left > 0 && (opt.MaxTokens <= 0 || opt.MaxTokens > left):
			opt.MaxTokens = left
		}
	}
	fold := s.recurrentFold(width)
	if m.hasRecurrentState() && fold == nil {
		return nil, 0, fmt.Errorf("decoder: block-spec verify width %d on a recurrent model needs the resident's fold path (RecurrentSpecAvailable)", width)
	}
	var reuseFrom int
	var cuts []specdecode.Cut
	if m.resident != nil {
		if !m.tryClaimResident() {
			return nil, 0, errBlockSpecResidentBusy
		}
		defer atomic.StoreInt32(&m.resBusy, 0)
		reuseFrom, cuts = m.resHost().AcquireSpec(prompt, opt.scope, m.resDrafterSynced == s, s.held, s.rd)
		s.reused = reuseFrom
	}
	defer m.enterExactAttention()() // after the claim: a call refused as busy leaves the holder's scope and fold alone
	if fold != nil {
		defer fold.DropFold()
	}
	if err := host.SetBatchedCapture(s.taps); err != nil {
		return nil, 0, err
	}
	defer func() { _ = host.SetBatchedCapture(nil) }()
	rd.TruncateContext(reuseFrom)

	env := s.specEnv(ctx, width, fold, opt, emit)
	env.ReuseFrom, env.Cuts = reuseFrom, cuts
	out, rounds, pos, seamOff, completed, err := specdecode.RunBlockSpec(env, prompt)
	if err != nil || !completed {
		return out, rounds, err
	}
	return out, rounds, s.commitSpec(env, prompt, out, pos, seamOff, nil, true)
}

// specEnv is the specdecode.BlockSpecEnv s's resident decodes run in: fold verifying width rows, with opt's budget, stops, sampler
// and round hook.
func (s *BlockSpec) specEnv(ctx context.Context, width int, fold ResidentRuntimeSubsystem, opt BlockSpecOptions, emit func([]int) bool) specdecode.BlockSpecEnv {
	m := s.m
	var fallbackRow [1][]float32
	return specdecode.BlockSpecEnv{Ctx: ctx,
		Host:          s.host,
		RD:            s.rd,
		Fold:          fold,
		HiddenDim:     m.w.Arch.HiddenDim,
		MaskID:        s.dw.MaskTokenID(),
		Width:         width,
		MaxTokens:     opt.MaxTokens,
		EOS:           specdecode.StopSet(m.eosIDs, opt.StopIDs),
		GuardTrip:     m.seams.blockSpecGuardTrip,
		Embed:         m.embedResident,
		SeedAnchor:    func(embs [][]float32, pos int) (int, error) { return s.seedAnchor(ctx, embs, pos) },
		CanFastGreedy: m.canDecode(outArgmax),
		FastGreedy: func(emb []float32, pos int) (int, error) {
			fallbackRow[0] = emb
			sr, e := m.step(stepBatch{Pass: passToken, Emb: fallbackRow[:], Pos: pos, Out: outArgmax})
			return sr.ID, e
		},
		CtxCap:  m.ResidentContextCap,
		OnRound: opt.OnRound,
		Emit:    emit,
		Sampler: opt.sampler,
	}
}

// commitSpec ends a completed decode in env: its fold flushed and, on the resident, out's last token forwarded when the KV lacks it,
// then prompt and the out the KV holds committed to the bound slot with blocks; synced records s's drafter as holding them too.
func (s *BlockSpec) commitSpec(env specdecode.BlockSpecEnv, prompt, out []int, pos int, seamOff bool, blocks []residency.ImageBlock, synced bool) error {
	if env.Fold != nil {
		if err := env.Fold.FlushFold(); err != nil {
			return err
		}
	}
	if m := s.m; m.resident != nil {
		keep := specdecode.FinishBlockSpecTrailing(env, prompt, out, pos, seamOff)
		m.resHost().CommitIDs(prompt, out[:keep], blocks, 0)
		if synced {
			m.resDrafterSynced, s.held = s, append(prompt[:len(prompt):len(prompt)], out[:keep]...)
		}
	}
	return nil
}

// GenerateStream is the serving-shaped entry point for greedy block-drafting speculation.
func (s *BlockSpec) GenerateStream(ctx context.Context, prompt []int, maxTokens int,
	sp SamplingParams) (<-chan int, *Generation, error) {
	if sp.LogitProcessor != nil || sp.Temperature <= 0 && sp.HistoryDependent() {
		return nil, nil, fmt.Errorf("decoder.BlockSpec.GenerateStream: no LogitProcessor, nor penalties or logit bias without temperature; use Generate")
	}
	if w := s.verifyWidth(BlockSpecOptions{}); !s.m.specRollbackSafeVia(s.recurrentFold(w), w) {
		return nil, nil, fmt.Errorf("decoder.BlockSpec.GenerateStream: recurrent family without the resident's fold path, or staged sliding-window, unsupported (rollback cannot restore)")
	}
	if len(prompt) == 0 {
		return nil, nil, fmt.Errorf("decoder.BlockSpec.GenerateStream: empty prompt")
	}
	out := make(chan int)
	stats := &SpecStats{}
	g := &Generation{Spec: stats}
	leaveExact := s.m.enterExactAttention()
	s.m.runGen(ctx, out, g, leaveExact, func(ctx context.Context) {
		defer leaveExact()
		var samp specdecode.NgramSampler
		if sp.Temperature > 0 {
			samp = ngramSamplerAdapter{NewSampler(sp)}
		}
		opt := BlockSpecOptions{
			sampler:   samp,
			MaxTokens: maxTokens,
			StopIDs:   sp.StopIDs,
			scope:     kvScopeOf(ctx),
			OnRound:   stats.BlockRound,
		}
		toks, rounds, err := s.generate(ctx, prompt, opt, specdecode.EmitOn(ctx, out))
		stats.BlockDone(rounds, len(toks))
		g.PrefillReused = s.reused
		if err != nil {
			g.err = err
		} else if ctx.Err() != nil {
			g.err = ctx.Err()
		}
	})
	return out, g, nil
}
