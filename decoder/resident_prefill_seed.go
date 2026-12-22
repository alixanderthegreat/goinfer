package decoder

import (
	"context"
	"errors"
	"regexp"
	"slices"
	"sync"
	"sync/atomic"
	"time"

	"github.com/townsendmerino/goinfer/internal/runtime/logs"
)

// prefillDeclineDigitsRE normalizes a decline error's varying numbers (prompt length, floor, byte counts) out of the dedup
// key below, so every below-floor prompt collapses to the same reason instead of re-triggering the warning.
var prefillDeclineDigitsRE = regexp.MustCompile(`\d+`)

// prefillDeclineMu guards prefillDeclineSeen.
var prefillDeclineMu sync.Mutex

// prefillDeclineSeen is the per-reason dedup set warnPrefillDeclined reports through. It is keyed per normalized reason, not
// a process-lifetime sync.Once: a Once let the first decline of any kind (on Metal the routine below-floor case, which fires
// on nearly every short prompt) silence every later, different one an operator would want to see.
var prefillDeclineSeen = map[string]bool{}

// resetPrefillDeclineDedup clears the per-reason dedup state; test-only.
func resetPrefillDeclineDedup() {
	prefillDeclineMu.Lock()
	defer prefillDeclineMu.Unlock()
	prefillDeclineSeen = map[string]bool{}
}

// warnPrefillDeclined reports, once per distinct reason, that a backend's batched prefill refused a prompt at call time and
// the prompt (and every later one with the same reason) is being ingested one token at a time. It exists because
// PrefillPath() answers from static model properties, so the banner and /v1/models can say "batched" while a long prompt hits
// an M-dependent decline. Stderr and not an error: the fallback is correct, just slow, and failing the request over a
// performance decline would be worse than serving it.
func warnPrefillDeclined(n int, err error) {
	key := prefillDeclineDigitsRE.ReplaceAllString(err.Error(), "#")
	prefillDeclineMu.Lock()
	seen := prefillDeclineSeen[key]
	prefillDeclineSeen[key] = true
	prefillDeclineMu.Unlock()
	if seen {
		return
	}
	logs.Warnf("goinfer: batched prefill declined for a %d-token prompt, falling back to "+
		"the per-token path (slower TTFT; each distinct reason is reported once): %v", n, err)
}

// residentPrefillSeed ingests the prompt into the resident KV and returns the last token's logits, the seed for decode. Both
// resident generation paths call it (generateInto and genNgramInto); keep it one function, so an optimisation cannot land on
// one path and miss the other (docs/code-notes/decoder.md#Model.residentPrefillSeed.shared).
//
// from is the first position to compute: prompt[:from] is already committed to the resident KV (prefix reuse,
// resident_reuse.go) and positions carry through unchanged because the cache is positional. from == 0 is the cold path.
//
// Batched prefill (optional Prefiller) ingests the prompt in one pass, much faster TTFT for long prompts. It declines (falls
// back) past the backend's cap, is absent for a backend without a batched forward, and is skipped for tiny prompts. It is on
// by default and must stay bit-identical to sequential decode: every float MAC in both paths is an explicit __fmaf_rn,
// enforced by cuda.TestKernelFMALint and guarded by TestPrefillDivergenceRate. GOINFER_BATCHED_PREFILL=0 force-disables.
//
// hasAdapter must be true whenever this call runs under a bound resident adapter (cache.lora != nil at generateInto, the only
// caller where that is possible; GenerateVL, the n-gram spec target and GenerateSpeculative's target and draft never bind
// one). The batched Prefiller path is a separate encoded launch per backend that never reads the bound delta, so an adapter
// session that reached it would prefill the prompt's K/V from the base weights and only start applying the adapter at
// decode: plausible, wrong, HTTP 200. This mirrors the CPU rule: the canBatchN caller in forwardn.go declines batched prefill
// whenever cache.lora != nil, because compute-time LoRA is wired only into the sequential forward.
func (m *Model) residentPrefillSeed(ctx context.Context, prompt []int, from int, hasAdapter bool) ([]float32, error) {
	return m.residentPrefillRetrying(ctx, prompt, from, hasAdapter, nil, nil)
}

// prefillSeedFrom is where a prefill seed of prompt starts: from, or 0 when from is outside the prompt (the seed token, whose logits
// start decode, is never skipped); a seed from 0 rewrites the resident's KV from the start (residentWritesFromZero).
func (m *Model) prefillSeedFrom(prompt []int, from int) int {
	if from < 0 || from >= len(prompt) {
		from = 0
	}
	if from == 0 {
		m.resHost().WritesFromZero()
	}
	return from
}

// cutMarks is the marks of mk's chain that split the prefill, earliest first: mk's earlier marks, and mk itself when it is a cut.
func cutMarks(mk *prefillMark) []*prefillMark {
	var out []*prefillMark
	for ; mk != nil; mk = mk.Pre {
		if mk.Cut {
			out = append([]*prefillMark{mk}, out...)
		}
	}
	return out
}

// residentPrefillRetrying is residentPrefillSeedMarked run again over the whole prompt when it continued from reused rows (the slot's own,
// a copy, a restored snapshot) and failed for a reason a cold run does not share (prefillRetriesCold): those rows may be what it could
// not continue from, and a turn must not end with no answer while a cold prefill can give one. The retry drops the snapshots that could
// restore the same prefix (Host.ColdRetry) and, given acq, records that nothing was reused. Only the cold run's error is returned.
func (m *Model) residentPrefillRetrying(ctx context.Context, prompt []int, from int, hasAdapter bool, mk *prefillMark, acq *kvAcquired) ([]float32, error) {
	logits, err := m.residentPrefillSeedMarked(ctx, prompt, from, hasAdapter, mk)
	if !prefillRetriesCold(prompt, from, err) {
		return logits, err
	}
	dropped := m.resHost().ColdRetry(prompt, from, kvScopeOf(ctx))
	logs.Warnf("goinfer: a %d-token prompt's prefill from reused position %d failed, so it is prefilled from position 0 (%d held snapshot(s) "+
		"it could have restored dropped): %v", len(prompt), from, dropped, err)
	if acq != nil {
		acq.Reuse, acq.SnapRows, acq.Shared = 0, 0, 0
	}
	return m.residentPrefillSeedMarked(ctx, prompt, 0, hasAdapter, mk)
}

// prefillRetriesCold reports whether a prefill of prompt from position from that ended in err is run again from position 0: it continued
// from reused rows, and it failed for a reason other than its context ending or the KV pool refusing the conversation, which a cold run
// meets the same way.
func prefillRetriesCold(prompt []int, from int, err error) bool {
	if err == nil || from <= 0 || from >= len(prompt) {
		return false
	}
	return !errors.Is(err, context.Canceled) && !errors.Is(err, context.DeadlineExceeded) && !errors.Is(err, ErrKVPoolFull)
}

// residentPrefillSeedMarked is residentPrefillSeed that, given a mark, has a resident that can (PrefillMarkedAvailable) call it back between two
// passes of the batched prefill, at the mark's position: the prefix snapshot of a prompt whose tail after the stable section is long (kvsnap.go).
// A resident that cannot, a prefill that does not reach the position at a pass boundary, or one that falls to the sequential loop, calls nothing.
func (m *Model) residentPrefillSeedMarked(ctx context.Context, prompt []int, from int, hasAdapter bool, mk *prefillMark) ([]float32, error) {
	from = m.prefillSeedFrom(prompt, from)
	for _, c := range cutMarks(mk) {
		// A cut: prefill up to the point as a prompt of its own length, call the mark, and go on from it. Its rows are written between passes,
		// which is where a recurrent state exists.
		if _, err := m.residentPrefillSeedMarked(ctx, prompt[:c.Q], from, hasAdapter, nil); err != nil {
			return nil, err
		}
		c.At(c.Q)
		from = c.Q
	}
	if mk != nil && mk.Cut {
		mk = nil
	}
	suffix := prompt[from:]
	// Offer the batched path suffixes of offerMin tokens or more (a shorter one is cheaper token by token) -- and, when the backend's
	// short continuation is exact (PrefillTailExact), any suffix of a prompt the cold run would have offered whole: its route, its bits.
	offerMin := residentCapsOf(m.resident).BatchMinRows()
	offer := len(suffix) >= offerMin
	if !offer && from > 0 && len(prompt) >= offerMin && m.resPrefill().PrefillTailExact() {
		offer = true
	}
	if m.knobs.get(knobBatchedPrefill) != "0" && offer && !hasAdapter {
		if canStep(m.resident, stepBatch{Pass: passRows, Emb: stepProbe}) {
			embed := func(ids []int) [][]float32 {
				if embedRowsObserver != nil {
					embedRowsObserver(len(ids))
				}
				embs := make([][]float32, len(ids))
				for i, id := range ids {
					embs[i] = m.embedResident(id)
				}
				return embs
			}
			// A resident whose pass allocates scratch per row takes a long suffix in blocks (prefillBlockRows), each
			// continuing the last at its position, so the scratch and the host embeddings are a block's and not the
			// prompt's. The last pass keeps at least prefillTailMinRows rows. A block the pass declines leaves `from` at
			// its first row, or where its PrefillPartial says: everything before it is written, and the rest takes the sequential loop below.
			var perr error
			for B := m.prefillBlockRows(len(prompt)); B > 0 && perr == nil && len(prompt)-from >= B+m.prefillTailMinRows(); {
				if perr = ctx.Err(); perr != nil {
					break
				}
				if _, perr = m.step(stepBatch{Pass: passRows, Ctx: ctx, Emb: embed(prompt[from : from+B]), Pos: from}); perr == nil {
					from += B
				}
			}
			// startPos is why the batched path needs no change for reuse: it already
			// places the run at an offset.
			if perr == nil {
				var sr stepResult
				if mk != nil && canStep(m.resident, stepBatch{Pass: passRows, Emb: stepProbe, At: stepProbeAt}) {
					sr, perr = m.step(stepBatch{Pass: passRows, Ctx: ctx, Emb: embed(prompt[from:]), Pos: from, Mark: mk.Q, At: mk.At})
				} else if canStep(m.resident, stepBatch{Pass: passRows, In: inRowsFn, N: 1, Rows: stepProbeRows}) {
					// The resident reads the suffix a chunk at a time.
					sr, perr = m.step(stepBatch{Pass: passRows, Ctx: ctx, In: inRowsFn, N: len(prompt) - from, Pos: from, Rows: m.suffixRows(prompt[from:])})
				} else {
					sr, perr = m.step(stepBatch{Pass: passRows, Ctx: ctx, Emb: embed(prompt[from:]), Pos: from})
				}
				if perr == nil {
					return sr.Logits, nil
				}
			}
			// A CANCELLED PREFILL IS NOT A DECLINE. Falling through to the sequential loop would
			// re-ingest the whole prompt the caller just abandoned — and that loop's own ctx check
			// would abort it one token later anyway, after another forward. Return it.
			if errors.Is(perr, context.Canceled) || errors.Is(perr, context.DeadlineExceeded) || errors.Is(perr, ErrKVPoolFull) {
				return nil, perr
			}
			from = prefillResume(from, perr) // the passes before the one that declined are written (PrefillPartial)
			warnPrefillDeclined(len(prompt)-from, perr)
			NotePrefillFallback(ctx, "sequential", perr.Error())
			// The rest runs on decode's kernels, which is not the class the KV manager was told this pass writes (and
			// some blocks may have run batched first): its rows name no producer, so no other request takes them.
			if m.kv != nil {
				m.kv.Unrecorded(m.kv.Bound())
			}
		}
	}
	// KV-only prefill: prompt[:-1] tokens need only their K/V in the cache — skip the LM head
	// (a big-vocab matmul + readback + softcap) on every prefill token but the last, whose
	// logits seed decode. Byte-identical (same layer chain → same KV → same last-token logits);
	// GOINFER_NO_KVONLY_PREFILL forces the full-logits prefill (A/B / escape hatch).
	useKV := m.canDecode(outNone) && m.knobs.get(knobNoKVOnlyPrefill) == ""
	var row [1][]float32 // the token's one-row batch, reused across the prompt
	var logits []float32
	var err error
	for i, id := range prompt {
		if i < from {
			continue // already in the cache at position i
		}
		// The resident prefill loop is the GPU-side twin of the batched CPU path's per-layer ctx check:
		// without it an abandoned client leaves the whole prompt streaming through the device.
		if err = ctx.Err(); err != nil {
			return nil, err
		}
		emb := m.embedResident(id)
		if useKV && i < len(prompt)-1 {
			row[0] = emb
			if _, err = m.step(stepBatch{Pass: passToken, Emb: row[:], Pos: i, Out: outNone}); err != nil {
				return nil, err
			}
			continue
		}
		if logits, err = m.resident.Forward(emb, i); err != nil {
			return nil, err
		}
	}
	return logits, nil
}

// residentPrefillSeedMRoPE is residentPrefillSeed's m-RoPE-aware sibling, used by GenerateQwenVL's image-reuse fast path
// (docs/multimodal.md), where decode past the (already-resident) image block needs pos+mropeDelta for the rotation, not plain
// pos. Deliberately simple (no batched or KV-only prefill): the reused-suffix case is an agent turn's short trailing
// extension, not a long cold prompt worth the batched machinery.
func (m *Model) residentPrefillSeedMRoPE(ctx context.Context, prompt []int, from, mropeDelta int) ([]float32, error) {
	from = m.prefillSeedFrom(prompt, from)
	var sr stepResult
	var err error
	var row [1][]float32
	for i := from; i < len(prompt); i++ {
		if err = ctx.Err(); err != nil {
			return nil, err
		}
		row[0] = m.embedResident(prompt[i])
		if sr, err = m.step(stepBatch{Pass: passToken, In: inMRoPE, Emb: row[:], Pos: i, RopePos: i + mropeDelta}); err != nil {
			return nil, err
		}
	}
	return sr.Logits, nil
}

// mc3Prefill prefills prompt[from:] into a batched generation's slot and returns the seed logits. A long suffix is taken
// in chunks while other generations are decoding (prefillChunkTokens; mc3_batch.go), or always under the interleaver
// (Batcher.Share), each chunk in its own exclusive section with decode yielded between them (mc3PrefillChunks); the rest goes
// through residentPrefillRetrying in one section. It prefills from acq.Reuse, and takes the snapshot marks prefillResident takes
// (Host.KVPrefillMark, planned in a section of their own): a chunk ends at a mark and calls it in its section, and the marks no
// chunk reached cut the last section, so the snapshot a next turn restores is taken where it parts from this prompt, not only at
// the prompt's end.
func (m *Model) mc3Prefill(ctx context.Context, mc3 *residentBatcher, slot int, prompt []int, scope KVScope, acq *kvAcquired) ([]float32, error) {
	from := acq.Reuse
	if from < 0 || from >= len(prompt) {
		from = 0 // never skip the seed token (residentPrefillSeed's own rule)
	}
	var mk *prefillMark
	mc3.Exclusive(func() { mk = m.resHost().KVPrefillMark(slot, prompt, from, 0, scope, acq) })
	from, marks, err := m.mc3PrefillChunks(ctx, mc3, slot, prompt, from, marksAfter(mk, from, len(prompt)))
	if err != nil {
		return nil, err
	}
	for _, c := range marks {
		c.Cut = true // the chunks are cut passes already; the last section cuts at the marks they did not reach
	}
	var logits []float32
	mc3.PrefillExclusive(func() {
		if err = m.resHost().Bind(slot); err == nil {
			logits, err = m.residentPrefillRetrying(ctx, prompt, from, false, chainOf(marks), nil)
			// The seed may be the resident's shared host buffer (a Forward, or a prefill path that returns it), and the generation reads
			// it after this exclusive section, when another generation's token may be rewriting it: copy it while the resident is still
			// ours (see generateInto's mc3Logits).
			if err == nil {
				logits = slices.Clone(logits)
			}
		}
	})
	return logits, err
}

// mc3PrefillChunks takes prompt[from:] in chunks of Options.ResidentPrefillChunk while another generation is decoding, or always under
// Share, and returns where they stopped and the marks they did not reach. A chunk that reaches a mark ends there and calls it. Under
// Share, on a resident whose prefill gives the resident up between passes (PrefillYielder), a chunk is instead all the prompt up to
// the next mark, less the final pass, and it stops at a pass boundary when another generation wants the resident (Batcher.Waiting):
// alone, it runs as a whole prefill does, and a newcomer waits one pass.
func (m *Model) mc3PrefillChunks(ctx context.Context, mc3 *residentBatcher, slot int, prompt []int, from int, marks []*prefillMark) (int, []*prefillMark, error) {
	C := m.opts.ResidentPrefillChunk
	// A chunk below the resident's kernel-class floor would put the first chunk on the other class from the
	// whole prompt's; raising the chunk to the floor keeps every pass on the class a whole prefill uses.
	if f := m.prefillKernelFloor(); f > 0 && len(prompt) >= f && C > 0 && C < f {
		C = f
	}
	chunk := canStep(m.resident, stepBatch{Pass: passRows, Emb: stepProbe}) && C > 0 && m.knobs.get(knobBatchedPrefill) != "0"
	// ride: each chunk is carried by a decode run, one ragged step with the decode rows pending then (rideChunk), instead of a
	// pass of its own followed by yieldToDecode.
	ride := chunk && mc3.Ride != nil
	yields := chunk && mc3.Share && prefillYields(m.resident)
	// Cut a chunk only while a chunk plus prefillTailMinRows tokens remain, so the pass that ends the prefill has at least
	// that many tokens (residentPrefillSeed sends a suffix under 8 down the sequential path, whose numerics are
	// not the batched prefill's) and at most C + prefillTailMinRows - 1 — never the up-to-2C tail the first candidate
	// left, which was its longest pass (docs/measurements/chunked-prefill-2026-09-27.md).
	for chunk && len(prompt)-from >= C+m.prefillTailMinRows() && (mc3.Share || mc3.Decoding() > 0) {
		if err := ctx.Err(); err != nil {
			return from, nil, err
		}
		end := from + C
		if yields {
			end = len(prompt) - m.prefillTailMinRows()
		}
		// A mark within a tail of the chunk's end ends the chunk there; one further on leaves more than a tail after this chunk.
		at := len(marks) > 0 && marks[0].Q <= end+m.prefillTailMinRows()
		if at {
			end = marks[0].Q
		}
		embs := make([][]float32, end-from)
		for i, id := range prompt[from:end] {
			embs[i] = m.embedResident(id)
		}
		if ride && !at { // a mark is called with the resident held, between two passes: not from inside a decode run
			c := &chunkReq{Seq: ResidentRaggedSeq{Slot: slot, Pos: from, Embs: embs, Prefill: &ResidentRaggedPrefill{PromptLen: len(prompt)}}}
			if err := mc3.RideChunk(c); err == nil {
				from = end
				continue
			}
			// The ragged step did not take the chunk (a family it declines, a full KV pool): this chunk and the rest alternate.
			ride = false
		}
		var took time.Duration
		var err error
		stepCtx := ctx
		if yields {
			stepCtx = WithPrefillYield(ctx, mc3.Waiting)
		}
		mc3.PrefillExclusive(func() {
			t0 := time.Now()
			if err = m.resHost().Bind(slot); err == nil {
				_, err = m.step(stepBatch{Pass: passRows, Ctx: stepCtx, Emb: embs, Pos: from})
			}
			if err == nil && at {
				marks[0].At(end)
			}
			took = time.Since(t0)
		})
		if next, ok := prefillYielded(from, err); ok { // gave the resident up between passes: the waiter goes, then the rest
			// The next step yields again at its first pass boundary if a token is still waiting, so the decoders need about a pass's
			// time, not the whole run this step took before the waiter came.
			from = next
			mc3.YieldToDecode(min(took, prefillYieldShare))
			continue
		}
		if err != nil {
			if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
				return from, nil, err
			}
			// The batched prefill declined (or failed) on this chunk: everything before `from` is already written, and so is
			// the part of the chunk a PrefillPartial names, so the remainder goes through the ordinary path.
			from = prefillResume(from, err)
			break
		}
		from = end
		if at {
			marks = marks[1:]
		}
		mc3.YieldToDecode(took)
	}
	return from, marksAfter(chainOf(marks), from, len(prompt)), nil
}

// marksAfter is mk's chain, earliest first, less the marks at or before from or at or past n: the positions a prefill from from
// still reaches before the prompt's last row.
func marksAfter(mk *prefillMark, from, n int) []*prefillMark {
	var out []*prefillMark
	for ; mk != nil; mk = mk.Pre {
		if mk.Q > from && mk.Q < n {
			out = append([]*prefillMark{mk}, out...)
		}
	}
	return out
}

// chainOf links marks, earliest first, back into a chain (each mark's Pre the one before it) and returns its last, nil for none.
func chainOf(marks []*prefillMark) *prefillMark {
	var last *prefillMark
	for _, c := range marks {
		c.Pre, last = last, c
	}
	return last
}

// warnResidentCap reports, once per model, that a prompt passed the resident's context and ran on the CPU path, which is
// correct but far slower to the first token; raising the resident context (-ctx) keeps such prompts on the device.
func (m *Model) warnResidentCap(why string) {
	if atomic.CompareAndSwapInt32(&m.capWarned, 0, 1) {
		logs.Warnf("decoder: %s, so it runs on the CPU (first time only; a larger resident context keeps it on the device)", why)
	}
}

// tryClaimResident attempts the exclusive claim on the model's single shared resident KV (the resBusy CAS), the one CAS site
// every resident-touching caller shares. It returns false when there is no resident backend or another generation holds the
// claim; the caller must then fall back to the CPU/staged path (distinct sequences still complete correctly, only resident
// speed is lost). On true the caller owns the claim and must release it with atomic.StoreInt32(&m.resBusy, 0), typically
// deferred, once its resident-touching work is done.
func (m *Model) tryClaimResident() bool {
	if m.resident == nil {
		return false
	}
	if m.batcher != nil { // Batched decode: the exclusive claim waits out no one — it simply fails while a holder has a slot
		return m.batcher.ClaimExclusive(&m.resBusy)
	}
	return atomic.CompareAndSwapInt32(&m.resBusy, 0, 1)
}

// residentClaimWait bounds claimResidentSoon: long enough for a dropped request's last step or a short clip's turn to end, short
// beside the CPU media prefill it avoids.
const residentClaimWait = 2 * time.Second

// claimResidentSoon is tryClaimResident for a turn whose CPU fallback takes seconds: it retries until the claim is free,
// residentClaimWait has passed or ctx ends. The caller owns the claim on true, as with tryClaimResident.
func (m *Model) claimResidentSoon(ctx context.Context) bool {
	for end := time.Now().Add(residentClaimWait); ; {
		if m.tryClaimResident() {
			return true
		}
		if m.resident == nil || ctx.Err() != nil || time.Now().After(end) {
			return false
		}
		time.Sleep(2 * time.Millisecond)
	}
}

// generateInto is the shared prefill+decode loop behind Model.Generate and Session.Generate. It assumes cache already holds
// prompt[:prefillFrom] (0 for a fresh generation), prefills prompt[prefillFrom:] (always at least one token: the seed, whose
// last position's logits start the decode), then decodes up to maxTokens, streaming each id to out. It does not close out:
// the caller owns the channel so it can run post-generation bookkeeping (a Session reconciling its token list) before the
// consumer observes the close. commit, if non-nil, is called with each id once its forward has committed that position to
// the cache, the seam Session uses to track exactly what the cache holds. Terminal status lands on g.err.
// kvRowCeiling is the context size a CPU KV cache may grow to: the pinned or requested context when there is one, else the
// model's maximum positions (0 when neither is known).
func (m *Model) kvRowCeiling() int {
	if m.resCtxReq > 0 {
		return m.resCtxReq
	}
	return m.w.Cfg.MaxPositions
}
