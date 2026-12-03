package residency

import (
	"github.com/townsendmerino/goinfer/decoder/resident"
	"github.com/townsendmerino/goinfer/internal/runtime/kvmgr"
)

// SpecCut is a prefill mark a block-drafting prefill honours: the prompt's rows before Q run as a pass of their own, then At(Q)
// keeps the state there (specdecode.Cut is the same type).
type SpecCut = struct {
	Q  int
	At func(pos int)
}

// AcquireSpec binds the resident KV slot for a block-drafting generation of prompt as AcquireIn does for a plain one, restoring a
// snapshot or a recurrent checkpoint the scope lets it score, and returns how many leading tokens the generation may skip and the
// cuts its prefill makes so the next turn finds a snapshot where it parts from this one (KVPrefillMark).
//
// The drafter's context must cover what is skipped: headSynced reports whether it was last fed on this resident, and headHeld is the
// sequence it holds. When it does not cover the reuse, a drafter that kept its own context of prompt[:reuse] (resident.DrafterSnapshotter,
// rd) puts that back; otherwise the reuse is cut back to what it holds, or, on a model with recurrent state, which cannot be continued
// from an earlier position than it was restored at, to a cold prefill.
func (h *Host) AcquireSpec(prompt []int, sc KVScope, headSynced bool, headHeld []int, rd any) (reuse int, cuts []SpecCut) {
	sc = ScopeWithCheckpoint(sc, h.RecurrentCheckpointer() != nil)
	acq := h.AcquireIn(prompt, nil, 0, nil, sc)
	reuse = acq.Reuse
	ds, keeps := rd.(resident.DrafterSnapshotter)
	if held := kvmgr.CommonPrefixLen(headHeld, prompt); (!headSynced || held < reuse) && !(keeps && reuse > 0 && ds.RestoreContext(prompt, reuse)) {
		reuse = held
		if !headSynced || h.hasRecurrentState() {
			reuse = 0
		}
	}
	h.ForgetIDs()
	for mk := h.KVPrefillMark(acq.Slot, prompt, reuse, 0, sc, &acq); mk != nil; mk = mk.Pre {
		if mk.Cut && mk.Q > reuse && mk.Q < len(prompt)-1 {
			cuts = append([]SpecCut{{Q: mk.Q, At: mk.At}}, cuts...)
		}
	}
	return reuse, cuts
}
