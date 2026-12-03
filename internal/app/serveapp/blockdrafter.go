package serveapp

import (
	"context"
	"fmt"
	"log"
	"runtime/debug"

	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/decoder/mtp"
)

// blockDrafter is an attached pretrained block drafter as the shell holds it. Assign one only through drafterOf.
type blockDrafter interface {
	GenerateStream(ctx context.Context, prompt []int, maxTokens int, sp decoder.SamplingParams) (<-chan int, *decoder.Generation, error)
}

var _ blockDrafter = (*decoder.BlockSpec)(nil)

// drafterOf is b as a blockDrafter: nil for a nil b.
func drafterOf(b *decoder.BlockSpec) blockDrafter {
	if b == nil {
		return nil
	}
	return b
}

// asBlockSpec is the *decoder.BlockSpec behind b, for the engine; nil for a nil or fake drafter.
func asBlockSpec(b blockDrafter) *decoder.BlockSpec {
	s, _ := b.(*decoder.BlockSpec)
	return s
}

// minDrafterWidth is the narrowest -drafter-width serve takes. The acceptance guard (decoder/blockspec.go:breakEvenTokensPerRound)
// stops drafting when a generation commits under 2.5 tokens a round, and a round of width w commits at most w, so under 4 it
// trips on many turns and they finish on plain decode (docs/measurements/sp2-35b-2026-10/README.md, Readings, "width amended").
const minDrafterWidth = 4

// attachBlockDrafter attaches an already-loaded block drafter (--drafter) to an already-loaded model, so requests can
// take the block-speculative path.
//
// The caller loads dw in loadDecoder before the target model, because drafter-aware sizing needs the drafter's byte
// footprint priced into Options.ExtraResidentBytes ahead of BuildResident. Taking
// the loaded value here means that pricing and this attach see the same weights, not two independent reads of one
// file.
//
// It fails startup rather than degrading silently: an operator who passed --drafter wants block drafting, and a wrong
// pairing or a backend that cannot host one should be a startup error seen once, not a fleet quietly serving at 1x.
// The one exception is a sampler the spec path does not support, a per-request property that falls back per request
// by design.
func attachBlockDrafter(lm *loadedModel, dw *decoder.DFlashDrafter, width int) error {
	if lm.model == nil || !lm.model.BlockSpecCapable() {
		return fmt.Errorf("this model has no resident GPU decode path that can host a block " +
			"drafter. Block drafting needs a resident GPU backend (--backend cuda) and a model " +
			"that actually resolved to it — check the startup banner for a residency decline")
	}
	spec, err := lm.model.NewBlockSpec(dw, dw.TargetLayerIDs())
	if err != nil {
		if decoder.ErrBlockSpecUnsupported(err) {
			return fmt.Errorf("backend cannot host a block drafter: %w", err)
		}
		return err
	}
	if err := spec.SetVerifyWidth(width); err != nil {
		return fmt.Errorf("--drafter-width %d: %w", width, err)
	}
	lm.blockSpec = drafterOf(spec)
	geo := dw.DrafterGeometry()
	// The resident holds its own copy now, and nothing reads the host one: drop it and hand the freed heap back to the OS.
	if err := dw.ReleaseHostWeights(); err != nil {
		log.Printf("block drafter for %q: closing its weights file after the upload: %v", lm.name, err)
	}
	debug.FreeOSMemory()
	log.Printf("block drafter attached to %q: %d layers, hidden %d, block %d, verify width %d, %d taps %v — "+
		"greedy requests take the speculative path, sampled ones fall back",
		lm.name, geo.Layers, geo.Hidden, dw.BlockSize(), spec.VerifyWidthInUse(), len(dw.TargetLayerIDs()), dw.TargetLayerIDs())
	return nil
}

// warnThinkingTemplate warns, and reports true, when a block drafter is attached and a reply to the served template can think
// (chat.Template.ThinkingPossible: the -thinking mode, or under -thinking template the checkpoint's own default). Block drafting is
// lossless, so a thinking-mode target returns correct responses at reduced speed and nothing in any log says why: the pretrained
// drafters are trained on non-thinking output, so acceptance falls sharply and --drafter can turn from a win into a loss. The
// runtime acceptance guard limits the harm, so this is a warning and not a refusal. Call it after lm.tmpl is set.
func warnThinkingTemplate(lm *loadedModel) bool {
	if lm.blockSpec == nil || lm.mtpDepth > 0 || !lm.tmpl.ThinkingPossible() {
		return false
	}
	log.Printf("WARNING: %q is served with thinking possible (-thinking %s). "+
		"Pretrained block drafters are trained on NON-thinking output, so acceptance roughly "+
		"halves (measured 5.76 -> 3.00 accepted/round on Qwen3-4B) and --drafter turns from a "+
		"~1.5x win into a ~0.8x loss. The runtime acceptance guard limits that to about "+
		"break-even, but you will not see the speedup. Serve with -thinking off to get it.",
		lm.name, lm.tmpl.ThinkMode())
	return true
}

// attachMTPHead attaches the model's own multi-token-prediction head (-mtp-depth) as its block drafter: the head drafts
// depth tokens per round and the target verifies them in one pass, on the path a --drafter takes. Unlike a pretrained
// drafter it learned from the target's own outputs, thinking included, so warnThinkingTemplate does not apply to it.
// It fails startup for the same reason attachBlockDrafter does: an operator who asked for drafting should not be served
// at 1x without a word.
func attachMTPHead(lm *loadedModel, depth int) error {
	if lm.model == nil || !lm.model.BlockSpecCapable() {
		return fmt.Errorf("this model has no resident GPU decode path that can host a block " +
			"drafter. Drafting with the MTP head needs a resident GPU backend (--backend cuda) and a model " +
			"that actually resolved to it — check the startup banner for a residency decline")
	}
	d, err := mtp.NewDrafter(lm.model.Weights(), depth)
	if err != nil {
		return err
	}
	spec, err := lm.model.NewBlockSpec(d, d.Taps())
	if err != nil {
		if decoder.ErrBlockSpecUnsupported(err) {
			return fmt.Errorf("backend cannot host the MTP head as a block drafter: %w", err)
		}
		return err
	}
	lm.blockSpec = drafterOf(spec)
	lm.mtpDepth = depth
	log.Printf("MTP head attached to %q as its block drafter: %d drafts per verify; greedy and sampled requests take the speculative path",
		lm.name, depth)
	return nil
}

// withKnob is k with name set to v, as a copy: Options.Knobs may be shared by every model a server loads.
func withKnob(k *decoder.Knobs, name, v string) *decoder.Knobs {
	out := decoder.Knobs{}
	if k != nil {
		for key, val := range *k {
			out[key] = val
		}
	}
	out[name] = v
	return &out
}
