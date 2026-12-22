package serveapp

import (
	"context"
	"github.com/townsendmerino/goinfer/internal/app/serveapp/jobs"

	"github.com/townsendmerino/goinfer/internal/runtime/scheduler"
)

// admissionRecord is a waiter's scheduler.Record: its prompt token ids, and the id position() names it by (a job's id;
// "" for requests nothing will ask about).
type admissionRecord struct {
	promptIDs []int
	id        string
	clock     *jobs.TurnClock // the turn's clock: tryEnter stamps its queue entry and its admission; nil for none
	// shares is a text generation's turn, which shares the model with the others it admits. Any other turn (an image or audio
	// turn, a rerank, a system-one call) takes every turn on a resident serving several generations (loadedModel.wholeTurns): it
	// claims the resident whole, and under the batcher that claim fails while another generation holds it.
	shares bool
}

// textAdmission is a generation's admission record: a text turn shares the model, a turn with media does not.
func textAdmission(gr genRequest) admissionRecord {
	return admissionRecord{promptIDs: gr.promptIDs, clock: gr.clock, shares: gr.media == nil}
}

// admission is the model's turn granter, scheduler.Admission (FIFO, context-aware, -max-concurrent wide), with the
// lowercase methods this package calls. The zero value is ready to use and admits one.
type admission struct {
	scheduler.Admission
}

func (a *admission) setCap(n int) { a.SetCap(n) }

func (a *admission) load() int { return a.Load() }

func (a *admission) enter(ctx context.Context, rec admissionRecord) bool {
	return a.Enter(ctx, scheduler.Record{PromptIDs: rec.promptIDs, ID: rec.id})
}

func (a *admission) position(id string) (place, waiting int, running, ok bool) { return a.Position(id) }

func (a *admission) release() { a.Release() }
