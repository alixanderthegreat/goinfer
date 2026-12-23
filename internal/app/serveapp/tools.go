package serveapp

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"os"
	"slices"
	"strings"
	"time"

	"github.com/townsendmerino/goinfer/chat"
	"github.com/townsendmerino/goinfer/constrain"
	"github.com/townsendmerino/goinfer/internal/app/serveapp/wirecore"
)

var (
	toolUnionEnabled = os.Getenv("GOINFER_TOOL_UNION") != "0"
	toolUnionAuto    = toolUnionEnabled

	toAPICalls         = wirecore.ToAPICalls
	streamToolCalls    = wirecore.StreamToolCalls
	toolChoiceMode     = wirecore.ToolChoiceMode
	openAIUnionMode    = wirecore.OpenAIUnionMode
	forcedTool         = wirecore.ForcedTool
	endsWithToolResult = wirecore.EndsWithToolResult
)

func (s *server) handleChatTools(w http.ResponseWriter, r *http.Request, req chatReq, imgs []imageRef) {
	s.withModelFor(w, req.Model, req.KeepAlive, func(lm *loadedModel) { s.serveChatToolsWith(w, r, req, imgs, lm) })
}

// serveChatToolsWith runs one chat turn with tools declared, and with imgs, the images of its last message, when there are any.
func (s *server) serveChatToolsWith(w http.ResponseWriter, r *http.Request, req chatReq, imgs []imageRef, lm *loadedModel) {
	if lm.tmpl == nil || !lm.tmpl.SupportsTools() {
		writeErr(w, http.StatusBadRequest, "this model has no tool-calling template")
		return
	}
	if err := checkToolCount(len(req.Tools)); err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	if len(imgs) > 0 {
		if msg := lm.mediaRefusal(imgs); msg != "" {
			writeErr(w, http.StatusBadRequest, msg)
			return
		}
	}
	if err := lm.promptTooLargeForContext(chatInputBytes(req.Messages) + toolSchemaBytes(req.Tools)); err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	tools := make([]chat.Tool, len(req.Tools))
	for i, t := range req.Tools {
		tools[i] = t.ChatTool()
	}
	system, turns := messagesToTurnsFor(lm.tmpl, req.Messages)
	ts, terr := s.resolveThinkFor(lm, req.Think())
	if terr != nil {
		writeErr(w, http.StatusBadRequest, terr.Error())
		return
	}
	tm, tc := lm.openAIToolTurn(ts, req.ToolChoice, tools, turns)
	var gr genRequest
	var err error
	if len(imgs) > 0 {
		msgText, ordered := chatMediaText(req.Messages)
		vi, verr := lm.visionPromptN(tm, system, turns, tools, imgs, ordered, msgText)
		if verr != nil {
			writeErr(w, http.StatusBadRequest, verr.Error())
			return
		}
		gr, err = lm.prepare(req.Sampling, vi.IDs, false)
		gr.media = &vi
	} else {
		ns := requestNamespace(r)
		enc, eerr := lm.encodePromptIn(tm, system, turns, tools, nil, ns)
		if eerr != nil {
			writeEncodeErr(w, eerr)
			return
		}
		gr, err = lm.prepareTurn(req.Sampling, tm, system, turns, tools, enc, nil, ns)
	}
	if err != nil {
		writePrepareErr(w, err)
		return
	}
	if cerr := constrainForcedTool(lm, &gr, tc.forced, tc.named, tc.union, tools); cerr != nil {
		writeErr(w, http.StatusBadRequest, cerr.Error())
		return
	}
	if req.Stream && req.Logprobs { // the stream path has no logprobs field: refused, as on the text route
		writeErr(w, http.StatusBadRequest, "logprobs is not supported together with stream:true")
		return
	}
	if !lm.enter(w, r, textAdmission(gr), s.haltState) {
		return
	}
	defer lm.exit()
	id := "chatcmpl-" + reqID()
	gr.id = id
	created := time.Now().Unix()

	noEvict := gr.kvScopeFor(r.Context()).NoEvict
	var ss *sseWriter
	turnCtx := r.Context()
	var cancelTurn context.CancelFunc
	ensureSSE := func() {
		if ss == nil && req.Stream {
			ss, _ = sseStart(w)
		}
	}
	if req.Stream {
		if noEvict {
			if _, ok := w.(http.Flusher); !ok {
				writeErr(w, http.StatusInternalServerError, "streaming unsupported")
				return
			}
			turnCtx, cancelTurn = context.WithCancel(r.Context())
			defer cancelTurn()
		} else {
			var ok bool
			if ss, ok = sseStart(w); !ok {
				return
			}
		}
	}
	var onProse func(string)
	var rb strings.Builder
	if req.Stream {
		onProse = func(out string) {
			ensureSSE()
			sseSend(ss, chatChunk(id, created, lm.name, delta{Content: out}, nil))
			if noEvict && ss.Err() != nil {
				cancelTurn()
			}
		}
		s.routeThink(lm, &gr, tm, turns, ts, func(t string) {
			ensureSSE()
			sseSend(ss, chatChunk(id, created, lm.name, delta{ReasoningContent: t}, nil))
			if noEvict && ss.Err() != nil {
				cancelTurn()
			}
		})
	} else {
		s.routeThink(lm, &gr, tm, turns, ts, func(t string) { rb.WriteString(t) })
	}
	t, gerr := s.runToolTurn(turnCtx, lm, gr, tools, ss, onProse)
	if ss == nil && isKVNoEvictDeclined(gerr) {
		writeOpenAINoEvictDeclined(w)
		return
	}
	ensureSSE()
	if errors.Is(gerr, errProseDiverged) {
		sseErr(ss, gerr.Error())
		sseDone(ss)
		return
	}
	if gerr != nil {
		if ss != nil {
			if errors.Is(gerr, errNoForcedCall) {
				sendUsage(ss, gr.clock, req.StreamOptions, id, created, lm.name,
					newUsage(len(gr.promptIDs), t.nComp, t.reused))
			}
			sseErr(ss, "generation failed: "+gerr.Error())
			sseDone(ss)
			return
		}
		writeServerErr(w, "generation failed: "+gerr.Error())
		return
	}
	finish, nComp, reused := t.finish, t.nComp, t.reused
	if t.cancelReason != "" {
		if ss != nil {
			sseSend(ss, finishChunk(id, created, lm.name, finish, nil, false))
			sseSend(ss, map[string]any{"goinfer_cancelled": map[string]any{"id": id, "reason": t.cancelReason}})
			sendUsage(ss, gr.clock, req.StreamOptions, id, created, lm.name,
				newUsage(len(gr.promptIDs), nComp, reused))
			sseDone(ss)
			return
		}
		writeErr(w, statusCancelled, "generation cancelled: "+t.cancelReason)
		return
	}

	msg := map[string]any{"role": "assistant"}
	if len(t.calls) > 0 {
		msg["content"] = nil
		if t.lead != "" {
			msg["content"] = t.lead
		}
		msg["tool_calls"] = toAPICalls(t.calls)
		finish = "tool_calls"
	} else {
		msg["content"] = t.raw
	}
	if rb.Len() > 0 {
		msg["reasoning_content"] = rb.String()
	}
	choice := map[string]any{"index": 0, "message": msg, "finish_reason": finish}
	empty := emptyAnswerOf(gr, finish, t.stopHit, len(t.calls), nComp)
	if empty != nil {
		choice["goinfer_empty_answer"] = empty
	}
	if t.fromReasoning && len(t.calls) > 0 {
		choice[fromReasoningField] = true
	}
	if req.Logprobs {
		choice["logprobs"] = lm.logprobs(t.logprobs)
	}
	usagev := newUsage(len(gr.promptIDs), nComp, reused)

	if req.Stream {
		d := map[string]any{"role": "assistant"}
		if len(t.calls) > 0 {
			d["tool_calls"] = streamToolCalls(t.calls)
			if t.rest != "" {
				sseSend(ss, chatChunk(id, created, lm.name, delta{Content: t.rest}, nil))
			}
		} else {
			d["content"] = t.rest
		}
		sseSend(ss, map[string]any{"id": id, "object": "chat.completion.chunk", "created": created, "model": lm.name,
			"choices": []any{map[string]any{"index": 0, "delta": d, "finish_reason": nil}}})
		sseSend(ss, finishChunk(id, created, lm.name, finish, empty, t.fromReasoning && len(t.calls) > 0))
		sendUsage(ss, gr.clock, req.StreamOptions, id, created, lm.name, usagev)
		sseDone(ss)
		return
	}
	writeJSON(w, http.StatusOK, gr.clock.AddTurn(map[string]any{
		"id": id, "object": "chat.completion", "created": created, "model": lm.name,
		"choices": []any{choice}, "usage": usagev,
	}))
}

func toolsConstrainedFromStart(tm *chat.Template, forced *chat.Tool, namedForce bool, union string, tools []chat.Tool) bool {
	return wirecore.ToolsConstrainedFromStart(tm, forced, namedForce, union, tools, toolUnionEnabled)
}

// openAIToolChoice is what an OpenAI tool_choice decides for one turn: the tool forced from token 1 (wirecore.ForcedTool),
// whether the choice named it, and the union mode (wirecore.OpenAIUnionMode).
type openAIToolChoice struct {
	forced *chat.Tool
	named  bool
	union  string
}

// openAIToolTurn resolves toolChoice for a turn with thinking settings ts and returns the template to render it with:
// templateFor(ts), or its thinking-off form when a tool grammar governs the reply from token 1 (toolsConstrainedFromStart).
func (lm *loadedModel) openAIToolTurn(ts thinkSettings, toolChoice json.RawMessage, tools []chat.Tool, turns []chat.Turn) (*chat.Template, openAIToolChoice) {
	tm := lm.templateFor(ts)
	tc := openAIToolChoice{
		forced: forcedTool(toolChoice, tools, endsWithToolResult(turns), tm.ThinkingPossible()),
		named:  toolChoiceMode(toolChoice) == "function",
		union:  openAIUnionMode(toolChoice),
	}
	if toolsConstrainedFromStart(tm, tc.forced, tc.named, tc.union, tools) {
		tm = lm.constrainedToolTemplate(ts)
	}
	return tm, tc
}

func constrainForcedTool(lm *loadedModel, gr *genRequest, forced *chat.Tool, namedForce bool, union string, tools []chat.Tool) error {
	m, lazy, post, err := wirecore.BuildToolMasker(lm.tmpl, forced, namedForce, union, tools, toolUnionEnabled, toolUnionAuto, lm.cachedTokenBytes, slices.Concat(lm.eosIDs, lm.stopIDs))
	if err != nil {
		return err
	}
	if m != nil {
		gr.sp.LogitProcessor = m.Process
		gr.masker = m
	} else if lazy != nil {
		armLazy(lm, gr, lazy)
	}
	if post {
		gr.callPostCheck = true
	}
	return nil
}

func constrainToolUnion(lm *loadedModel, gr *genRequest, mode string, tools []chat.Tool) {
	_ = constrainForcedTool(lm, gr, nil, false, mode, tools)
}

func armLazy(lm *loadedModel, gr *genRequest, lazy *constrain.LazyMasker) {
	if gr.media == nil && (lm.spec || lm.blockSpec != nil || lm.mtpSpec != nil) { // an image turn's engine takes no lazy masker
		gr.lazy = lazy
		return
	}
	gr.sp.LogitProcessor = lazy.Process
	gr.sp.LogitProcessorGate = lazy.Gate
}

func forcedCallEnforcement(tm *chat.Template) string {
	return wirecore.ForcedCallEnforcement(tm, toolUnionEnabled)
}
