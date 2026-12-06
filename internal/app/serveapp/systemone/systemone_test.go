package systemone

import (
	"encoding/json"
	"math"
	"testing"

	"github.com/townsendmerino/goinfer/internal/clef"
	"github.com/townsendmerino/goinfer/internal/decide"
)

func TestParseRequestAndClefAnswer(t *testing.T) {
	items, err := ParseRequest(
		json.RawMessage(`"ticket: refund"`),
		json.RawMessage(`{"q1":{"type":"choice","instructions":"pick","criteria":{"b":"second","a":"first"}}}`),
	)
	if err != nil || len(items) != 1 || len(items[0].Names) != 2 || items[0].Names[0] != "b" {
		t.Fatalf("ParseRequest = %+v, %v", items, err)
	}
	if math.Abs(Confidence(0.8, 3)-0.7) > 1e-9 {
		t.Fatalf("Confidence(0.8, 3) = %v, want 0.7", Confidence(0.8, 3))
	}
	ans, err := ClefAnswer(
		ClefQuestion{Name: "q", Typ: "choice", Keys: []string{"b", "a"}},
		clef.Answer{ID: "q", Options: []string{"a", "b"}, Probs: []float64{0.5, 0.5}},
	)
	if err != nil || ans.(map[string]any)["choice"] != "b" {
		t.Fatalf("ClefAnswer = %+v, %v", ans, err)
	}
}

// TestParseQuestion_rerank: a rerank question's instructions are the passage and its criteria the optional task; the
// answer is the passage's relevance.
func TestParseQuestion_rerank(t *testing.T) {
	it, err := ParseQuestion("p1", "where is the draft held?", json.RawMessage(`{"type":"rerank","instructions":"func Draft(...)","criteria":"judge code"}`))
	if err != nil {
		t.Fatal(err)
	}
	if it.Req.Kind != decide.KindRerank || it.Req.Question != "func Draft(...)" || it.Req.Instruct != "judge code" || len(it.Req.Options) != 2 {
		t.Errorf("item %+v", it.Req)
	}
	if _, err := ParseQuestion("p2", "q", json.RawMessage(`{"type":"rerank","instructions":"p"}`)); err != nil {
		t.Errorf("no criteria: %v", err)
	}
	if _, err := ParseQuestion("p3", "q", json.RawMessage(`{"type":"rerank","instructions":"p","criteria":{"x":1}}`)); err == nil {
		t.Error("criteria that isn't a string")
	}
	a, _ := json.Marshal(Answer(it, decide.Result{Distribution: []float64{0.2, 0.8}}))
	if string(a) != `{"relevance":0.8,"type":"rerank"}` {
		t.Errorf("answer %s", a)
	}
}
