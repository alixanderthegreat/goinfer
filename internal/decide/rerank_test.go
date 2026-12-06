package decide

import (
	"context"
	"math"
	"strings"
	"testing"
)

// rerankTok is fakeTok that can render a system message, with "no" and "yes" as single tokens; it keeps the last
// system and user messages it rendered.
type rerankTok struct {
	fakeTok
	system, user *string
}

func (r rerankTok) EncodeChatSystem(system, user string) ([]int, error) {
	*r.system, *r.user = system, user
	return []int{4, 5, 6, 7, 8}, nil
}

func newRerankTok() rerankTok {
	f := newFake()
	f.ids["no"], f.ids["yes"] = 60, 61
	var s, u string
	return rerankTok{fakeTok: f, system: &s, user: &u}
}

func TestValidate_rerank(t *testing.T) {
	if err := Validate(Request{Kind: KindRerank, State: "q", Question: "a passage", Options: RerankOptions}); err != nil {
		t.Errorf("a rerank request: %v", err)
	}
	for _, r := range []Request{
		{Kind: KindRerank, State: "q", Question: "p", Options: []string{"yes", "no"}}, // the order is fixed
		{Kind: KindRerank, State: "q", Question: "  ", Options: RerankOptions},        // no passage
		{Kind: KindRerank, State: "q", Question: "p", Options: RerankOptions, Permute: 2},
	} {
		if Validate(r) == nil {
			t.Errorf("%+v validated", r)
		}
	}
}

// TestDecide_rerank: the reranker's own prompt - its system message, then the instruction, query and passage - and
// the relevance as P(yes) over yes and no alone.
func TestDecide_rerank(t *testing.T) {
	tok := newRerankTok()
	logits := make([]float32, 64)
	logits[tok.ids["yes"]], logits[tok.ids["no"]] = float32(math.Log(3)), 0 // p(yes) = 3/4
	logits[tok.ids["true"]] = 100                                           // another label takes no mass
	var seen []int
	d, err := New(tok, func(_ context.Context, ids []int) ([]float32, error) { seen = ids; return logits, nil }, Options{})
	if err != nil {
		t.Fatal(err)
	}
	r, err := d.Decide(context.Background(), Request{Kind: KindRerank, State: "where is the jobber's draft held?", Question: "func Draft(...)", Options: RerankOptions, Instruct: "judge code"})
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(r.Distribution[1]-0.75) > 1e-6 || r.Decision != "yes" {
		t.Errorf("distribution %v, decision %q", r.Distribution, r.Decision)
	}
	if *tok.system != RerankSystem || *tok.user != "<Instruct>: judge code\n<Query>: where is the jobber's draft held?\n<Document>: func Draft(...)" {
		t.Errorf("system %q\nuser %q", *tok.system, *tok.user)
	}
	if len(seen) != 5 {
		t.Errorf("prefilled %v; want the system-chat prompt", seen)
	}
	d.Decide(context.Background(), Request{Kind: KindRerank, State: "q", Question: "p", Options: RerankOptions}) //nolint:errcheck
	if !strings.HasPrefix(*tok.user, "<Instruct>: "+DefaultRerankInstruct+"\n") {
		t.Errorf("no instruct: %q", *tok.user)
	}
}

// TestRerank_refusedWhereItCannotRun: a tokenizer without single-token yes/no, or one that can't render a system
// message, refuses rerank and only rerank; a decision head never reranks.
func TestRerank_refusedWhereItCannotRun(t *testing.T) {
	prefill := func(context.Context, []int) ([]float32, error) { return make([]float32, 64), nil }
	req := Request{Kind: KindRerank, State: "q", Question: "p", Options: RerankOptions}

	plain := newFake() // no "no"/"yes" ids: they encode to three tokens
	d, err := New(plain, prefill, Options{})
	if err != nil {
		t.Fatalf("a tokenizer without yes/no should still build a decider: %v", err)
	}
	if err := d.Validate(req); err == nil || !strings.Contains(err.Error(), "single token") {
		t.Errorf("no yes/no labels: %v", err)
	}
	if err := d.Validate(Request{Kind: KindNoul, Options: noulOptions}); err != nil {
		t.Errorf("noul on the same decider: %v", err)
	}

	noSystem := newFake()
	noSystem.ids["no"], noSystem.ids["yes"] = 60, 61
	d, _ = New(noSystem, prefill, Options{})
	if err := d.Validate(req); err == nil || !strings.Contains(err.Error(), "system message") {
		t.Errorf("no system rendering: %v", err)
	}

	d = &Decider{tok: newRerankTok(), head: &Head{}, label: map[string]int{"no": 60, "yes": 61}}
	if err := d.Validate(req); err == nil || !strings.Contains(err.Error(), "cannot rerank") {
		t.Errorf("a head: %v", err)
	}
}

// TestDecideMany_rerankSharesTheQuery: a search's passages go to the many-prompt hook in one call, each with the
// query ahead of it.
func TestDecideMany_rerankSharesTheQuery(t *testing.T) {
	tok := newRerankTok()
	var users []string
	tok2 := rerankTokRecorder{rerankTok: tok, users: &users}
	logits := make([]float32, 64)
	calls := 0
	d, err := New(tok2, func(context.Context, []int) ([]float32, error) { return logits, nil },
		Options{PrefillMany: func(_ context.Context, prompts [][]int) ([][]float32, error) {
			calls++
			out := make([][]float32, len(prompts))
			for i := range out {
				out[i] = logits
			}
			return out, nil
		}})
	if err != nil {
		t.Fatal(err)
	}
	var reqs []Request
	for _, p := range []string{"first passage", "second passage", "third passage"} {
		reqs = append(reqs, Request{Kind: KindRerank, State: "the query", Question: p, Options: RerankOptions})
	}
	res, err := d.DecideMany(context.Background(), reqs)
	if err != nil || len(res) != 3 || calls != 1 {
		t.Fatalf("results %d, many-prompt calls %d, %v", len(res), calls, err)
	}
	for i, u := range users {
		if !strings.Contains(u, "<Query>: the query\n<Document>: ") {
			t.Errorf("prompt %d: %q", i, u)
		}
	}
}

type rerankTokRecorder struct {
	rerankTok
	users *[]string
}

func (r rerankTokRecorder) EncodeChatSystem(system, user string) ([]int, error) {
	*r.users = append(*r.users, user)
	return r.rerankTok.EncodeChatSystem(system, user)
}
