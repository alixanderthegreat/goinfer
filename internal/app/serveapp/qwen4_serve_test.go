package serveapp

import (
	"bufio"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/chat"
	"github.com/townsendmerino/goinfer/internal/runtime/modelload"
)

const (
	qwen4ServeFixture = "../../../decoder/testdata/qwen4-moe-tiny"
	qwen4ServeTable   = "model.layers.1.ple.ple_embedding.ngram_embedding.weight"
)

// qwen4ServeTokenizer is a byte-level BPE small enough for the tiny Qwen4 fixture's 256-id vocabulary: printable ASCII, the
// byte-level space and newline, the Qwen4 protocol's control tokens and one merge.
func qwen4ServeTokenizer(t *testing.T) []byte {
	t.Helper()
	vocab := map[string]int{"Ġ": 0, "Ċ": 1}
	for c := '!'; c <= '~'; c++ {
		vocab[string(c)] = len(vocab)
	}
	var added []map[string]any
	for _, s := range []string{"<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>"} {
		id := len(vocab)
		vocab[s] = id
		added = append(added, map[string]any{"id": id, "content": s, "special": true})
	}
	vocab["hi"] = len(vocab)
	b, err := json.Marshal(map[string]any{
		"model":         map[string]any{"type": "BPE", "vocab": vocab, "merges": []string{"h i"}},
		"pre_tokenizer": map[string]any{"type": "ByteLevel", "add_prefix_space": false},
		"decoder":       map[string]any{"type": "ByteLevel"},
		"added_tokens":  added,
	})
	if err != nil {
		t.Fatal(err)
	}
	return b
}

// qwen4ServeCheckpoint lays the tiny Qwen4-MoE fixture out as the released checkpoint is: no tokenizer.json at the root, the
// Hugging Face tokenizer and the real chat template (from testdata/chat_think_goldens/qwen4.json) in tokenizer-compat/.
// The window is widened to 2048 positions. With sharded, the n-gram table is four ngram_embedding.shard_<k> row blocks, the released spelling, which the loader
// pages from the file (archparts.Qwen4PLEWeights.DiskShards) instead of copying.
func qwen4ServeCheckpoint(t *testing.T, sharded bool) string {
	t.Helper()
	dir := t.TempDir()
	raw, err := os.ReadFile(filepath.Join(qwen4ServeFixture, "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	var cfgMap map[string]any
	if err := json.Unmarshal(raw, &cfgMap); err != nil {
		t.Fatal(err)
	}
	cfgMap["max_position_embeddings"] = 2048 // a one-character-per-token tokenizer needs room for the tool declarations
	cfg, _ := json.Marshal(cfgMap)
	st, err := os.ReadFile(filepath.Join(qwen4ServeFixture, "model.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	if sharded {
		st = qwen4ShardTable(t, st, 4)
	}
	var golden struct {
		ChatTemplate string `json:"chat_template"`
	}
	raw, err = os.ReadFile("../../../testdata/chat_think_goldens/qwen4.json")
	if err != nil || json.Unmarshal(raw, &golden) != nil || golden.ChatTemplate == "" {
		t.Fatalf("the Qwen4 chat template golden: %v", err)
	}
	compat := filepath.Join(dir, "tokenizer-compat")
	if err := os.Mkdir(compat, 0o755); err != nil {
		t.Fatal(err)
	}
	for path, b := range map[string][]byte{
		filepath.Join(dir, "config.json"):              cfg,
		filepath.Join(dir, "model.safetensors"):        st,
		filepath.Join(compat, "tokenizer.json"):        qwen4ServeTokenizer(t),
		filepath.Join(compat, "chat_template.jinja"):   []byte(golden.ChatTemplate),
		filepath.Join(compat, "tokenizer_config.json"): []byte(`{"eos_token": "<|im_end|>", "pad_token": "<|endoftext|>", "bos_token": null}`),
	} {
		if err := os.WriteFile(path, b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	return dir
}

// qwen4ShardTable rewrites a safetensors file's header so the n-gram table is n equal row blocks named
// ngram_embedding.shard_<k>.weight; the payload does not move.
func qwen4ShardTable(t *testing.T, st []byte, n int) []byte {
	t.Helper()
	hl := binary.LittleEndian.Uint64(st[:8])
	var hdr map[string]json.RawMessage
	if err := json.Unmarshal(st[8:8+hl], &hdr); err != nil {
		t.Fatal(err)
	}
	var e struct {
		Dtype   string  `json:"dtype"`
		Shape   []int   `json:"shape"`
		Offsets []int64 `json:"data_offsets"`
	}
	if err := json.Unmarshal(hdr[qwen4ServeTable], &e); err != nil || len(e.Shape) != 2 || e.Shape[0]%n != 0 {
		t.Fatalf("%s: %s (%v)", qwen4ServeTable, hdr[qwen4ServeTable], err)
	}
	delete(hdr, qwen4ServeTable)
	rows := e.Shape[0] / n
	step := (e.Offsets[1] - e.Offsets[0]) / int64(n)
	for k := range n {
		lo := e.Offsets[0] + int64(k)*step
		b, _ := json.Marshal(map[string]any{"dtype": e.Dtype, "shape": []int{rows, e.Shape[1]}, "data_offsets": []int64{lo, lo + step}})
		hdr[fmt.Sprintf("model.layers.1.ple.ple_embedding.ngram_embedding.shard_%d.weight", k)] = b
	}
	nh, err := json.Marshal(hdr)
	if err != nil {
		t.Fatal(err)
	}
	for len(nh)%8 != 0 {
		nh = append(nh, ' ')
	}
	out := binary.LittleEndian.AppendUint64(nil, uint64(len(nh)))
	return append(append(out, nh...), st[8+hl:]...)
}

// qwen4Serve starts goinfer-serve's in-process handler on dir behind a real HTTP listener and returns its URL, the model
// and the server.
func qwen4Serve(t *testing.T, dir string) (string, *loadedModel, *server) {
	t.Helper()
	h, closer, err := NewHandler([]string{"-model", "tiny=" + dir, "-backend", "cpu", "-quant", "int4"})
	if err != nil {
		t.Fatalf("NewHandler: %v", err)
	}
	ts := httptest.NewServer(h)
	t.Cleanup(func() { ts.Close(); closer.Close() })
	srv := closer.(*handlerCloser).srv
	lm := srv.models["tiny"]
	if lm == nil {
		t.Fatal("no model named tiny")
	}
	return ts.URL, lm, srv
}

func qwen4Post(t *testing.T, url string, body map[string]any) []map[string]any {
	t.Helper()
	b, _ := json.Marshal(body)
	resp, err := http.Post(url+"/v1/chat/completions", "application/json", strings.NewReader(string(b)))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		raw, _ := io.ReadAll(resp.Body)
		t.Fatalf("chat completion: %d %s", resp.StatusCode, raw)
	}
	if s, _ := body["stream"].(bool); !s {
		var m map[string]any
		if err := json.NewDecoder(resp.Body).Decode(&m); err != nil {
			t.Fatal(err)
		}
		return []map[string]any{m}
	}
	var out []map[string]any
	sc := bufio.NewScanner(resp.Body)
	for sc.Scan() {
		if d, ok := strings.CutPrefix(sc.Text(), "data: "); ok && d != "[DONE]" {
			var m map[string]any
			if err := json.Unmarshal([]byte(d), &m); err != nil {
				t.Fatalf("SSE data %q: %v", d, err)
			}
			out = append(out, m)
		}
	}
	return out
}

// choice0 is a non-streamed response's first choice and its message.
func choice0(t *testing.T, resp map[string]any) (choice, msg map[string]any) {
	t.Helper()
	cs, _ := resp["choices"].([]any)
	if len(cs) != 1 {
		t.Fatalf("choices: %v", resp)
	}
	choice, _ = cs[0].(map[string]any)
	msg, _ = choice["message"].(map[string]any)
	return choice, msg
}

// Serving a Qwen4-MoE directory keeps its n-gram table. The released checkpoint's table is sharded and pages from the
// safetensors files, which a .giw sidecar cannot carry: serve loads the directory directly, the table stays paged from the
// source, and greedy replies equal those of the same weights with the table copied whole into memory. The load plan
// serve's own config gives (the one /admin/fit reports) is the directory itself, not a sidecar: without the direct route
// serve tries a .giw transcode first, and keeps the table only if that build fails.
func TestServe_qwen4PagedTableLoadsDirect(t *testing.T) {
	req := map[string]any{"model": "tiny", "max_tokens": 12, "temperature": 0, "chat_template_kwargs": map[string]any{"enable_thinking": false},
		"messages": []any{map[string]any{"role": "user", "content": "hi there"}}}
	reply := func(dir string) (string, *loadedModel, *server) {
		url, lm, srv := qwen4Serve(t, dir)
		_, msg := choice0(t, qwen4Post(t, url, req)[0])
		content, _ := msg["content"].(string)
		return content, lm, srv
	}
	whole, _, _ := reply(qwen4ServeCheckpoint(t, false))
	dir := qwen4ServeCheckpoint(t, true)
	paged, lm, srv := reply(dir)

	c := srv.cfg
	spec := modelSpec{path: dir}
	plan, err := modelload.Plan(modelload.Request{Spec: dir, Opts: spec.options(&c), DirectLoad: c.load.DirectLoad, ExplicitQuant: spec.explicitQuant(&c)})
	if err != nil || plan.LoadPath != dir || plan.Build != "" {
		t.Errorf("serve's load plan for the Qwen4 directory: load %q, build %q (%v); want the directory itself and no .giw", plan.LoadPath, plan.Build, err)
	}

	ple := lm.model.Weights().Arch.Qwen4Head.Layers[1].PLE
	if ple == nil || len(ple.DiskShards) != 4 || ple.NgramTable != nil {
		t.Fatalf("the served n-gram table: %d paged blocks, %d values in memory; want the 4 blocks paged from the source", len(ple.DiskShards), len(ple.NgramTable))
	}
	for _, pat := range []string{filepath.Join(dir, "*.giw"), dir + "*.giw"} {
		if m, _ := filepath.Glob(pat); len(m) > 0 {
			t.Errorf("serve built a sidecar for the Qwen4 directory: %v", m)
		}
	}
	if whole == "" || paged != whole {
		t.Errorf("greedy reply with the paged table %q, with the table in memory %q; want equal and non-empty", paged, whole)
	}
}

// A chat request with tools, as an agent client sends it (two of them: serve forces the call of a lone tool, and with it
// turns thinking off, for every family), through the real handlers on the tiny Qwen4-MoE model: the
// prompt is the Qwen4 protocol's (the effort line, the tool declarations, the open think block), the reply's reasoning
// is split from its answer, and a reply in the protocol's XML call form comes back as OpenAI tool_calls with the
// arguments typed by the declared schema, streamed and not; the tool result goes back as a "tool" turn.
func TestServe_qwen4ChatWithTools(t *testing.T) {
	url, lm, _ := qwen4Serve(t, qwen4ServeCheckpoint(t, true))
	if lm.tmpl.Name() != "qwen4" || !lm.tmpl.UsesNativeTools() {
		t.Fatalf("served template %q (native tools %v), want qwen4", lm.tmpl.Name(), lm.tmpl.UsesNativeTools())
	}
	tool := map[string]any{"type": "function", "function": map[string]any{"name": "get_weather", "description": "Weather for a city",
		"parameters": map[string]any{"type": "object", "properties": map[string]any{
			"city": map[string]any{"type": "string"}, "days": map[string]any{"type": "integer"}}, "required": []string{"city"}}}}
	search := map[string]any{"type": "function", "function": map[string]any{"name": "search", "description": "Search the web",
		"parameters": map[string]any{"type": "object", "properties": map[string]any{"query": map[string]any{"type": "string"}}}}}
	user := []any{map[string]any{"role": "system", "content": "Be brief."}, map[string]any{"role": "user", "content": "Weather in Paris?"}}
	body := func(msgs []any, stream bool) map[string]any {
		return map[string]any{"model": "tiny", "max_tokens": 200, "temperature": 0, "stream": stream, "tools": []any{tool, search}, "messages": msgs}
	}
	chatTools := []chat.Tool{{Name: "get_weather", Description: "Weather for a city",
		Parameters: json.RawMessage(`{"properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"],"type":"object"}`)},
		{Name: "search", Description: "Search the web", Parameters: json.RawMessage(`{"properties":{"query":{"type":"string"}},"type":"object"}`)}}
	wantPrompt := func(turns []chat.Turn) []int {
		ids, err := lm.tk.EncodeSegments(chat.Qwen4().RenderToolsSegments("Be brief.", turns, chatTools), false)
		if err != nil {
			t.Fatal(err)
		}
		return ids
	}
	userTurn := []chat.Turn{{Role: "user", Content: "Weather in Paris?"}}

	// The model itself: a 200 with the response shape, and a prompt the length of the Qwen4 rendering.
	resp := qwen4Post(t, url, body(user, false))[0]
	choice, msg := choice0(t, resp)
	usage, _ := resp["usage"].(map[string]any)
	if resp["object"] != "chat.completion" || msg["role"] != "assistant" || usage["completion_tokens"].(float64) < 1 ||
		int(usage["prompt_tokens"].(float64)) != len(wantPrompt(userTurn)) || !slices.Contains([]any{"stop", "length", "tool_calls"}, choice["finish_reason"]) {
		t.Fatalf("model reply: %v", resp)
	}

	// A scripted reply in the protocol's form, through the same handlers: reasoning, an answer, and one call.
	var prompts [][]int
	lm.onScripted = func(ids []int) { prompts = append(prompts, slices.Clone(ids)) }
	lm.fakeEngine = scriptedEngine{lm}
	script := "The user wants weather.</think>Checking.<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n" +
		"<parameter=days>\n3\n</parameter>\n</function>\n</tool_call><|im_end|>"
	ids, err := lm.tk.EncodeSegments([]chat.Segment{{Text: script, Special: true}}, false)
	if err != nil {
		t.Fatal(err)
	}
	lm.scripted = ids

	choice, msg = choice0(t, qwen4Post(t, url, body(user, false))[0])
	calls, _ := msg["tool_calls"].([]any)
	if len(calls) != 1 || choice["finish_reason"] != "tool_calls" || msg["reasoning_content"] != "The user wants weather." {
		t.Fatalf("scripted reply: %v", choice)
	}
	call, _ := calls[0].(map[string]any)
	fn, _ := call["function"].(map[string]any)
	if call["type"] != "function" || call["id"] == "" || fn["name"] != "get_weather" || fn["arguments"] != `{"city":"Paris","days":3}` {
		t.Errorf("tool call: %v", call)
	}
	if len(prompts) != 1 || !slices.Equal(prompts[0], wantPrompt(userTurn)) {
		t.Errorf("the prompt served is not the Qwen4 rendering of the request")
	}

	var reasoning strings.Builder
	var streamed []any
	finish := ""
	for _, ev := range qwen4Post(t, url, body(user, true)) {
		cs, _ := ev["choices"].([]any)
		if len(cs) == 0 {
			continue
		}
		c, _ := cs[0].(map[string]any)
		d, _ := c["delta"].(map[string]any)
		if r, ok := d["reasoning_content"].(string); ok {
			reasoning.WriteString(r)
		}
		if tc, ok := d["tool_calls"].([]any); ok {
			streamed = append(streamed, tc...)
		}
		if f, ok := c["finish_reason"].(string); ok && f != "" {
			finish = f
		}
	}
	if reasoning.String() != "The user wants weather." || finish != "tool_calls" || len(streamed) == 0 ||
		!strings.Contains(fmt.Sprint(streamed), "get_weather") {
		t.Errorf("stream: reasoning %q, finish %q, tool_calls %v", reasoning.String(), finish, streamed)
	}

	// The next turn: the client replays the call (with its reasoning) and the tool's result.
	id, _ := call["id"].(string)
	next := append(slices.Clone(user),
		map[string]any{"role": "assistant", "content": "Checking.", "reasoning_content": "The user wants weather.", "tool_calls": []any{call}},
		map[string]any{"role": "tool", "tool_call_id": id, "content": `{"temp": 21}`})
	prompts = nil
	qwen4Post(t, url, body(next, false))
	want := wantPrompt(append(slices.Clone(userTurn),
		chat.Turn{Role: "assistant", Content: "Checking.", Reasoning: "The user wants weather.",
			ToolCalls: []chat.ToolCall{{ID: id, Name: "get_weather", Arguments: json.RawMessage(`{"city":"Paris","days":3}`)}}},
		chat.Turn{Role: "tool", Content: `{"temp": 21}`, ToolCallID: id, ToolName: "get_weather"}))
	if len(prompts) != 1 || !slices.Equal(prompts[0], want) {
		got := ""
		if len(prompts) == 1 {
			got, _ = lm.tk.Decode(prompts[0])
		}
		wantText, _ := lm.tk.Decode(want)
		t.Errorf("tool-result turn: served prompt\n%q\nwant\n%q", got, wantText)
	}
}
