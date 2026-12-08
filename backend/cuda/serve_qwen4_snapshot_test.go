//go:build cuda && goinfer_testhooks

package cuda

import (
	"bufio"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/internal/app/serveapp"
)

// qwen4SnapServeCheckpoint is the tiny Qwen4-MoE fixture in the layout the CUDA loader reads (qwen4RelayoutMicroCUDA), its window
// widened to 8192 positions, with a byte-level tokenizer small enough for its 256-id vocabulary and the Qwen4 chat template, so serve's
// handlers run on it end to end.
func qwen4SnapServeCheckpoint(t *testing.T) string {
	t.Helper()
	const src = "../../decoder/testdata/qwen4_moe-tiny"
	if _, err := os.Stat(src + "/model.safetensors"); err != nil {
		t.Skipf("no qwen4_moe fixture at %s: %v", src, err)
	}
	dir := t.TempDir()
	if err := qwen4RelayoutMicroCUDA(src, dir); err != nil {
		t.Fatal(err)
	}
	var cfg map[string]any
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil || json.Unmarshal(raw, &cfg) != nil {
		t.Fatalf("config.json: %v", err)
	}
	cfg["max_position_embeddings"] = 8192
	var golden struct {
		ChatTemplate string `json:"chat_template"`
	}
	raw, err = os.ReadFile("../../testdata/chat_think_goldens/qwen4.json")
	if err != nil || json.Unmarshal(raw, &golden) != nil || golden.ChatTemplate == "" {
		t.Fatalf("the Qwen4 chat template golden: %v", err)
	}
	vocab := map[string]int{"Ġ": 0, "Ċ": 1}
	for c := '!'; c <= '~'; c++ {
		vocab[string(c)] = len(vocab)
	}
	var added []map[string]any
	for _, s := range []string{"<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>"} {
		vocab[s] = len(vocab)
		added = append(added, map[string]any{"id": vocab[s], "content": s, "special": true})
	}
	vocab["hi"] = len(vocab) // one merge: a vocabulary with none loads decode-only
	tok, _ := json.Marshal(map[string]any{
		"model":         map[string]any{"type": "BPE", "vocab": vocab, "merges": []string{"h i"}},
		"pre_tokenizer": map[string]any{"type": "ByteLevel", "add_prefix_space": false},
		"decoder":       map[string]any{"type": "ByteLevel"},
		"added_tokens":  added,
	})
	conf, _ := json.Marshal(cfg)
	compat := filepath.Join(dir, "tokenizer-compat")
	if err := os.Mkdir(compat, 0o755); err != nil {
		t.Fatal(err)
	}
	for path, b := range map[string][]byte{
		filepath.Join(dir, "config.json"):              conf,
		filepath.Join(compat, "tokenizer.json"):        tok,
		filepath.Join(compat, "chat_template.jinja"):   []byte(golden.ChatTemplate),
		filepath.Join(compat, "tokenizer_config.json"): []byte(`{"eos_token": "<|im_end|>", "pad_token": "<|endoftext|>", "bos_token": null}`),
	} {
		if err := os.WriteFile(path, b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	return dir
}

// qwen4SnapReply is one streamed chat completion as a client reads it: the text it received, the error event if any, and the usage.
type qwen4SnapReply struct {
	text, err             string
	completion, hostReuse int
}

// qwen4SnapServer is serve's in-process handler on dir behind a real HTTP listener, one CUDA slot, with prefix snapshots on.
type qwen4SnapServer struct {
	url   string
	close func()
}

func newQwen4SnapServer(t *testing.T, dir string) *qwen4SnapServer {
	t.Helper()
	h, closer, err := serveapp.NewHandler([]string{"-model", "tiny=" + dir, "-backend", "cuda", "-quant", "int4", "-ctx", "4096",
		"-kv-sessions", "1", "-kv-host-bytes", "256M", "-log-requests"})
	if err != nil {
		t.Fatalf("NewHandler: %v", err)
	}
	ts := httptest.NewServer(h)
	return &qwen4SnapServer{url: ts.URL, close: func() { ts.Close(); _ = closer.Close() }}
}

// chat streams a greedy chat completion of msgs, thinking off, and returns what the client received.
func (s *qwen4SnapServer) chat(t *testing.T, msgs []any) qwen4SnapReply {
	t.Helper()
	b, _ := json.Marshal(map[string]any{"model": "tiny", "max_tokens": 24, "temperature": 0, "stream": true,
		"stream_options": map[string]any{"include_usage": true}, "chat_template_kwargs": map[string]any{"enable_thinking": false}, "messages": msgs})
	resp, err := http.Post(s.url+"/v1/chat/completions", "application/json", strings.NewReader(string(b)))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		raw, _ := io.ReadAll(resp.Body)
		return qwen4SnapReply{err: resp.Status + ": " + string(raw)}
	}
	var r qwen4SnapReply
	var text strings.Builder
	sc := bufio.NewScanner(resp.Body)
	for sc.Scan() {
		d, ok := strings.CutPrefix(sc.Text(), "data: ")
		if !ok || d == "[DONE]" {
			continue
		}
		var ev struct {
			Error   *struct{ Message string } `json:"error"`
			Choices []struct {
				Delta struct {
					Content          string `json:"content"`
					ReasoningContent string `json:"reasoning_content"`
				} `json:"delta"`
			} `json:"choices"`
			Usage *struct {
				CompletionTokens int `json:"completion_tokens"`
				PrefillReuse     *struct {
					HostTokens int `json:"host_tokens"`
				} `json:"prefill_reuse"`
			} `json:"usage"`
		}
		if err := json.Unmarshal([]byte(d), &ev); err != nil {
			t.Fatalf("SSE data %q: %v", d, err)
		}
		if ev.Error != nil {
			r.err = ev.Error.Message
		}
		for _, c := range ev.Choices {
			text.WriteString(c.Delta.ReasoningContent + c.Delta.Content)
		}
		if u := ev.Usage; u != nil {
			r.completion = u.CompletionTokens
			if u.PrefillReuse != nil {
				r.hostReuse = u.PrefillReuse.HostTokens
			}
		}
	}
	r.text = text.String()
	return r
}

// TestServe_qwen4SnapshotRestoreAfterOtherConversations runs, through serve's HTTP handlers on one CUDA device, conversation A (long
// enough for a message-boundary prefix snapshot), two other conversations in the one slot, then A's next turn, which restores the
// snapshot. The reply must be a real one, byte for byte what a fresh server answers to the same messages, and served from the snapshot
// (its usage counts host-restored tokens), not from an error or a cold re-prefill. A restore the resident cannot continue from shows
// as a 200 whose stream carries an error event and no tokens.
func TestServe_qwen4SnapshotRestoreAfterOtherConversations(t *testing.T) {
	requireCUDADevice(t)
	dir := qwen4SnapServeCheckpoint(t)
	var long strings.Builder
	for i := 0; long.Len() < 2400; i++ {
		long.WriteString([]string{"alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta"}[(i*5+i/3)%8])
		long.WriteString([]string{" ", ", ", ". ", "\n"}[i%4])
	}
	user := func(s string) any { return map[string]any{"role": "user", "content": s} }
	asst := func(s string) any { return map[string]any{"role": "assistant", "content": s} }
	a1 := []any{user(long.String()), asst("Noted."), user("What is the first word?")}

	// A fresh server's replies: A's first turn, then A's second turn sent cold.
	fresh := newQwen4SnapServer(t, dir)
	r1 := fresh.chat(t, a1)
	if r1.err != "" || r1.completion == 0 {
		fresh.close()
		t.Fatalf("A's first turn on a fresh server: %+v", r1)
	}
	a2 := append(append([]any{}, a1...), asst(r1.text), user("And the last one?"))
	fresh.close()
	fresh = newQwen4SnapServer(t, dir)
	want := fresh.chat(t, a2)
	fresh.close()
	if want.err != "" || want.completion == 0 {
		t.Fatalf("A's second turn on a fresh server: %+v", want)
	}

	s := newQwen4SnapServer(t, dir)
	defer s.close()
	if got := s.chat(t, a1); got.text != r1.text || got.err != "" {
		t.Fatalf("A's first turn: %+v, a fresh server's %+v", got, r1)
	}
	var b strings.Builder
	for b.Len() < 846 {
		b.WriteString("Summarize this line of text for me please. ")
	}
	for _, m := range [][]any{{user(b.String())}, {user("Say hi.")}} {
		if r := s.chat(t, m); r.err != "" || r.completion == 0 {
			t.Fatalf("another conversation: %+v", r)
		}
	}
	got := s.chat(t, a2)
	t.Logf("A's second turn after two other conversations: %d tokens, %d restored from host, error %q; a fresh server: %d tokens",
		got.completion, got.hostReuse, got.err, want.completion)
	switch {
	case got.err != "" || got.completion == 0:
		t.Fatalf("A's second turn after two other conversations got no answer: %d tokens, error %q", got.completion, got.err)
	case got.text != want.text:
		t.Errorf("A's second turn after the restore %q differs from a fresh server's %q", got.text, want.text)
	case got.hostReuse == 0:
		t.Errorf("A's second turn restored nothing from host memory: the snapshot was declined or re-prefilled cold, so the restore is untested")
	}
}
