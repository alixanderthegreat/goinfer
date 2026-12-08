package serveapp

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"

	"github.com/townsendmerino/goinfer/internal/app/loadflags"
	"github.com/townsendmerino/goinfer/internal/app/serveapp/towers"
	"github.com/townsendmerino/goinfer/internal/testassets"
)

// qwen4VLFixture is the micro Qwen4-MoE image checkpoint (scripts/qwen4/pin_micro_vision.py).
const qwen4VLFixture = "../../../decoder/testdata/qwen4_moe-vl-tiny"

// qwen4VLTokenizer is tinyChatTokenizer laid out on the micro checkpoint's ids: ChatML's tokens, then fillers to 248, then
// <|vision_start|>, <|vision_end|>, <|image_pad|> and <|video_pad|> at the ids the checkpoint's config names (248 to 251).
func qwen4VLTokenizer(t *testing.T) []byte {
	t.Helper()
	vocab := map[string]int{"Ġ": 0, "Ċ": 1}
	for c := '!'; c <= '~'; c++ {
		vocab[string(c)] = len(vocab)
	}
	var added []map[string]any
	special := func(s string) {
		id := len(vocab)
		vocab[s] = id
		added = append(added, map[string]any{"id": id, "content": s, "special": true})
	}
	for _, s := range []string{"<|endoftext|>", "<|im_start|>", "<|im_end|>"} {
		special(s)
	}
	vocab["hi"] = len(vocab)
	for k := 0; len(vocab) < 248; k++ {
		vocab[string(rune('A'+k%26))+string(rune('a'+k/26))] = len(vocab)
	}
	for _, s := range []string{"<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>"} {
		special(s)
	}
	for k := 0; len(vocab) < 256; k++ {
		vocab["Z"+string(rune('a'+k))+"z"] = len(vocab)
	}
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

// qwen4VLCheckpoint is the micro image checkpoint in the loader's layout with qwen4VLTokenizer and the ChatML template.
func qwen4VLCheckpoint(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	if err := testassets.RelayoutQwen4Micro(qwen4VLFixture, dir); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "tokenizer.json"), qwen4VLTokenizer(t), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "chat_template.jinja"), []byte(tinyChatTemplate), 0o644); err != nil {
		t.Fatal(err)
	}
	return dir
}

// TestQwen4Vision_http serves the micro Qwen4-MoE image checkpoint with -vision on its own directory and sends one image
// through /v1/chat/completions and /v1/responses. Each image request's prompt is the text request's plus the image block (12
// placeholders for the 128x96 image's 8x6 patches merged 2x2, between <|vision_start|> and <|vision_end|>), it answers, and
// the same request answers the same twice (greedy). Without -vision the directory takes no tower (qwen4_moe is opt-in).
func TestQwen4Vision_http(t *testing.T) {
	dir := qwen4VLCheckpoint(t)
	if !towers.IsQwen35VisionDir(dir) {
		t.Fatal("the micro qwen4_moe checkpoint is not read as a Qwen3.5-tower directory")
	}
	plain, err := newServer(config{models: modelFlag{{name: "q4v", path: dir}}, load: loadflags.Flags{Backend: "cpu"}})
	if err != nil {
		t.Fatalf("newServer without -vision: %v", err)
	}
	if plain.models["q4v"].vision != nil {
		t.Error("a qwen4_moe directory took its vision tower without -vision")
	}
	srv, err := newServer(config{models: modelFlag{{name: "q4v", path: dir}}, visionPath: dir, load: loadflags.Flags{Backend: "cpu"}})
	if err != nil {
		t.Fatalf("newServer with -vision: %v", err)
	}
	if srv.models["q4v"].vision == nil {
		t.Fatal("-vision on a qwen4_moe directory attached no tower")
	}
	mux := http.NewServeMux()
	mux.HandleFunc("POST /v1/chat/completions", srv.handleChat)
	mux.HandleFunc("POST /v1/responses", srv.handleResponses)
	ts := httptest.NewServer(mux)
	defer ts.Close()

	png, err := os.ReadFile(filepath.Join(qwen4VLFixture, "image.png"))
	if err != nil {
		t.Fatal(err)
	}
	uri := "data:image/png;base64," + base64.StdEncoding.EncodeToString(png)
	post := func(path string, body map[string]any) map[string]any {
		t.Helper()
		b, _ := json.Marshal(body)
		resp, err := http.Post(ts.URL+path, "application/json", bytes.NewReader(b))
		if err != nil {
			t.Fatal(err)
		}
		raw, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("%s: status %d: %s", path, resp.StatusCode, raw)
		}
		var out map[string]any
		if err := json.Unmarshal(raw, &out); err != nil {
			t.Fatalf("%s: %v: %s", path, err, raw)
		}
		return out
	}
	num := func(m map[string]any, keys ...string) int {
		var v any = m
		for _, k := range keys {
			v = v.(map[string]any)[k]
		}
		return int(v.(float64))
	}
	const imageBlock = 12 + 2

	chatBody := func(withImage bool) map[string]any {
		content := []any{map[string]any{"type": "text", "text": "What is this?"}}
		if withImage {
			content = append([]any{map[string]any{"type": "image_url", "image_url": map[string]any{"url": uri}}}, content...)
		}
		return map[string]any{"model": "q4v", "max_tokens": 4, "temperature": 0,
			"messages": []any{map[string]any{"role": "user", "content": content}}}
	}
	text := post("/v1/chat/completions", chatBody(false))
	img := post("/v1/chat/completions", chatBody(true))
	again := post("/v1/chat/completions", chatBody(true))
	if d := num(img, "usage", "prompt_tokens") - num(text, "usage", "prompt_tokens"); d != imageBlock {
		t.Errorf("chat completions: the image added %d prompt tokens, want %d", d, imageBlock)
	}
	if num(img, "usage", "completion_tokens") == 0 {
		t.Error("chat completions: the image turn generated nothing")
	}
	reply := func(m map[string]any) string {
		return m["choices"].([]any)[0].(map[string]any)["message"].(map[string]any)["content"].(string)
	}
	if reply(img) != reply(again) {
		t.Errorf("chat completions: the same greedy image request answered %q, then %q", reply(img), reply(again))
	}

	respBody := func(withImage bool) map[string]any {
		content := []any{map[string]any{"type": "input_text", "text": "What is this?"}}
		if withImage {
			content = append([]any{map[string]any{"type": "input_image", "image_url": uri}}, content...)
		}
		return map[string]any{"model": "q4v", "max_output_tokens": 4, "temperature": 0,
			"input": []any{map[string]any{"role": "user", "content": content}}}
	}
	rText := post("/v1/responses", respBody(false))
	rImg := post("/v1/responses", respBody(true))
	if d := num(rImg, "usage", "input_tokens") - num(rText, "usage", "input_tokens"); d != imageBlock {
		t.Errorf("responses: the image added %d input tokens, want %d", d, imageBlock)
	}
	if num(rImg, "usage", "output_tokens") == 0 {
		t.Error("responses: the image turn generated nothing")
	}
}
