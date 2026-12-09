package serveapp

import (
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// TestPprofSocket_servesProfiles: -pprof-socket serves the runtime profiles on a 0600 socket with no key, and closing it
// removes the socket.
func TestPprofSocket_servesProfiles(t *testing.T) {
	sockPath := filepath.Join(ownerOnlyDir(t), "pprof.sock")
	closeSock, err := startPprofSocket(sockPath)
	if err != nil {
		t.Fatalf("startPprofSocket: %v", err)
	}
	fi, err := os.Stat(sockPath)
	if err != nil {
		t.Fatalf("stat socket: %v", err)
	}
	if m := fi.Mode().Perm(); m != 0o600 {
		t.Errorf("socket mode %o, want 600", m)
	}

	client := unixHTTPClient(sockPath)
	for _, path := range []string{"/debug/pprof/", "/debug/pprof/goroutine?debug=1", "/debug/pprof/heap?debug=1", "/debug/pprof/profile?seconds=1"} {
		resp, err := client.Get("http://goinfer" + path)
		if err != nil {
			t.Fatalf("GET %s over socket: %v", path, err)
		}
		body, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		if resp.StatusCode != http.StatusOK || len(body) == 0 {
			t.Errorf("GET %s over socket: status %d, %d bytes; want 200 and a body", path, resp.StatusCode, len(body))
		}
	}

	closeSock()
	if _, err := os.Lstat(sockPath); !os.IsNotExist(err) {
		t.Errorf("socket still present after close (err=%v)", err)
	}
}

// TestServeHandler_noPprofOnTCP: the TCP listener never serves /debug/pprof/, with or without -pprof-socket. Importing
// net/http/pprof registers its handlers on http.DefaultServeMux, so this guards against a listener ever serving that mux.
func TestServeHandler_noPprofOnTCP(t *testing.T) {
	for _, sock := range []string{"", filepath.Join(ownerOnlyDir(t), "pprof.sock")} {
		cfg := config{pprofSocket: sock}
		srv, err := newServer(cfg)
		if err != nil {
			t.Fatalf("newServer: %v", err)
		}
		mux, _ := srv.routes(cfg, "", io.Discard)
		h := serveHandler(mux, "127.0.0.1:8080", "", "")
		for _, path := range []string{"/debug/pprof/", "/debug/pprof/profile?seconds=1", "/debug/pprof/cmdline"} {
			rec := httptest.NewRecorder()
			h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "http://127.0.0.1:8080"+path, nil))
			if rec.Code == http.StatusOK || strings.Contains(rec.Body.String(), "goroutine") {
				t.Errorf("TCP GET %s (pprof-socket %q): status %d — the TCP listener must not serve pprof", path, sock, rec.Code)
			}
		}
	}
}
