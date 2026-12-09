package serveapp

import (
	"net/http"
	"net/http/pprof"

	"github.com/townsendmerino/goinfer/internal/app/serveapp/adminsock"
)

// startPprofSocket serves Go's runtime profiles (net/http/pprof: CPU profile, heap, goroutines, execution trace) on a 0600
// Unix socket, on the same terms as the admin socket: no API key, the socket's file permissions are the auth, and nothing is
// registered on the TCP listener. A running server can then be profiled under its real traffic without a restart or a port:
//
//	curl --unix-socket PATH -o cpu.pprof 'http://goinfer/debug/pprof/profile?seconds=30'
//	go tool pprof -top goinfer-serve cpu.pprof
//
// The handlers go on a mux of their own. Importing net/http/pprof also registers them on http.DefaultServeMux, which no
// goinfer listener serves (TestServeHandler_noPprofOnTCP).
func startPprofSocket(path string) (close func(), err error) {
	mux := http.NewServeMux()
	mux.HandleFunc("/debug/pprof/", pprof.Index)
	mux.HandleFunc("/debug/pprof/cmdline", pprof.Cmdline)
	mux.HandleFunc("/debug/pprof/profile", pprof.Profile)
	mux.HandleFunc("/debug/pprof/symbol", pprof.Symbol)
	mux.HandleFunc("/debug/pprof/trace", pprof.Trace)
	return adminsock.Start(mux, path)
}
