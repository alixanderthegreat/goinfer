- **serve: `-pprof-socket` profiles a running server.** `goinfer serve -pprof-socket PATH` serves Go's runtime profiles
  (`net/http/pprof`: CPU profile, heap, goroutines, execution trace) on a Unix socket, mode 0600, with the same
  file-permission auth and directory rules as `-admin-socket`. It is never on the TCP listener. A server can now be
  profiled under its real traffic without a restart, a port or a system profiler:
  `curl --unix-socket PATH -o cpu.pprof 'http://goinfer/debug/pprof/profile?seconds=30'`. Off by default.
