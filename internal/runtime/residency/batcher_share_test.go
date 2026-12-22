package residency

import (
	"math"
	"slices"
	"sync"
	"testing"
	"time"
)

// Exclusive sections run in the order they asked: a generation prefilling in chunks, already awake when its chunk ends, asks
// for its next chunk after a newcomer that waited on that chunk, and the newcomer goes first. Without the order the chunking
// generation, woken by its own section's end, takes the next section ahead of the newcomer most of the time, and the newcomer
// waits the whole prompt out.
func TestExclusive_runsInTheOrderAsked(t *testing.T) {
	for range 20 {
		b := &TokenCoalescer{Lo: math.MaxInt, Hi: 2, Wait: time.Millisecond}
		b.Init()
		var mu sync.Mutex
		var order []string
		note := func(s string) { mu.Lock(); order = append(order, s); mu.Unlock() }
		inFirst, release := make(chan struct{}), make(chan struct{})
		var wg sync.WaitGroup
		wg.Add(2)
		go func() { // the chunking generation: one chunk, then straight back for the next
			defer wg.Done()
			b.Exclusive(func() { close(inFirst); <-release })
			b.Exclusive(func() { note("chunk") })
		}()
		<-inFirst
		go func() { defer wg.Done(); b.Exclusive(func() { note("newcomer") }) }()
		for {
			b.mu.Lock()
			w := b.exclWaiting
			b.mu.Unlock()
			if w == 1 {
				break
			}
			time.Sleep(time.Millisecond)
		}
		close(release)
		wg.Wait()
		if !slices.Equal(order, []string{"newcomer", "chunk"}) {
			t.Fatalf("sections ran %v, want the newcomer, who asked first, ahead of the next chunk", order)
		}
	}
}

// Under Share, YieldToDecode gives the decoding generations as long as the chunk took, many tokens, where without it one run
// goes between chunks; with nobody decoding it returns at once either way.
func TestYieldToDecode_shareGivesDecodeTheChunksTime(t *testing.T) {
	const took = 60 * time.Millisecond
	for _, share := range []bool{false, true} {
		b := &TokenCoalescer{Lo: math.MaxInt, Hi: 2, Wait: time.Millisecond, Share: share}
		b.Init()
		t0 := time.Now()
		b.YieldToDecode(took)
		if d := time.Since(t0); d > 20*time.Millisecond {
			t.Fatalf("share %v: with nobody decoding, YieldToDecode took %v", share, d)
		}
		b.EnterDecode()
		stop := make(chan struct{})
		done := make(chan struct{})
		go func() { // a generation decoding, short tokens back to back
			defer close(done)
			for {
				select {
				case <-stop:
					return
				default:
				}
				_ = b.Forward(&BatchReq{Solo: func() error { time.Sleep(2 * time.Millisecond); return nil }})
			}
		}()
		before := b.Stats().Runs
		t0 = time.Now()
		b.YieldToDecode(took)
		d, runs := time.Since(t0), b.Stats().Runs-before
		close(stop)
		<-done
		b.ExitDecode()
		switch {
		case share && (d < took || runs < 10):
			t.Errorf("share: YieldToDecode returned after %v and %d runs, want at least %v and many runs", d, runs, took)
		case !share && (d >= took || runs < 1):
			t.Errorf("no share: YieldToDecode returned after %v and %d runs, want one run, well under %v", d, runs, took)
		}
	}
}
