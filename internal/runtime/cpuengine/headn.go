package cpuengine

import "github.com/townsendmerino/aikit/linalg"

// LogitsFromNormedN is LogitsFromNormed for n rows at once: h holds n final-normed rows, out receives their logits
// (n x head rows), and head is the engine's LM head (or tied embedding). One matmul over the block reads the head once
// instead of once per row, which is what makes scoring every position of a prompt affordable on a large vocabulary
// (decoder.Model.Score). The softcap and logit scale are LogitsFromNormed's. Not bit-identical to n LogitsFromNormed
// calls: the batched matmul may reduce in another order than the matvec.
func LogitsFromNormedN(e *Engine, head *linalg.WeightMat, h []float32, n int, out []float32, cache *Cache) {
	hp := &e.Program().Head
	MatmulInto(cache.Scr.WS, e.Be, head, h, out, n)
	if hp.Softcap > 0 {
		SoftcapParallel(out, float32(hp.Softcap))
	}
	if hp.LogitScale != 0 && hp.LogitScale != 1 {
		inv := float32(1 / hp.LogitScale)
		for i := range out {
			out[i] *= inv
		}
	}
}
