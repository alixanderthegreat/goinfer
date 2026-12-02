//go:build cuda

package cuda

import (
	"math/rand"
	"slices"
	"testing"

	gpu "github.com/townsendmerino/goinfer/backend/cuda/internal/gpudev"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
	"github.com/townsendmerino/goinfer/internal/testgate"
)

// TestKSO1C_stageRowsFitTheScratch: a staging block of kquantStageRows rows asks packStage.bytes for no more than one stage's
// scratch, for Q5_K, Q6_K and IQ3_S rows at every block count up to 64 (an odd count makes a Q6_K row 2 bytes short of a word) and at
// both the production and a small stage size, so the scratch never grows past stagePackWords.
func TestKSO1C_stageRowsFitTheScratch(t *testing.T) {
	saved := stagePackWords
	defer func() { stagePackWords = saved }()
	for _, words := range []int{saved, 997, 64} {
		stagePackWords = words
		for _, bb := range []int{176, 210, 110} {
			for nSB := 1; nSB <= 64; nSB++ {
				rb := nSB * bb
				rows := kquantStageRows(rb)
				if (rb+3)/4 > words {
					continue // one row is wider than the stage: a block is one row, and the scratch grows to it by design
				}
				st := &packStage{}
				st.words(1)
				st.bytes(rows * rb)
				if cap(st.u32) != words {
					t.Errorf("stage %d words, %d-byte rows (NB=%d): a %d-row block grew the scratch to %d words", words, rb, nSB, rows, cap(st.u32))
				}
			}
		}
	}
}

// iq3sPlanesRef lays out IQ3_S blocks (T = len(raw)/110) as iq3sPlanes does, written independently of streamKQuant: qs, qh,
// signs, scales, d, each over the whole weight. cuda/kernels' kso1c_kernels_test.go keeps the same layout.
func iq3sPlanesRef(raw []byte) []uint8 {
	T := len(raw) / 110
	out := make([]uint8, T*110)
	for g := range T {
		b := raw[g*110 : (g+1)*110]
		copy(out[g*64:], b[2:66])
		copy(out[T*64+g*8:], b[66:74])
		copy(out[T*72+g*32:], b[74:106])
		copy(out[T*104+g*4:], b[106:110])
		copy(out[T*108+g*2:], b[0:2])
	}
	return out
}

// streamKQuant's device bytes for a native Q6_K and IQ3_S weight are kso1cPlanes' and iq3sPlanesRef's for the same file rows,
// byte for byte, with a stage small enough that the rows land in several staging blocks (and a last, partial one).
func TestKQuantPlanes_streamLayout(t *testing.T) {
	_, rf := prefillG32Rig(t)
	testgate.SetForTest(t, &stagePackWords, 4096)
	rng := rand.New(rand.NewSource(62))
	for _, c := range []struct {
		kind string
		bb   int
		ref  func([]byte) []uint8
	}{{"q6k", 210, kso1cPlanes}, {"iq3s", 110, iq3sPlanesRef}} {
		const N, nSB = 301, 5
		raw := make([]byte, N*nSB*c.bb)
		rng.Read(raw)
		rb := nSB * c.bb
		if kquantStageRows(rb) >= N {
			t.Fatalf("%s: %d rows a stage, want several stages for %d rows", c.kind, kquantStageRows(rb), N)
		}
		got := make([]uint8, len(raw))
		err := rf.do(func() error {
			defer rf.onLine(mem.LineTest)()
			w := rf.streamKQuant(hostW{kind: c.kind, N: N, K: 256 * nSB, row: func(r int) []byte { return raw[r*rb : (r+1)*rb] }, nBytes: len(raw)})
			if rf.setupErr != nil {
				return rf.setupErr
			}
			if e := rf.stream.Sync(); e != nil {
				return e
			}
			return gpu.Download(w.W, got)
		})
		if err != nil {
			t.Fatal(err)
		}
		if want := c.ref(raw); !slices.Equal(got, want) {
			i := 0
			for i < len(got) && got[i] == want[i] {
				i++
			}
			t.Errorf("%s: device bytes differ from the plane layout from byte %d of %d", c.kind, i, len(got))
		}
	}
}
