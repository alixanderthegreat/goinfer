#include <cuda_fp16.h>

// gemv_w4a8_tile: the exact int4 x int8 prefill projection, tiled. Same contract and the same result, bit for bit, as
// gemv_w4a8_rn and the M=1 decode GEMV gemv_w4a8_fwd:
//
//   dst[m,n] = (sum_k dequant(W[n,k]) * A[m,k]) * aScale[m] + bias[n]
//
// WHY. gemv_w4a8_rn is latency-bound on its activation loads (its header): every warp reads its own copy of every activation
// word from global memory for every RN rows it owns, so the activations are fetched N/RN times per pass. Here a block of
// TWARPS warps stages each K slice of TTM tokens' activations in shared memory ONCE, and all its warps and all their TRN rows
// read it from there: the activations are fetched N/(TWARPS*TRN) times, from shared memory, and every weight word a lane loads
// serves TTM tokens instead of MT. The schedule is what changes; the arithmetic does not.
//
// BIT-IDENTITY. An output's value depends only on the order of its float operations, and that order is gemv_w4a8_rn's:
//   - lane L of the warp that owns row n folds the words L, L+32, L+64, ... of the row, in that order, one
//     __fmaf_rn(float(p), groupScale, acc) per word, where p is the word's 8-product int32 dot (exact: integer);
//   - the 32 lane partials are summed by the same __shfl_down_sync tree (16, 8, 4, 2, 1), lane 0 keeping the result;
//   - the epilogue is the same __fmaf_rn(v, aScale[m], bias[n]) and the same accumulate.
// Which warp, block or token tile computes an output, and how many outputs a lane holds, changes none of those operations.
//
// BIT-IDENTITY-CONTRACT: every float operation is an explicit intrinsic; TestGemvTile_bitIdentical holds the result to
// gemv_w4a8_rn and gemv_w4a8_fwd over ragged N, M and K.
//
// Regenerate with:  ./build_ptx.sh gemv_w4a8_tile

// TRN output rows per warp, TTM tokens per block, TWARPS warps per block (launchgeom.GemvTile*), and TWPL words per lane in
// each staged K slice, which is 32*TWPL words. Swept on an RTX 5060 Ti over a 27B hybrid model's projections at 256 rows:
// occupancy beats reuse past 32 accumulators a lane (4x16 and 8x8 ran 25% slower than 2x16), and 16 warps a block halve the
// activation slices staged from L2 against 8.
#ifndef TRN
#define TRN 2
#endif
#ifndef TTM
#define TTM 16
#endif
#ifndef TWARPS
#define TWARPS 16
#endif
#ifndef TWPL
#define TWPL 8
#endif

extern "C" __global__ void __launch_bounds__(TWARPS * 32) gemv_w4a8_tile(
    const unsigned int* __restrict__ W, const int* __restrict__ A, const __half* __restrict__ gs,
    const float* __restrict__ aScale, const float* __restrict__ bias,
    int N, int Kwords, int Kgroups, int M, float* __restrict__ dst, int accum)
{
    __shared__ int2 As[TTM][32 * TWPL];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int m0 = blockIdx.x * TTM;                   // tokens [m0, m0+TTM)
    const int n0 = (blockIdx.y * TWARPS + warp) * TRN; // this warp's rows [n0, n0+TRN)
    const bool rows = n0 < N;                          // warp-uniform: a warp past N still stages and syncs
    const int2* A2 = (const int2*)A;                   // a token's row is Kwords int2: one per weight word

    const unsigned int* wr[TRN];
    const __half* sr[TRN];
#pragma unroll
    for (int r = 0; r < TRN; r++) {
        const int nr = (n0 + r < N) ? n0 + r : 0; // clamp an out-of-range row's pointer; its output is never written
        wr[r] = W + (long)nr * Kwords;
        sr[r] = gs + (long)nr * Kgroups;
    }

    float facc[TRN][TTM];
#pragma unroll
    for (int r = 0; r < TRN; r++)
#pragma unroll
        for (int t = 0; t < TTM; t++) facc[r][t] = 0.f;

    for (int base = 0; base < Kwords; base += 32 * TWPL) {
        __syncthreads();
        // Stage the slice's activations: TTM tokens x 32*TWPL words, consecutive threads on consecutive words. A token past M
        // or a word past K stages zero, which no output that is written reads.
        for (int idx = threadIdx.x; idx < TTM * 32 * TWPL; idx += TWARPS * 32) {
            const int t = idx / (32 * TWPL), w = idx - t * (32 * TWPL);
            const int m = m0 + t, word = base + w;
            int2 v = make_int2(0, 0);
            if (m < M && word < Kwords) v = A2[(long)m * Kwords + word];
            As[t][w] = v;
        }
        __syncthreads();
        if (!rows) continue;
#pragma unroll
        for (int j = 0; j < TWPL; j++) {
            const int wi = base + 32 * j + lane; // this lane's next word: L + 32*(its count so far), as in gemv_w4a8_rn
            if (wi >= Kwords) continue;
            int lo[TRN], hi[TRN];
            float s[TRN];
#pragma unroll
            for (int r = 0; r < TRN; r++) {
                const unsigned int word = wr[r][wi];
                lo[r] = (int)__vsub4(word & 0x0F0F0F0Fu, 0x08080808u);
                hi[r] = (int)__vsub4((word >> 4) & 0x0F0F0F0Fu, 0x08080808u);
                s[r] = __half2float(sr[r][wi >> 2]);
            }
#pragma unroll
            for (int t = 0; t < TTM; t++) {
                const int2 av = As[t][32 * j + lane];
#pragma unroll
                for (int r = 0; r < TRN; r++) {
                    int p = 0;
                    p = __dp4a(lo[r], av.x, p);
                    p = __dp4a(hi[r], av.y, p);
                    facc[r][t] = __fmaf_rn((float)p, s[r], facc[r][t]); // explicit-FMA, gemv_w4a8_rn's fold
                }
            }
        }
    }
    if (!rows) return;

    // One warp-reduce per (row, token) after all K, gemv_w4a8_rn's tree; lane 0 writes.
#pragma unroll
    for (int r = 0; r < TRN; r++) {
#pragma unroll
        for (int t = 0; t < TTM; t++) {
            float v = facc[r][t];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
            const int m = m0 + t, n = n0 + r;
            if (lane == 0 && n < N && m < M) {
                const float val = __fmaf_rn(v, aScale[m], (bias ? bias[n] : 0.f)); // explicit-FMA
                dst[(long)m * N + n] = accum ? dst[(long)m * N + n] + val : val;
            }
        }
    }
}
