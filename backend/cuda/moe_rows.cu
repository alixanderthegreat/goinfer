// moe_rows.cu — grouped, exact expert GEMVs for the expert-major MoE prefill (cuda/moe_expert_major.go), and for a decode token's
// routed experts in one launch per stage (gemv_w4a8_moe_slots, gemv_w4a8_moe_wacc_slots; Qwen4-MoE's qwen4MoE).
//
// The expert-major path runs every (row, rank) pair routed to an expert as its own three launches: the gate||up GEMV,
// glu_quant, the down GEMV. The kernels here take all of one expert's pairs in one launch each, so a prefill chunk issues
// a few hundred launches per layer instead of ~3 per pair, and an expert's weight words are loaded once for a tile of
// pairs rather than once per pair.
//
// Exactness is the contract: every output element is the value gemv_w4a8_moe (moe.cu, the audited moe.ptx) stores for the
// same weight row and activation row, bit for bit. A pair keeps its own accumulator across the whole of K, in the same lane
// order, with the same per-word rounding and the same shuffle tree; only the number of rows sharing one weight load
// changes. moe.ptx's float sequence per 64-word step is mul(s1, p1) -> fma(s0, p0, .) -> add(facc, .), and a single fma
// per word in the ragged tail; both are written here as explicit intrinsics, so no compiler choice remains
// (FMA-linted, kernel_fma_lint_test.go). The gates are in cuda/moe_rows_test.go.

#include <cuda_fp16.h>

#define MR_ROWS 8 // pairs (activation rows) one warp carries per weight row

extern "C" {

#define MR_WR 4 // weight rows one warp carries

// gemv_w4a8_moe_rows: for n pairs p = 0..nPairs-1 and weight rows row = 0..N-1 of the expert in cache slot slotIdx[0]:
//   dst[(dIdx ? dIdx[p] : p) * N + row] = (sum over K of dequant(W[slot*N + row, k]) * A[aIdx ? aIdx[p] : p, k]) * aScale[arow]
// A is int8 packed four per int, 2*Kwords ints per row. One warp carries MR_WR weight rows for one MR_ROWS-pair tile, so one
// read of a pair's activation words feeds MR_WR accumulators; each (weight row, pair) keeps gemv_w4a8_moe's accumulator per
// lane, its operand order and its shuffle tree. grid.x walks ceil(N / (warps a block * MR_WR)), grid.y the pair tiles.
__global__ void gemv_w4a8_moe_rows(const unsigned int* __restrict__ W, const int* __restrict__ a,
                                   const __half* __restrict__ gs, const float* __restrict__ aScale,
                                   const unsigned int* __restrict__ slotIdx, int N, int Kwords, int Kgroups,
                                   const unsigned int* __restrict__ aIdx, const unsigned int* __restrict__ dIdx,
                                   int nPairs, float* __restrict__ dst) {
    int row0 = (blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32)) * MR_WR;
    if (row0 >= N) return;
    int lane = threadIdx.x & 31;
    int p0 = blockIdx.y * MR_ROWS;
    int np = nPairs - p0;
    if (np > MR_ROWS) np = MR_ROWS;
    const unsigned int* wr[MR_WR];
    const __half* sr[MR_WR];
#pragma unroll
    for (int r = 0; r < MR_WR; r++) {
        int row = row0 + r < N ? row0 + r : row0; // a row past N reads row0 and is not written
        long wrow = (long)slotIdx[0] * N + row;
        wr[r] = &W[wrow * Kwords];
        sr[r] = &gs[wrow * Kgroups];
    }
    const int* ar[MR_ROWS];
    long arow[MR_ROWS];
    float facc[MR_WR][MR_ROWS];
#pragma unroll
    for (int j = 0; j < MR_ROWS; j++) {
        arow[j] = 0;
        ar[j] = a;
        if (j < np) {
            arow[j] = aIdx ? (long)aIdx[p0 + j] : (long)(p0 + j);
            ar[j] = a + (long)arow[j] * 2 * Kwords;
        }
#pragma unroll
        for (int r = 0; r < MR_WR; r++) facc[r][j] = 0.f;
    }
    int base = 0;
    for (; base + 64 <= Kwords; base += 64) {
        int wi = base + lane, wj = wi + 32;
        int l0[MR_WR], h0[MR_WR], l1[MR_WR], h1[MR_WR];
        float s0[MR_WR], s1[MR_WR];
#pragma unroll
        for (int r = 0; r < MR_WR; r++) {
            unsigned int w0 = wr[r][wi], w1 = wr[r][wj];
            s0[r] = __half2float(sr[r][wi >> 2]); s1[r] = __half2float(sr[r][wj >> 2]);
            l0[r] = (int)__vsub4(w0 & 0x0F0F0F0Fu, 0x08080808u); h0[r] = (int)__vsub4((w0 >> 4) & 0x0F0F0F0Fu, 0x08080808u);
            l1[r] = (int)__vsub4(w1 & 0x0F0F0F0Fu, 0x08080808u); h1[r] = (int)__vsub4((w1 >> 4) & 0x0F0F0F0Fu, 0x08080808u);
        }
#pragma unroll
        for (int j = 0; j < MR_ROWS; j++) {
            if (j < np) {
                int a0 = ar[j][2 * wi], a1 = ar[j][2 * wi + 1], a2 = ar[j][2 * wj], a3 = ar[j][2 * wj + 1];
#pragma unroll
                for (int r = 0; r < MR_WR; r++) {
                    int q0 = 0, q1 = 0;
                    q0 = __dp4a(l0[r], a0, q0);
                    q0 = __dp4a(h0[r], a1, q0);
                    q1 = __dp4a(l1[r], a2, q1);
                    q1 = __dp4a(h1[r], a3, q1);
                    facc[r][j] = __fadd_rn(facc[r][j], __fmaf_rn(s0[r], (float)q0, __fmul_rn(s1[r], (float)q1)));
                }
            }
        }
    }
    for (; base < Kwords; base += 32) {
        int wi = base + lane;
        if (wi < Kwords) { // ragged tail: Kwords need NOT be a multiple of 32
#pragma unroll
            for (int r = 0; r < MR_WR; r++) {
                unsigned int word = wr[r][wi];
                float s = __half2float(sr[r][wi >> 2]);
                int l = (int)__vsub4(word & 0x0F0F0F0Fu, 0x08080808u), h = (int)__vsub4((word >> 4) & 0x0F0F0F0Fu, 0x08080808u);
#pragma unroll
                for (int j = 0; j < MR_ROWS; j++) {
                    if (j < np) {
                        int q = 0;
                        q = __dp4a(l, ar[j][2 * wi], q);
                        q = __dp4a(h, ar[j][2 * wi + 1], q);
                        facc[r][j] = __fmaf_rn((float)q, s, facc[r][j]);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < MR_WR; r++) {
#pragma unroll
        for (int j = 0; j < MR_ROWS; j++) {
            if (j < np) {
                float f = facc[r][j];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) f = __fadd_rn(f, __shfl_down_sync(0xffffffffu, f, off));
                if (lane == 0 && row0 + r < N) {
                    long drow = dIdx ? (long)dIdx[p0 + j] : (long)(p0 + j);
                    dst[drow * N + row0 + r] = __fmul_rn(f, aScale[arow[j]]);
                }
            }
        }
    }
}

#define ACT_GELU_TANH 0
#define ACT_SILU      1

// glu_quant_rows: glu_quant (glue.cu) for M rows of a [M][gStride] gate||up buffer (gate at gOff, up at uOff, both I wide),
// one block per row: act(g)*u, then the symmetric int8 quantization. q is [M][I/4] ints, scale [M], dscr [M][I] floats. The
// body is glu_quant's, line for line; only the row offsets are new.
__global__ void glu_quant_rows(const float* __restrict__ gu, int gStride, int gOff, int uOff, int I, int act,
                               int* __restrict__ q, float* __restrict__ scale, float* __restrict__ dscr) {
    int m = blockIdx.x;
    const float* g = gu + (long)m * gStride;
    const float* u = g;
    float* dscratch = dscr + (long)m * I;
    int* qr = q + (long)m * (I / 4);
    extern __shared__ float red[];
    int t = threadIdx.x, nt = blockDim.x;
    float ma = 0.f;
    for (int k = t; k < I; k += nt) {
        float x = g[gOff + k], a;
        if (act == ACT_SILU) {
            a = x / (1.f + __expf(-x));
        } else {
            a = 0.5f * x * (1.f + tanhf(0.7978845608028654f * (__fmaf_rn(0.044715f, __fmul_rn(__fmul_rn(x, x), x), x))));
        }
        float d = a * u[uOff + k]; dscratch[k] = d; ma = fmaxf(ma, fabsf(d));
    }
    for (int o = 16; o > 0; o >>= 1) ma = fmaxf(ma, __shfl_down_sync(0xffffffff, ma, o));
    int lane = t & 31, warp = t >> 5, nWarps = (nt + 31) >> 5;
    if (lane == 0) red[warp] = ma;
    __syncthreads();
    if (warp == 0) {
        float mv = (lane < nWarps) ? red[lane] : 0.f;
        for (int o = 16; o > 0; o >>= 1) mv = fmaxf(mv, __shfl_down_sync(0xffffffff, mv, o));
        if (lane == 0) red[0] = mv;
    }
    __syncthreads();
    float sc = red[0] / 127.f; float inv = sc > 0.f ? 1.f / sc : 0.f;
    if (t == 0) scale[m] = sc;
    for (int j = t; j < I / 4; j += nt) {
        int packed = 0;
        for (int b = 0; b < 4; b++) { int v = __float2int_rn(dscratch[4 * j + b] * inv); v = max(-127, min(127, v)); packed |= (v & 0xff) << (8 * b); }
        qr[j] = packed;
    }
}

// mr_w4a8_row is one warp's gemv_w4a8_moe sum for the weight row (wr, sr) against the int8 activation a (2*Kwords ints), in moe.ptx's
// float sequence (this file's header), the shuffle tree included; the sum is in lane 0.
__device__ __forceinline__ float mr_w4a8_row(const unsigned int* __restrict__ wr, const __half* __restrict__ sr, const int* __restrict__ a,
                                             int Kwords, int lane) {
    float facc = 0.f;
    int base = 0;
    for (; base + 64 <= Kwords; base += 64) {
        int wi = base + lane, wj = wi + 32;
        unsigned int w0 = wr[wi], w1 = wr[wj];
        int q0 = 0, q1 = 0;
        q0 = __dp4a((int)__vsub4(w0 & 0x0F0F0F0Fu, 0x08080808u), a[2 * wi], q0);
        q0 = __dp4a((int)__vsub4((w0 >> 4) & 0x0F0F0F0Fu, 0x08080808u), a[2 * wi + 1], q0);
        q1 = __dp4a((int)__vsub4(w1 & 0x0F0F0F0Fu, 0x08080808u), a[2 * wj], q1);
        q1 = __dp4a((int)__vsub4((w1 >> 4) & 0x0F0F0F0Fu, 0x08080808u), a[2 * wj + 1], q1);
        facc = __fadd_rn(facc, __fmaf_rn(__half2float(sr[wi >> 2]), (float)q0, __fmul_rn(__half2float(sr[wj >> 2]), (float)q1)));
    }
    for (; base < Kwords; base += 32) {
        int wi = base + lane;
        if (wi < Kwords) { // ragged tail: Kwords need NOT be a multiple of 32
            unsigned int word = wr[wi];
            int q = 0;
            q = __dp4a((int)__vsub4(word & 0x0F0F0F0Fu, 0x08080808u), a[2 * wi], q);
            q = __dp4a((int)__vsub4((word >> 4) & 0x0F0F0F0Fu, 0x08080808u), a[2 * wi + 1], q);
            facc = __fmaf_rn((float)q, __half2float(sr[wi >> 2]), facc);
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) facc = __fadd_rn(facc, __shfl_down_sync(0xffffffffu, facc, off));
    return facc;
}

// gemv_w4a8_moe_slots: gemv_w4a8_moe (moe.cu) for every routing slot in one launch, all on the one activation a (scale *aScalePtr):
//   dst[slot*N + row] = (sum over K of dequant(W[idx[slot]*rowsPerExpert + row, k]) * a[k]) * aScale
// grid (ceil(N/8), slots), 256 threads. Each value is gemv_w4a8_moe's for that slot, bit for bit.
__global__ void gemv_w4a8_moe_slots(const unsigned int* __restrict__ W, const int* __restrict__ a, const __half* __restrict__ gs,
                                    const float* __restrict__ aScalePtr, const unsigned int* __restrict__ idx, int rowsPerExpert, int N,
                                    int Kwords, int Kgroups, float* __restrict__ dst) {
    int row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    if (row >= N) return;
    int lane = threadIdx.x & 31, slot = blockIdx.y;
    long wrow = (long)idx[slot] * rowsPerExpert + row;
    float f = mr_w4a8_row(W + wrow * Kwords, gs + wrow * Kgroups, a, Kwords, lane);
    if (lane == 0) dst[(long)slot * N + row] = __fmul_rn(f, *aScalePtr);
}

// gemv_w4a8_moe_pairs: gemv_w4a8_moe_slots for every (row, rank) pair of a short pass in one launch, the routing read on the device:
// pair s = m*topK + j (the router's [M][topK] order) runs expert idx[s] against activation row aRow = (aPerRow ? m : s), scale
// aScale[aRow], into dst row drow = (rankMajor ? j*M + m : s):
//   dst[drow*N + row] = (sum over K of dequant(W[idx[s]*rowsPerExpert + row, k]) * a[aRow][k]) * aScale[aRow]
// grid (ceil(N/8), M*topK), 256 threads. Each value is gemv_w4a8_moe's for the pair, bit for bit (mr_w4a8_row, then the scale), and
// so gemv_w4a8_moe_rows' too: a gate||up launch (aPerRow, pair-major out) and a down launch (pair rows in, rank-major out for
// q4_moe_fold_rows) stand in for the grouped path's host readback of the routing and its three launches per distinct expert.
__global__ void gemv_w4a8_moe_pairs(const unsigned int* __restrict__ W, const int* __restrict__ a, const __half* __restrict__ gs,
                                    const float* __restrict__ aScale, const unsigned int* __restrict__ idx, int rowsPerExpert, int N,
                                    int Kwords, int Kgroups, int topK, int M, int aPerRow, int rankMajor, float* __restrict__ dst) {
    int row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    if (row >= N) return;
    int lane = threadIdx.x & 31, s = blockIdx.y;
    int m = s / topK, j = s - m * topK;
    long arow = aPerRow ? (long)m : (long)s;
    long drow = rankMajor ? (long)j * M + m : (long)s;
    long wrow = (long)idx[s] * rowsPerExpert + row;
    float f = mr_w4a8_row(W + wrow * Kwords, gs + wrow * Kgroups, a + arow * 2 * Kwords, Kwords, lane);
    if (lane == 0) dst[drow * N + row] = __fmul_rn(f, aScale[arow]);
}

// gemv_w4a8_moe_wacc_slots: gemv_w4a8_moe_wacc (moe.cu) for slots 0..nSlots-1 in one launch, slot s reading its own activation row
// a + s*2*Kwords and scale aScale[s], into dst from zero:
//   dst[row] = fold over s in order of acc = fma(result_s * aScale[s], wgt[s], acc), acc starting at 0
// which is what nSlots gemv_w4a8_moe_wacc launches in slot order store over a zeroed dst (their epilogue is mul then fma). One warp
// per output row walks the slots; grid ceil(N/8), 256 threads.
__global__ void gemv_w4a8_moe_wacc_slots(const unsigned int* __restrict__ W, const int* __restrict__ a, const __half* __restrict__ gs,
                                         const float* __restrict__ aScale, const unsigned int* __restrict__ idx,
                                         const float* __restrict__ wgt, int nSlots, int rowsPerExpert, int N, int Kwords, int Kgroups,
                                         float* __restrict__ dst) {
    int row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    if (row >= N) return;
    int lane = threadIdx.x & 31;
    float acc = 0.f;
    for (int s = 0; s < nSlots; s++) {
        long wrow = (long)idx[s] * rowsPerExpert + row;
        float f = mr_w4a8_row(W + wrow * Kwords, gs + wrow * Kgroups, a + (long)s * 2 * Kwords, Kwords, lane);
        acc = __fmaf_rn(__fmul_rn(aScale[s], f), wgt[s], acc);
    }
    if (lane == 0) dst[row] = acc;
}

// MRR_NEG_INF, MRR_MAX_E and MRR_MAX_G are moe.cu's MOE_NEG_INF, MOE_MAX_E and MOE_MAX_G: moe_route_rows keeps moe_route's
// scratch sizes, and the build declines a router over them.
#define MRR_NEG_INF (-__int_as_float(0x7f800000))
#define MRR_MAX_E 512
#define MRR_MAX_G 64

// gemv_f32_a8_rows: the router projection gemv_f32_a8 (moe.cu) for M activation rows in one launch.
//   dst[m*N + n] = (sum over K of W[n, k] * A[m, k]) * aScale[m]
// A is int8 packed four per int, K/4 ints per row. One block per (output row n = blockIdx.x, activation row m = blockIdx.y),
// at gemv_f32_a8's block width: the per-thread stride, the chained multiply-add over a word's four bytes, the shared-memory
// tree and the final multiply by the scale are that kernel's sequence in moe.ptx, written as explicit intrinsics.
__global__ void gemv_f32_a8_rows(const float* __restrict__ W, const int* __restrict__ a,
                                 const float* __restrict__ aScale, int N, int K, float* __restrict__ dst) {
    int n = blockIdx.x, m = blockIdx.y;
    if (n >= N) return;
    const float* wr = W + (long)n * K;
    const int* ar = a + (long)m * (K / 4);
    int t = threadIdx.x, nt = blockDim.x;
    float acc = 0.f;
    for (int k4 = t; k4 < K / 4; k4 += nt) {
        int packed = ar[k4];
        #pragma unroll
        for (int b = 0; b < 4; b++) {
            int q = (int)(char)((packed >> (8 * b)) & 0xff);
            acc = __fmaf_rn(wr[4 * k4 + b], (float)q, acc);
        }
    }
    extern __shared__ float red[];
    red[t] = acc; __syncthreads();
    for (int o = nt >> 1; o > 0; o >>= 1) { if (t < o) red[t] = __fadd_rn(red[t], red[t + o]); __syncthreads(); }
    if (t == 0) dst[(long)m * N + n] = __fmul_rn(red[0], aScale[m]);
}

// moe_route_rows: moe_route (moe.cu) for M rows in one launch, a block a row at any block size moe_route takes. Row m reads
// logits[m*nE ..], and writes outIdx[m*k ..] and outWgt[m*k ..]; the statements per row are moe_route's, its scratch in shared
// memory like moe_route's, so the kernel declares no per-thread memory.
__device__ __forceinline__ void mrr_pick(float v, int i, float& bv, int& bi) {
    if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
}

// mrr_warp_pick folds the (value, index) pairs of a warp's first width lanes into lane 0.
__device__ __forceinline__ void mrr_warp_pick(float& bv, int& bi, int lane, int width) {
    unsigned mask = width == 32 ? 0xffffffffu : (1u << width) - 1u;
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(mask, bv, off);
        int oi = __shfl_down_sync(mask, bi, off);
        if (lane + off < width) mrr_pick(ov, oi, bv, bi);
    }
}

// mrr_warp_max folds fmaxf over a warp's first width lanes into lane 0.
__device__ __forceinline__ float mrr_warp_max(float v, int lane, int width) {
    unsigned mask = width == 32 ? 0xffffffffu : (1u << width) - 1u;
    for (int off = 16; off > 0; off >>= 1) {
        float o = __shfl_down_sync(mask, v, off);
        if (lane + off < width) v = fmaxf(v, o);
    }
    return v;
}

__global__ void moe_route_rows(const float* __restrict__ logitsAll, const float* __restrict__ bias,
                               unsigned int* __restrict__ outIdxAll, float* __restrict__ outWgtAll,
                               int nE, int k, int sigmoid, int norm, float scale,
                               int nGroup, int topkGroup, int M) {
    __shared__ float score[MRR_MAX_E];
    __shared__ float sel[MRR_MAX_E];
    __shared__ float redV[MRR_MAX_G]; // one partial a warp; the group scores when nGroup > 1
    __shared__ int redI[MRR_MAX_G];   // the partials' indices; the kept groups when nGroup > 1
    __shared__ float inv;
    const int m = blockIdx.x;
    if (m >= M) return;
    const float* logits = logitsAll + (long)m * nE;
    unsigned int* outIdx = outIdxAll + (long)m * k;
    float* outWgt = outWgtAll + (long)m * k;
    const int t = threadIdx.x, nt = blockDim.x;
    const int lane = t & 31, warp = t >> 5, nWarps = (nt + 31) >> 5;
    const int width = min(32, nt - (warp << 5)); // the last warp of a block that is not a multiple of 32 is partial

    if (sigmoid) {
        for (int i = t; i < nE; i += nt) score[i] = 1.0f / (1.0f + __expf(-logits[i]));
    } else {
        float mx = logits[0];
        for (int i = t; i < nE; i += nt) mx = fmaxf(mx, logits[i]);
        mx = mrr_warp_max(mx, lane, width);
        if (lane == 0) redV[warp] = mx;
        __syncthreads();
        if (warp == 0) {
            mx = lane < nWarps ? redV[lane] : logits[0];
            mx = mrr_warp_max(mx, lane, width);
            if (lane == 0) redV[0] = mx;
        }
        __syncthreads();
        mx = redV[0];
        for (int i = t; i < nE; i += nt) score[i] = __expf(logits[i] - mx);
        __syncthreads();
        if (t == 0) {
            float sum = 0.f;
            #pragma unroll 8
            for (int i = 0; i < nE; i++) sum += score[i];
            inv = 1.0f / sum;
        }
        __syncthreads();
        for (int i = t; i < nE; i += nt) score[i] *= inv;
    }
    for (int i = t; i < nE; i += nt) sel[i] = score[i] + bias[i];
    __syncthreads();

    if (nGroup > 1) {
        if (t == 0) {
            int gsz = nE / nGroup;
            float* gscore = redV;
            int* keep = redI;
            for (int g = 0; g < nGroup; g++) {
                float t1 = MRR_NEG_INF, t2 = MRR_NEG_INF;
                for (int i = g * gsz; i < (g + 1) * gsz; i++) {
                    float v = sel[i];
                    if (v > t1) { t2 = t1; t1 = v; }
                    else if (v > t2) { t2 = v; }
                }
                gscore[g] = t1 + t2;
            }
            for (int g = 0; g < nGroup; g++) keep[g] = 0;
            for (int j = 0; j < topkGroup; j++) {
                int bg = 0; float bv = MRR_NEG_INF; bool found = false;
                for (int g = 0; g < nGroup; g++) if (!keep[g] && gscore[g] > bv) { bv = gscore[g]; bg = g; found = true; }
                if (found) keep[bg] = 1;
            }
            for (int g = 0; g < nGroup; g++)
                if (!keep[g])
                    for (int i = g * gsz; i < (g + 1) * gsz; i++) sel[i] = MRR_NEG_INF;
        }
        __syncthreads();
    }

    // Each round: a thread keeps the first index of its largest sel (strict >, ascending), then the
    // block keeps the largest value, ties to the lowest index; an empty pick (every sel -inf or NaN)
    // is index 0, as the serial scan's initial best. (-inf, MRR_MAX_E) is the neutral pair.
    float wsum = 0.f;
    for (int j = 0; j < k; j++) {
        float bv = MRR_NEG_INF; int bi = MRR_MAX_E;
        for (int i = t; i < nE; i += nt) if (sel[i] > bv) { bv = sel[i]; bi = i; }
        mrr_warp_pick(bv, bi, lane, width);
        if (lane == 0) { redV[warp] = bv; redI[warp] = bi; }
        __syncthreads();
        if (warp == 0) {
            bv = lane < nWarps ? redV[lane] : MRR_NEG_INF;
            bi = lane < nWarps ? redI[lane] : MRR_MAX_E;
            mrr_warp_pick(bv, bi, lane, width);
            if (t == 0) {
                int best = bi == MRR_MAX_E ? 0 : bi;
                outIdx[j] = (unsigned int)best;
                outWgt[j] = score[best]; // the WEIGHT is the raw score; bias only steered selection
                wsum += score[best];
                sel[best] = MRR_NEG_INF;
            }
        }
        __syncthreads();
    }
    if (t == 0) {
        if (norm && wsum > 0.f) for (int j = 0; j < k; j++) outWgt[j] /= wsum;
        if (scale != 0.f && scale != 1.f) for (int j = 0; j < k; j++) outWgt[j] *= scale;
    }
}

// rmsnorm_nw_rows: rmsnorm_nw (router_f32.cu) for M rows in one launch, one block per row.
// Each row keeps rmsnorm_nw's exact reduction order and explicit intrinsics so dst[m] is bit-identical.
__global__ void rmsnorm_nw_rows(const float* __restrict__ src, float* __restrict__ dst, int H, float eps) {
    int m = blockIdx.x;
    const float* sr = src + (long)m * H;
    float* dr = dst + (long)m * H;
    extern __shared__ float red[];
    int t = threadIdx.x, nt = blockDim.x;
    float ss = 0.f;
    for (int k = t; k < H; k += nt) ss = __fmaf_rn(sr[k], sr[k], ss);
    red[t] = ss;
    __syncthreads();
    for (int o = nt >> 1; o > 0; o >>= 1) {
        if (t < o) red[t] = __fadd_rn(red[t], red[t + o]);
        __syncthreads();
    }
    float rnorm = rsqrtf(red[0] / H + eps);
    for (int k = t; k < H; k += nt) dr[k] = __fmul_rn(sr[k], rnorm);
}

// gemv_f32_f32_rows: gemv_f32_f32 (router_f32.cu) for M activation rows in one launch.
// One block per (output row n = blockIdx.x, activation row m = blockIdx.y), keeping gemv_f32_f32's
// per-thread FMA accumulation and shared-memory reduction tree bit for bit.
__global__ void gemv_f32_f32_rows(const float* __restrict__ W, const float* __restrict__ a,
                                  int N, int K, float* __restrict__ dst) {
    int n = blockIdx.x, m = blockIdx.y;
    if (n >= N) return;
    const float* wr = W + (long)n * K;
    const float* ar = a + (long)m * K;
    int t = threadIdx.x, nt = blockDim.x;
    float acc = 0.f;
    for (int k = t; k < K; k += nt) acc = __fmaf_rn(wr[k], ar[k], acc);
    extern __shared__ float red[];
    red[t] = acc;
    __syncthreads();
    for (int o = nt >> 1; o > 0; o >>= 1) {
        if (t < o) red[t] = __fadd_rn(red[t], red[t + o]);
        __syncthreads();
    }
    if (t == 0) dst[(long)m * N + n] = red[0];
}

} // extern "C"
