// qsa.cu — Qwen Sparse Attention (qwen4_moe): the lightning indexer and the block-sparse attention over the blocks it
// selects. The reference is the CPU indexer (Qwen4MoeTextQSAIndexer, then select_compression_indices, in transformers). One
// layer's call covers the query rows [startPos, startPos+M), M = 1 for decode:
//
//   - qsa_idx_query:    the indexer's query heads of each row, q-normed and rotated at the row's position.
//   - qsa_idx_compress: each block the call completes: its raw key rows mean-pooled, k-normed, rotated at the block's first
//                       position, written to the compressed key cache. Rows before startPos come from the tail slots.
//   - qsa_idx_tail:     the raw key rows of the block still filling, kept in its slots for the next call.
//   - qsa_idx_scores:   score[row][b] = Σ_h relu(q_h·k_b) · scale over the row's complete blocks, row tiles × block tiles.
//   - qsa_topk:         each row's selection as a bitmap over blocks: the top K complete blocks (an exact radix select, equal
//                       scores taking the lower block first), every complete block at or under the budget, and the row's own
//                       unfinished block, which is outside the budget. A row that completes a block makes it an ordinary
//                       candidate, which can lose.
//   - qsa_union:        per tile of R rows, the ascending union of the rows' blocks with a row mask per block.
//   - attn_qsa_rows:    the attention of one KV head's query heads for a tile of rows over the tile's union, one row taking only
//                       its own blocks and keys at or before its position; GQA-aware (each staged K/V row serves every query head
//                       of its group), split over the union's keys on grid z.
//   - attn_qsa_combine: the splits' partials folded into the context, when grid z was more than 1.
//
// The indexer's norms and rotation work in double and its dots multiply and add unfused in the reference's order, so its scores
// equal the CPU's and the selection is the CPU's exactly; the attention is float32 with an online softmax and is held to the CPU
// by tolerance. Every float multiply-add is an explicit intrinsic (TestKernelFMALint). The launch geometry is
// internal/launchgeom's QSA constants.
#include "kvtype.cuh"
#include "kvpage.cuh"

#define QSA_THREADS 256
#define QSA_WARPS 8
#define QSA_QPW 2   // query vectors per warp in attn_qsa_rows: a CTA serves QSA_WARPS*QSA_QPW (row, head) pairs
#define QSA_DPL 8   // head dims per lane: head dims up to 256
#define QSA_CHUNK 16 // keys staged per step of attn_qsa_rows
#define QSA_SC_ROWS 32
#define QSA_SC_BLKS 64
#define QSA_SC_K 32
#define QSA_NEG_INF __int_as_float(0xff800000) // NVRTC has no host <math.h>, so no INFINITY
#define QSA_MAX_IDX 1024 // the most indexer threads one row's query or one block's key takes (heads*dim, dim)

extern "C" {

// qsa_norm_rope normalises then rotates one head of n values (thread d holds x, sx is the head's n values in shared memory, inv
// the head's 1/rms): y = (x*inv)*(addOne ? 1+w : w), then the NeoX rotation of the first 2*rhalf dims at pos, cos and sin in
// double. Returns the thread's output value.
__device__ __forceinline__ float qsa_norm_rope(float* sx, int d, float x, float inv, const float* w, int addOne,
                                               const double* invFreq, int rhalf, int pos, double mscale) {
    const float wv = addOne ? __fadd_rn(1.0f, w[d]) : w[d];
    const float y = __fmul_rn(__fmul_rn(x, inv), wv);
    __syncthreads();
    sx[d] = y;
    __syncthreads();
    if (d >= 2 * rhalf) return y;
    const int f = d < rhalf ? d : d - rhalf;
    // sincospi reduces its argument exactly, so no Payne-Hanek slow path (and no local memory) is linked in.
    double s, c;
    const double turns = (double)pos * invFreq[f];
    sincospi(turns * 0.318309886183790671537767526745, &s, &c);
    c = c * mscale;
    s = s * mscale;
    const double x1 = sx[f], x2 = sx[f + rhalf];
    if (d < rhalf) return (float)__fma_rn(x1, c, -(x2 * s));
    return (float)__fma_rn(x2, c, x1 * s);
}

// qsa_inv_rms is 1/sqrt(mean(x²)+eps) over sx[0..n), the sum of squares in double, by thread 0, into *out.
__device__ __forceinline__ void qsa_inv_rms(const float* sx, int n, double eps, float* out) {
    double ss = 0;
    for (int j = 0; j < n; j++) ss = __fma_rn((double)sx[j], (double)sx[j], ss);
    *out = (float)(1.0 / sqrt(ss / n + eps));
}

// qsa_idx_query: grid M rows, heads*dim threads. qk holds each row's index_qk_proj output at stride ldqk (the query heads first);
// qo receives [M][heads*dim].
__global__ void qsa_idx_query(const float* __restrict__ qk, int ldqk, const float* __restrict__ w, const double* __restrict__ invFreq,
                              int heads, int dim, int rhalf, int startPos, double eps, int addOne, double mscale, float* __restrict__ qo) {
    __shared__ float sx[QSA_MAX_IDX];
    __shared__ float sInv[QSA_MAX_IDX / 16];
    const int r = blockIdx.x, t = threadIdx.x;
    const int h = t / dim, d = t - h * dim, off = h * dim;
    const float x = qk[(long)r * ldqk + t];
    sx[t] = x;
    __syncthreads();
    if (d == 0) qsa_inv_rms(sx + off, dim, eps, &sInv[h]);
    __syncthreads();
    const float y = qsa_norm_rope(sx + off, d, x, sInv[h], w, addOne, invFreq, rhalf, startPos + r, mscale);
    qo[(long)r * heads * dim + t] = y;
}

// qsa_idx_compress: grid = the blocks this call completes, from bFirst; dim threads. A block's rows at positions before startPos
// are read from tail (slot pos % block), the others from qk's key head (column qkOff). keys is [blocks][dim].
__global__ void qsa_idx_compress(const float* __restrict__ qk, int ldqk, int qkOff, const float* __restrict__ tail,
                                 const float* __restrict__ w, const double* __restrict__ invFreq, int dim, int rhalf, int block,
                                 int startPos, int bFirst, double eps, int addOne, double mscale, float* __restrict__ keys) {
    __shared__ float sx[QSA_MAX_IDX];
    __shared__ float sInv;
    const int b = bFirst + blockIdx.x, d = threadIdx.x;
    float s = 0.0f;
    for (int j = 0; j < block; j++) {
        const int pos = b * block + j;
        const float v = pos < startPos ? tail[(pos % block) * dim + d] : qk[(long)(pos - startPos) * ldqk + qkOff + d];
        s = __fadd_rn(s, v);
    }
    const float m = __fdiv_rn(s, (float)block);
    sx[d] = m;
    __syncthreads();
    if (d == 0) qsa_inv_rms(sx, dim, eps, &sInv);
    __syncthreads();
    const float y = qsa_norm_rope(sx, d, m, sInv, w, addOne, invFreq, rhalf, b * block, mscale);
    keys[(long)b * dim + d] = y;
}

// qsa_idx_tail: grid = the rows from row0 on (the positions after the last block this call completed); dim threads. Each row's raw
// key goes to tail slot pos % block. Launched after qsa_idx_compress, which may still read the slots it overwrites.
__global__ void qsa_idx_tail(const float* __restrict__ qk, int ldqk, int qkOff, int dim, int block, int startPos, int row0,
                             float* __restrict__ tail) {
    const int r = row0 + blockIdx.x, d = threadIdx.x;
    tail[((startPos + r) % block) * dim + d] = qk[(long)r * ldqk + qkOff + d];
}

// qsa_idx_scores: grid (block tiles of QSA_SC_BLKS, row tiles of QSA_SC_ROWS), 256 threads. scores[row][b] for b below the row's
// complete-block count (positions+1)/block; the rest of the row is not written. Each dot multiplies and adds unfused, in dim order.
__global__ void __launch_bounds__(QSA_THREADS) qsa_idx_scores(const float* __restrict__ qo, const float* __restrict__ keys, int heads,
                                                              int dim, int block, int startPos, int M, float scale, int ldS,
                                                              float* __restrict__ scores) {
    __shared__ float sQ[QSA_SC_ROWS][QSA_SC_K + 1];
    __shared__ float sK[QSA_SC_BLKS][QSA_SC_K + 1];
    const int b0 = blockIdx.x * QSA_SC_BLKS, r0 = blockIdx.y * QSA_SC_ROWS;
    const int rLast = min(r0 + QSA_SC_ROWS, M) - 1;
    const int nBlk = (startPos + rLast + 1) / block;
    if (b0 >= nBlk) return;
    const int tx = threadIdx.x & 15, ty = threadIdx.x >> 4;
    float acc[2][4];
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = 0.0f;
    for (int h = 0; h < heads; h++) {
        float dot[2][4];
#pragma unroll
        for (int i = 0; i < 2; i++)
#pragma unroll
            for (int j = 0; j < 4; j++) dot[i][j] = 0.0f;
        for (int k0 = 0; k0 < dim; k0 += QSA_SC_K) {
            const int kw = min(QSA_SC_K, dim - k0);
            for (int e = threadIdx.x; e < QSA_SC_ROWS * QSA_SC_K; e += QSA_THREADS) {
                const int rr = e / QSA_SC_K, c = e % QSA_SC_K;
                const int row = r0 + rr;
                sQ[rr][c] = (row < M && c < kw) ? qo[((long)row * heads + h) * dim + k0 + c] : 0.0f;
            }
            for (int e = threadIdx.x; e < QSA_SC_BLKS * QSA_SC_K; e += QSA_THREADS) {
                const int bb = e / QSA_SC_K, c = e % QSA_SC_K;
                const int blk = b0 + bb;
                sK[bb][c] = (blk < nBlk && c < kw) ? keys[(long)blk * dim + k0 + c] : 0.0f;
            }
            __syncthreads();
            for (int c = 0; c < kw; c++)
#pragma unroll
                for (int i = 0; i < 2; i++)
#pragma unroll
                    for (int j = 0; j < 4; j++) dot[i][j] = __fadd_rn(dot[i][j], __fmul_rn(sQ[ty + 16 * i][c], sK[tx + 16 * j][c]));
            __syncthreads();
        }
#pragma unroll
        for (int i = 0; i < 2; i++)
#pragma unroll
            for (int j = 0; j < 4; j++) acc[i][j] = __fadd_rn(acc[i][j], fmaxf(dot[i][j], 0.0f));
    }
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const int row = r0 + ty + 16 * i;
        if (row >= M) continue;
        const int nb = (startPos + row + 1) / block;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int blk = b0 + tx + 16 * j;
            if (blk < nb) scores[(long)row * ldS + blk] = __fmul_rn(acc[i][j], scale);
        }
    }
}

// qsa_key orders scores as unsigned integers: a larger key is a larger score, and -0 is +0 (the reference compares by value).
__device__ __forceinline__ unsigned qsa_key(float f) {
    const unsigned u = __float_as_uint(f == 0.0f ? 0.0f : f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// qsa_block_scan returns v's exclusive prefix sum over the CTA's threads in thread order and the total in *total, through sh
// (blockDim.x words).
__device__ __forceinline__ unsigned qsa_block_scan(unsigned v, unsigned* sh, unsigned* total) {
    const int t = threadIdx.x;
    sh[t] = v;
    __syncthreads();
    for (int off = 1; off < blockDim.x; off <<= 1) {
        const unsigned a = t >= off ? sh[t - off] : 0u;
        __syncthreads();
        sh[t] += a;
        __syncthreads();
    }
    const unsigned incl = sh[t];
    *total = sh[blockDim.x - 1];
    __syncthreads();
    return incl - v;
}

// qsa_topk: grid M rows, QSA_THREADS threads. scores is [M][ldS]; sel receives each row's bitmap over blocks, W words.
__global__ void __launch_bounds__(QSA_THREADS) qsa_topk(const float* __restrict__ scores, int ldS, int startPos, int block, int K, int W,
                                                        unsigned* __restrict__ sel) {
    __shared__ unsigned hist[256];
    __shared__ unsigned scan[QSA_THREADS];
    __shared__ unsigned sPrefix, sNeed;
    const int r = blockIdx.x, t = threadIdx.x;
    const int pos = startPos + r;
    const int nC = (pos + 1) / block;
    const bool tailOpen = (pos + 1) % block != 0;
    const float* sc = scores + (long)r * ldS;
    unsigned* out = sel + (long)r * W;
    unsigned prefix = 0u, pmask = 0u, need = (unsigned)K;
    const bool all = nC <= K;
    if (!all) {
        for (int shift = 24; shift >= 0; shift -= 8) {
            hist[t] = 0u;
            __syncthreads();
            for (int b = t; b < nC; b += QSA_THREADS) {
                const unsigned u = qsa_key(sc[b]);
                if ((u & pmask) == prefix) atomicAdd(&hist[(u >> shift) & 255u], 1u);
            }
            __syncthreads();
            if (t == 0) {
                unsigned cum = 0u;
                for (int bin = 255; bin >= 0; bin--) {
                    if (cum + hist[bin] >= need) {
                        sPrefix = prefix | ((unsigned)bin << shift);
                        sNeed = need - cum;
                        break;
                    }
                    cum += hist[bin];
                }
            }
            __syncthreads();
            prefix = sPrefix;
            need = sNeed;
            pmask |= 255u << shift;
        }
    }
    // prefix is now the K-th largest key; the selection is every key above it and the first `need` equal to it.
    unsigned taken = 0u;
    for (int w0 = 0; w0 < W; w0 += QSA_THREADS) {
        const int wi = w0 + t;
        unsigned gt = 0u, eq = 0u;
        for (int bit = 0; bit < 32; bit++) {
            const int b = wi * 32 + bit;
            if (wi >= W || b >= nC) break;
            if (all) {
                gt |= 1u << bit;
                continue;
            }
            const unsigned u = qsa_key(sc[b]);
            if (u > prefix) gt |= 1u << bit;
            else if (u == prefix) eq |= 1u << bit;
        }
        unsigned total;
        const unsigned before = taken + qsa_block_scan(__popc(eq), scan, &total);
        unsigned keep = 0u;
        for (unsigned left = before < need ? need - before : 0u; left > 0u && eq != 0u; left--) {
            const unsigned low = eq & (0u - eq);
            keep |= low;
            eq ^= low;
        }
        unsigned word = gt | keep;
        if (tailOpen && wi == (nC >> 5)) word |= 1u << (nC & 31);
        if (wi < W) out[wi] = word;
        taken += total;
    }
}

// qsa_union: grid = tiles of R rows, QSA_THREADS threads. For each tile, the ascending union of its rows' blocks (sel, [M][W]) into
// ent (block ids) and emask (bit r: the tile's row r takes the block), entCap per tile, and the count into ecount.
__global__ void __launch_bounds__(QSA_THREADS) qsa_union(const unsigned* __restrict__ sel, int W, int M, int R, int entCap,
                                                         int* __restrict__ ent, unsigned* __restrict__ emask, int* __restrict__ ecount) {
    __shared__ unsigned scan[QSA_THREADS];
    const int tile = blockIdx.x, t = threadIdx.x;
    const int row0 = tile * R, nr = min(R, M - row0);
    unsigned run = 0u;
    for (int w0 = 0; w0 < W; w0 += QSA_THREADS) {
        const int wi = w0 + t;
        unsigned u = 0u;
        if (wi < W)
            for (int r = 0; r < nr; r++) u |= sel[(long)(row0 + r) * W + wi];
        unsigned total;
        unsigned off = run + qsa_block_scan(__popc(u), scan, &total);
        while (u != 0u) {
            const int bit = __ffs(u) - 1;
            u &= u - 1u;
            unsigned m = 0u;
            for (int r = 0; r < nr; r++) m |= ((sel[(long)(row0 + r) * W + wi] >> bit) & 1u) << r;
            const int id = wi * 32 + bit;
            if (off < (unsigned)entCap) {
                ent[(long)tile * entCap + off] = id;
                emask[(long)tile * entCap + off] = m;
            }
            off++;
        }
        run += total;
    }
    if (t == 0) ecount[tile] = min((int)run, entCap);
}

// qsa_reduce8 sums each of p[0..8) over the warp's 32 lanes in 9 shuffles: lane L returns the sum of p[(L>>2)&7].
__device__ __forceinline__ float qsa_reduce8(const float (&p)[8], int lane) {
    float a[4], b[2];
    bool hi = (lane & 16) != 0;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const float send = hi ? p[i] : p[i + 4];
        a[i] = __fadd_rn(hi ? p[i + 4] : p[i], __shfl_xor_sync(0xffffffffu, send, 16));
    }
    hi = (lane & 8) != 0;
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const float send = hi ? a[i] : a[i + 2];
        b[i] = __fadd_rn(hi ? a[i + 2] : a[i], __shfl_xor_sync(0xffffffffu, send, 8));
    }
    hi = (lane & 4) != 0;
    float c = __fadd_rn(hi ? b[1] : b[0], __shfl_xor_sync(0xffffffffu, hi ? b[0] : b[1], 4));
    c = __fadd_rn(c, __shfl_xor_sync(0xffffffffu, c, 2));
    return __fadd_rn(c, __shfl_xor_sync(0xffffffffu, c, 1));
}

// attn_qsa_rows: grid (nKV, tiles, splits), QSA_THREADS threads, dynamic shared memory 2*QSA_CHUNK*hd floats + 2*QSA_CHUNK words.
// q is [M][nH][hd]; the tile of rows R*tile.. reads ent/emask/ecount from qsa_union (block length `block`); key k of the union is
// position ent[k/block]*block + k%block. Query row r of the tile attends a key when its mask bit is set and the key is at or before
// startPos+row. With one split the context goes to ctx ([M][nH][hd]); with more, split s of (row, head) writes its unnormalised sum,
// running max and running sum to part[((row*nH+head)*splits + s)*(hd+2)], and attn_qsa_combine folds them. hd is a multiple of 32,
// at most 256; R*(nH/nKV) is at most QSA_WARPS*QSA_QPW.
__global__ void __launch_bounds__(QSA_THREADS, 1) attn_qsa_rows(const float* __restrict__ q, const KV_T* __restrict__ kc,
                                                             const KV_T* __restrict__ vc, const int* __restrict__ kvt,
                                                             const int* __restrict__ ent, const unsigned* __restrict__ emask,
                                                             const int* __restrict__ ecount, int entCap, int nH, int nKV, int hd,
                                                             int startPos, int M, int R, int block, float scale,
                                                             float* __restrict__ ctx, float* __restrict__ part) {
    extern __shared__ float smem[];
    float* sK = smem;
    float* sV = smem + QSA_CHUNK * hd;
    int* sPos = (int*)(sV + QSA_CHUNK * hd);
    unsigned* sMask = (unsigned*)(sPos + QSA_CHUNK);
    const int kvh = blockIdx.x, tile = blockIdx.y, split = blockIdx.z, nSplit = gridDim.z;
    const int G = nH / nKV, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, dpl = hd >> 5;
    const int row0 = tile * R, kvDim = nKV * hd, nq = R * G;
    const int nKeys = ecount[tile] * block;
    const int per = (nKeys + nSplit - 1) / nSplit;
    const int k0 = min(split * per, nKeys), k1 = min(k0 + per, nKeys);
    const int* te = ent + (long)tile * entCap;
    const unsigned* tm = emask + (long)tile * entCap;

    float qr[QSA_QPW][QSA_DPL], acc[QSA_QPW][QSA_DPL], mx[QSA_QPW], ls[QSA_QPW];
    bool on[QSA_QPW];
#pragma unroll
    for (int i = 0; i < QSA_QPW; i++) {
        const int qv = warp + QSA_WARPS * i;
        const int rr = qv / G, head = kvh * G + qv % G;
        on[i] = qv < nq && row0 + rr < M;
        mx[i] = QSA_NEG_INF;
        ls[i] = 0.0f;
#pragma unroll
        for (int d = 0; d < QSA_DPL; d++) {
            acc[i][d] = 0.0f;
            qr[i][d] = (on[i] && d < dpl) ? q[((long)(row0 + rr) * nH + head) * hd + lane + 32 * d] : 0.0f;
        }
    }
    for (int c0 = k0; c0 < k1; c0 += QSA_CHUNK) {
        const int nc = min(QSA_CHUNK, k1 - c0);
        __syncthreads();
        for (int e = threadIdx.x; e < nc * hd; e += QSA_THREADS) {
            const int kk = e / hd, d = e - kk * hd;
            const int k = c0 + kk, blk = k / block;
            const int pos = te[blk] * block + (k - blk * block);
            const long o = KV_ROW(kvt, pos) * kvDim + kvh * hd + d;
            sK[e] = KV_LD(kc + o);
            sV[e] = KV_LD(vc + o);
        }
        if (threadIdx.x < nc) {
            const int k = c0 + threadIdx.x, blk = k / block;
            const int pos = te[blk] * block + (k - blk * block);
            sPos[threadIdx.x] = pos;
            sMask[threadIdx.x] = tm[blk];
        }
        __syncthreads();
        for (int g0 = 0; g0 < nc; g0 += 8) {
#pragma unroll
            for (int i = 0; i < QSA_QPW; i++) {
                if (!on[i]) continue;
                float p[8];
#pragma unroll
                for (int kk = 0; kk < 8; kk++) {
                    p[kk] = 0.0f;
                    if (g0 + kk < nc) {
                        const float* kr = sK + (g0 + kk) * hd + lane;
#pragma unroll
                        for (int d = 0; d < QSA_DPL; d++)
                            if (d < dpl) p[kk] = __fmaf_rn(qr[i][d], kr[32 * d], p[kk]);
                    }
                }
                float s = qsa_reduce8(p, lane);
                const int kk = g0 + ((lane >> 2) & 7);
                const int rr = (warp + QSA_WARPS * i) / G;
                const bool ok = kk < nc && ((sMask[kk] >> rr) & 1u) != 0u && sPos[kk] <= startPos + row0 + rr;
                s = ok ? __fmul_rn(s, scale) : QSA_NEG_INF;
                float gm = s;
                gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, 4));
                gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, 8));
                gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, 16));
                const float mnew = fmaxf(mx[i], gm);
                if (mnew == QSA_NEG_INF) continue;
                const float alpha = expf(__fadd_rn(mx[i], -mnew));
                const float e = ok ? expf(__fadd_rn(s, -mnew)) : 0.0f;
                float gs = e;
                gs = __fadd_rn(gs, __shfl_xor_sync(0xffffffffu, gs, 4));
                gs = __fadd_rn(gs, __shfl_xor_sync(0xffffffffu, gs, 8));
                gs = __fadd_rn(gs, __shfl_xor_sync(0xffffffffu, gs, 16));
                ls[i] = __fmaf_rn(ls[i], alpha, gs);
                mx[i] = mnew;
#pragma unroll
                for (int d = 0; d < QSA_DPL; d++) acc[i][d] = __fmul_rn(acc[i][d], alpha);
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    const float wj = __shfl_sync(0xffffffffu, e, 4 * j);
                    if (g0 + j < nc) {
                        const float* vr = sV + (g0 + j) * hd + lane;
#pragma unroll
                        for (int d = 0; d < QSA_DPL; d++)
                            if (d < dpl) acc[i][d] = __fmaf_rn(wj, vr[32 * d], acc[i][d]);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < QSA_QPW; i++) {
        if (!on[i]) continue;
        const int qv = warp + QSA_WARPS * i;
        const int rr = qv / G, head = kvh * G + qv % G;
        const long qh = (long)(row0 + rr) * nH + head;
        if (nSplit == 1) {
            const float inv = ls[i] > 0.0f ? __fdiv_rn(1.0f, ls[i]) : 0.0f;
#pragma unroll
            for (int d = 0; d < QSA_DPL; d++)
                if (d < dpl) ctx[qh * hd + lane + 32 * d] = __fmul_rn(acc[i][d], inv);
            continue;
        }
        float* pp = part + (qh * nSplit + split) * (hd + 2);
#pragma unroll
        for (int d = 0; d < QSA_DPL; d++)
            if (d < dpl) pp[lane + 32 * d] = acc[i][d];
        if (lane == 0) {
            pp[hd] = mx[i];
            pp[hd + 1] = ls[i];
        }
    }
}

// attn_qsa_combine: grid (nH, M), hd threads. Folds attn_qsa_rows' splits of each (row, head) into ctx, in split order.
__global__ void attn_qsa_combine(const float* __restrict__ part, int nSplit, int nH, int hd, float* __restrict__ ctx) {
    const int h = blockIdx.x, row = blockIdx.y, d = threadIdx.x;
    const long qh = (long)row * nH + h;
    const float* pp = part + qh * nSplit * (hd + 2);
    float m = QSA_NEG_INF;
    for (int s = 0; s < nSplit; s++) m = fmaxf(m, pp[s * (hd + 2) + hd]);
    float num = 0.0f, den = 0.0f;
    for (int s = 0; s < nSplit; s++) {
        const float* ps = pp + s * (hd + 2);
        if (ps[hd] == QSA_NEG_INF) continue;
        const float w = expf(__fadd_rn(ps[hd], -m));
        den = __fmaf_rn(ps[hd + 1], w, den);
        num = __fmaf_rn(ps[d], w, num);
    }
    ctx[qh * hd + d] = den > 0.0f ? __fdiv_rn(num, den) : 0.0f;
}

} // extern "C"
