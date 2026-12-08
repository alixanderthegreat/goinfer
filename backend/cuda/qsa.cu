// qsa.cu — Qwen Sparse Attention (qwen4_moe): the lightning indexer and the block-sparse attention over the blocks it
// selects. The reference is the CPU indexer (Qwen4MoeTextQSAIndexer, then select_compression_indices, in transformers). One
// layer's call covers the query rows [startPos, startPos+M), M = 1 for decode:
//
//   - qsa_idx_query:    the indexer's query heads of each row, q-normed and rotated at the row's position (its m-RoPE triple in
//                       an image turn).
//   - qsa_idx_compress: each block the call completes: its raw key rows mean-pooled, k-normed, rotated at the block's first
//                       position (that row's m-RoPE triple in an image turn), written to the compressed key cache. Rows before
//                       startPos come from the tail slots.
//   - qsa_idx_tail:     the raw key rows of the block still filling, kept in its slots for the next call.
//   - qsa_idx_scores:   score[row][b] = Σ_h relu(q_h·k_b) · scale over the row's complete blocks, row tiles × block tiles.
//   - qsa_idx_scores_wide: the same scores, bit for bit, in wider tiles with float4 shared reads, for a prefill chunk.
//   - qsa_idx_scores_row: the same scores, bit for bit, one thread a block, for a decoded row.
//   - qsa_topk:         each row's selection as a bitmap over blocks: the top K complete blocks (an exact radix select, equal
//                       scores taking the lower block first), every complete block at or under the budget, and the row's own
//                       unfinished block, which is outside the budget. A row that completes a block makes it an ordinary
//                       candidate, which can lose.
//   - qsa_union:        per tile of R rows, the ascending union of the rows' blocks with a row mask per block.
//   - attn_qsa_rows:    the attention of one KV head's query heads for a tile of rows over the tile's union, one row taking only
//                       its own blocks and keys at or before its position; GQA-aware (each staged K/V row serves every query head
//                       of its group), split over the union's keys on grid z.
//   - attn_qsa_rows_mma: attn_qsa_rows on tensor cores, for a prefill chunk: the same union, row masks and output, the scores
//                       transposed (16 keys x the tile's 8 query vectors) so a warp multiplies only its own tile's keys.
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
#define QSA_SCW_ROWS 64  // qsa_idx_scores_wide's tile: rows (4 a thread) x blocks (8 a thread), QSA_SCW_K dims staged a step
#define QSA_SCW_BLKS 128
#define QSA_SCW_K 16
#define QSA_NEG_INF __int_as_float(0xff800000) // NVRTC has no host <math.h>, so no INFINITY
#define QSA_MAX_IDX 1024 // the most indexer threads one row's query or one block's key takes (heads*dim, dim)
#define QSA_MMA_WARPS 4  // warps of attn_qsa_rows_mma, each one tile of 8 (row, query head) pairs
#define QSA_MMA_KEYS 16  // keys a warp of attn_qsa_rows_mma takes a step: the m16 of its score tile

extern "C" {

// qsa_mrope_pos is frequency f's rotation position for the m-RoPE triple (pT, pH, pW), rope_mrope_prefill.cu's mrope_pos: mode 0
// contiguous sections (f < sec0 temporal, f < sec1 height, else width), mode 1 interleaved (f%3 == 1 && f < sec0 height,
// f%3 == 2 && f < sec1 width, else temporal). A text row's three are equal, so it rotates at its one position under either mode.
__device__ __forceinline__ int qsa_mrope_pos(int f, int pT, int pH, int pW, int sec0, int sec1, int mode) {
    if (mode == 0) return (f < sec0) ? pT : (f < sec1 ? pH : pW);
    if (f % 3 == 1 && f < sec0) return pH;
    if (f % 3 == 2 && f < sec1) return pW;
    return pT;
}

// qsa_norm_rope normalises then rotates one head of n values (thread d holds x, sx is the head's n values in shared memory, inv
// the head's 1/rms): y = (x*inv)*(addOne ? 1+w : w), then the NeoX rotation of the first 2*rhalf dims, frequency f at
// qsa_mrope_pos(f, pT, pH, pW), cos and sin in double. Returns the thread's output value.
__device__ __forceinline__ float qsa_norm_rope(float* sx, int d, float x, float inv, const float* w, int addOne,
                                               const double* invFreq, int rhalf, int pT, int pH, int pW, int sec0, int sec1,
                                               int mode, double mscale) {
    const float wv = addOne ? __fadd_rn(1.0f, w[d]) : w[d];
    const float y = __fmul_rn(__fmul_rn(x, inv), wv);
    __syncthreads();
    sx[d] = y;
    __syncthreads();
    if (d >= 2 * rhalf) return y;
    const int f = d < rhalf ? d : d - rhalf;
    // sincospi reduces its argument exactly, so no Payne-Hanek slow path (and no local memory) is linked in.
    double s, c;
    const int pos = qsa_mrope_pos(f, pT, pH, pW, sec0, sec1, mode);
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
// qo receives [M][heads*dim]. Row r rotates at startPos+r, or, when rT is not null, at its m-RoPE triple (rT[r], rH[r], rW[r])
// under (sec0, sec1, mode).
__global__ void qsa_idx_query(const float* __restrict__ qk, int ldqk, const float* __restrict__ w, const double* __restrict__ invFreq,
                              int heads, int dim, int rhalf, int startPos, double eps, int addOne, double mscale, float* __restrict__ qo,
                              const int* __restrict__ rT, const int* __restrict__ rH, const int* __restrict__ rW, int sec0, int sec1,
                              int mode) {
    __shared__ float sx[QSA_MAX_IDX];
    __shared__ float sInv[QSA_MAX_IDX / 16];
    const int r = blockIdx.x, t = threadIdx.x;
    const int h = t / dim, d = t - h * dim, off = h * dim;
    const float x = qk[(long)r * ldqk + t];
    sx[t] = x;
    __syncthreads();
    if (d == 0) qsa_inv_rms(sx + off, dim, eps, &sInv[h]);
    __syncthreads();
    const int pT = rT ? rT[r] : startPos + r, pH = rT ? rH[r] : pT, pW = rT ? rW[r] : pT;
    const float y = qsa_norm_rope(sx + off, d, x, sInv[h], w, addOne, invFreq, rhalf, pT, pH, pW, sec0, sec1, mode, mscale);
    qo[(long)r * heads * dim + t] = y;
}

// qsa_idx_compress: grid = the blocks this call completes, from bFirst; dim threads. A block's rows at positions before startPos
// are read from tail (slot pos % block), the others from qk's key head (column qkOff). keys is [blocks][dim]. Block b rotates at
// its first position b*block plus delta, or, for b below nbpos, at the m-RoPE triple bpos[3b..3b+2] of its first row under
// (sec0, sec1, mode): transformers keeps the group-start cos/sin.
__global__ void qsa_idx_compress(const float* __restrict__ qk, int ldqk, int qkOff, const float* __restrict__ tail,
                                 const float* __restrict__ w, const double* __restrict__ invFreq, int dim, int rhalf, int block,
                                 int startPos, int bFirst, double eps, int addOne, double mscale, float* __restrict__ keys,
                                 const int* __restrict__ bpos, int nbpos, int delta, int sec0, int sec1, int mode) {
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
    const bool tri = bpos != nullptr && b < nbpos;
    const int pT = tri ? bpos[3 * b] : b * block + delta, pH = tri ? bpos[3 * b + 1] : pT, pW = tri ? bpos[3 * b + 2] : pT;
    const float y = qsa_norm_rope(sx, d, m, sInv, w, addOne, invFreq, rhalf, pT, pH, pW, sec0, sec1, mode, mscale);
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

// qsa_idx_scores_wide: qsa_idx_scores over QSA_SCW_ROWS x QSA_SCW_BLKS tiles, grid (block tiles, row tiles), QSA_THREADS threads.
// Thread (ty, tx) holds rows ty*4.. +3 and blocks tx*4.. +3 and 64+tx*4.. +3; each dot still multiplies and adds unfused in dim order
// and the heads' relu terms are summed in head order, so every score equals qsa_idx_scores'. A warp whose rows are all past M skips
// the arithmetic.
__global__ void __launch_bounds__(QSA_THREADS) qsa_idx_scores_wide(const float* __restrict__ qo, const float* __restrict__ keys, int heads,
                                                                   int dim, int block, int startPos, int M, float scale, int ldS,
                                                                   float* __restrict__ scores) {
    __shared__ __align__(16) float sQ[QSA_SCW_K][QSA_SCW_ROWS + 4];
    __shared__ __align__(16) float sK[QSA_SCW_K][QSA_SCW_BLKS + 4];
    const int b0 = blockIdx.x * QSA_SCW_BLKS, r0 = blockIdx.y * QSA_SCW_ROWS;
    const int rLast = min(r0 + QSA_SCW_ROWS, M) - 1;
    const int nBlk = (startPos + rLast + 1) / block;
    if (b0 >= nBlk) return;
    const int tx = threadIdx.x & 15, ty = threadIdx.x >> 4;
    const int warpRow0 = r0 + 8 * (threadIdx.x >> 5);
    const bool busy = warpRow0 < M;
    float acc[4][8];
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 8; j++) acc[i][j] = 0.0f;
    for (int h = 0; h < heads; h++) {
        float dot[4][8];
#pragma unroll
        for (int i = 0; i < 4; i++)
#pragma unroll
            for (int j = 0; j < 8; j++) dot[i][j] = 0.0f;
        for (int k0 = 0; k0 < dim; k0 += QSA_SCW_K) {
            const int kw = min(QSA_SCW_K, dim - k0);
            for (int e = threadIdx.x; e < QSA_SCW_ROWS * QSA_SCW_K; e += QSA_THREADS) {
                const int rr = e / QSA_SCW_K, c = e % QSA_SCW_K;
                const int row = r0 + rr;
                sQ[c][rr] = (row < M && c < kw) ? qo[((long)row * heads + h) * dim + k0 + c] : 0.0f;
            }
            for (int e = threadIdx.x; e < QSA_SCW_BLKS * QSA_SCW_K; e += QSA_THREADS) {
                const int bb = e / QSA_SCW_K, c = e % QSA_SCW_K;
                const int blk = b0 + bb;
                sK[c][bb] = (blk < nBlk && c < kw) ? keys[(long)blk * dim + k0 + c] : 0.0f;
            }
            __syncthreads();
            if (busy) {
                for (int c = 0; c < kw; c++) {
                    const float4 qv = *reinterpret_cast<const float4*>(&sQ[c][4 * ty]);
                    const float4 ka = *reinterpret_cast<const float4*>(&sK[c][4 * tx]);
                    const float4 kb = *reinterpret_cast<const float4*>(&sK[c][64 + 4 * tx]);
                    const float qa[4] = {qv.x, qv.y, qv.z, qv.w};
                    const float kk[8] = {ka.x, ka.y, ka.z, ka.w, kb.x, kb.y, kb.z, kb.w};
#pragma unroll
                    for (int i = 0; i < 4; i++)
#pragma unroll
                        for (int j = 0; j < 8; j++) dot[i][j] = __fadd_rn(dot[i][j], __fmul_rn(qa[i], kk[j]));
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (int i = 0; i < 4; i++)
#pragma unroll
            for (int j = 0; j < 8; j++) acc[i][j] = __fadd_rn(acc[i][j], fmaxf(dot[i][j], 0.0f));
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int row = r0 + 4 * ty + i;
        if (row >= M) continue;
        const int nb = (startPos + row + 1) / block;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const int blk = b0 + (j < 4 ? 4 * tx + j : 60 + 4 * tx + j);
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


// qsa_mma is D += A·B for one m16n8k8 f16 tile with f32 accumulators (the fragment layouts of attn_fused_sk.cu's mma_m16n8k8_f32).
__device__ __forceinline__ void qsa_mma(float (&d)[4], unsigned a0, unsigned a1, unsigned b0) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(b0));
}

// qsa_trans8 transposes the warp's 8x8 f16 matrix held one half2 a lane (row lane/4, columns 2*(lane%4) and +1): lane L receives
// column L/4's entries at rows 2*(L%4) and +1, from the two lanes holding those rows.
__device__ __forceinline__ unsigned qsa_trans8(unsigned x, int lane) {
    const int r = lane >> 2, c = lane & 3;
    const unsigned a = __shfl_sync(0xffffffffu, x, 8 * c + (r >> 1)), b = __shfl_sync(0xffffffffu, x, 8 * c + 4 + (r >> 1));
    return __byte_perm(a, b, (r & 1) ? 0x7632u : 0x5410u);
}

__device__ __forceinline__ unsigned qsa_h2(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<unsigned*>(&h);
}

// qsa_ld_h is N consecutive elements from p (N a multiple of 2, p aligned to N elements when vec) as N/2 half2 words: one or two
// vector loads when vec, else element by element (the same values).
template <int N>
__device__ __forceinline__ void qsa_ld_h(const KV_T* __restrict__ p, bool vec, unsigned (&h)[N / 2]) {
#ifdef KV_F16
    if (vec && N % 8 == 0) {
#pragma unroll
        for (int i = 0; i < N / 8; i++) {
            const uint4 u = reinterpret_cast<const uint4*>(p)[i];
            h[4 * i] = u.x;
            h[4 * i + 1] = u.y;
            h[4 * i + 2] = u.z;
            h[4 * i + 3] = u.w;
        }
        return;
    }
    if (vec && N == 4) {
        const uint2 u = *reinterpret_cast<const uint2*>(p);
        h[0] = u.x;
        h[N / 2 - 1] = u.y;
        return;
    }
#else
    if (vec && N % 4 == 0) {
#pragma unroll
        for (int i = 0; i < N / 4; i++) {
            const float4 f = reinterpret_cast<const float4*>(p)[i];
            h[2 * i] = qsa_h2(f.x, f.y);
            h[2 * i + 1] = qsa_h2(f.z, f.w);
        }
        return;
    }
#endif
#pragma unroll
    for (int i = 0; i < N / 2; i++) {
        __half2 v = __halves2half2(KV_LDH(p + 2 * i), KV_LDH(p + 2 * i + 1));
        h[i] = *reinterpret_cast<unsigned*>(&v);
    }
}

// attn_qsa_mma_impl is attn_qsa_rows on tensor cores at head dim HD. Each warp is one tile of R = 8/G rows: its 8 query vectors n (tile
// row n/G, head kvh*G + n%G) are the n8 of every mma, and the tile's union is walked 16 keys at a time:
//
//   S^T (16 keys x 8) = K · Q^T, over HD/8 k8 steps. The head dims are permuted (the same for K and Q, so the dot is unchanged): step c
//   takes dims 32*(c/4) + 8*(lane%4) + 2*(c%4) and +1, so a lane loads 8 contiguous dims of each key row it holds.
//   Each (key, vector) is masked as attn_qsa_rows masks it, then an online softmax per vector (a lane holds vectors 2*(lane%4), +1).
//   O^T (HD x 8) += V^T · P^T: P (f16) is transposed in registers into the B operand; output dim d = r*(HD/16) + t is row r of m16 tile
//   t, so a lane loads HD/16 contiguous dims of each value row it holds.
//
// K and V are read from the cache straight into fragments (no shared memory, no barrier: a warp past the last tile returns).
template <int HD>
__device__ __forceinline__ void attn_qsa_mma_impl(const float* __restrict__ q, const KV_T* __restrict__ kc, const KV_T* __restrict__ vc,
                                                  const int* __restrict__ kvt, const int* __restrict__ ent,
                                                  const unsigned* __restrict__ emask, const int* __restrict__ ecount, int entCap, int nH,
                                                  int nKV, int startPos, int M, int R, int block, float scale, float* __restrict__ ctx,
                                                  float* __restrict__ part) {
    constexpr int KC = HD / 8, OT = HD / 16, JB = HD / 32;
    const unsigned full = 0xffffffffu;
    const int lane = threadIdx.x & 31, q4 = lane & 3, r8 = lane >> 2;
    const int kvh = blockIdx.x, tile = blockIdx.y * QSA_MMA_WARPS + (threadIdx.x >> 5), split = blockIdx.z, nSplit = gridDim.z;
    const int G = nH / nKV, row0 = tile * R;
    if (row0 >= M) return;
    const int kvDim = nKV * HD;
    const bool vec = ((reinterpret_cast<unsigned long long>(kc) | reinterpret_cast<unsigned long long>(vc)) & 15) == 0;

    // Q^T, the B operand of every score step: this lane's column is vector r8.
    unsigned qf[KC];
    {
        const int row = row0 + r8 / G;
        const float* qp = q + ((long)row * nH + kvh * G + r8 % G) * HD + 8 * q4;
#pragma unroll
        for (int j = 0; j < JB; j++) {
            float4 a = make_float4(0.f, 0.f, 0.f, 0.f), b = a;
            if (row < M) {
                a = *reinterpret_cast<const float4*>(&qp[32 * j]);
                b = *reinterpret_cast<const float4*>(&qp[32 * j + 4]);
            }
            qf[4 * j] = qsa_h2(a.x, a.y);
            qf[4 * j + 1] = qsa_h2(a.z, a.w);
            qf[4 * j + 2] = qsa_h2(b.x, b.y);
            qf[4 * j + 3] = qsa_h2(b.z, b.w);
        }
    }
    // This lane's two C columns (vectors 2*q4 and +1): their tile rows and the last position each may attend.
    const int cr0 = (2 * q4) / G, cr1 = (2 * q4 + 1) / G;
    const int lim0 = startPos + row0 + cr0, lim1 = startPos + row0 + cr1;
    float mRun0 = -1e30f, mRun1 = -1e30f, lRun0 = 0.f, lRun1 = 0.f;
    float acc[OT][4];
#pragma unroll
    for (int t = 0; t < OT; t++) {
        acc[t][0] = 0.f;
        acc[t][1] = 0.f;
        acc[t][2] = 0.f;
        acc[t][3] = 0.f;
    }

    const int* te = ent + (long)tile * entCap;
    const unsigned* tm = emask + (long)tile * entCap;
    const int nKeys = ecount[tile] * block;
    const int per = ((nKeys + nSplit - 1) / nSplit + QSA_MMA_KEYS - 1) / QSA_MMA_KEYS * QSA_MMA_KEYS;
    const int lo = min(split * per, nKeys), hi = min(lo + per, nKeys);
    for (int s0 = lo; s0 < hi; s0 += QSA_MMA_KEYS) {
        // Lane L describes key s0 + L%16: its cache row offset, position and row mask (a key past hi: none, offset 0, never attended).
        long ro = 0;
        int pos = 0x7fffffff;
        unsigned msk = 0u;
        {
            const int k = s0 + (lane & 15);
            if (k < hi) {
                const int blk = k / block;
                const int p = te[blk] * block + (k - blk * block);
                pos = p;
                msk = tm[blk];
                const long r = KV_ROW(kvt, p) * kvDim + kvh * HD;
                ro = r;
            }
        }
        // ---- S^T = K · Q^T: rows (keys) r8 and r8+8 ----
        float sa[4] = {0.f, 0.f, 0.f, 0.f}, sb[4] = {0.f, 0.f, 0.f, 0.f};
        {
            const long kr0 = __shfl_sync(full, ro, r8), kr1 = __shfl_sync(full, ro, r8 + 8);
            const KV_T* kp0 = kc + kr0 + 8 * q4;
            const KV_T* kp1 = kc + kr1 + 8 * q4;
            unsigned k0[JB * 4], k1[JB * 4];
#pragma unroll
            for (int j = 0; j < JB; j++) {
                unsigned h0[4], h1[4];
                qsa_ld_h<8>(&kp0[32 * j], vec, h0);
                qsa_ld_h<8>(&kp1[32 * j], vec, h1);
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    k0[4 * j + i] = h0[i];
                    k1[4 * j + i] = h1[i];
                }
            }
            // two accumulator chains, the even and the odd k8 steps, summed after
#pragma unroll
            for (int c = 0; c < KC; c += 2) {
                qsa_mma(sa, k0[c], k1[c], qf[c]);
                qsa_mma(sb, k0[c + 1], k1[c + 1], qf[c + 1]);
            }
        }
        // ---- mask + online softmax per vector; C: c0,c1 = key r8 at vectors 2*q4, +1; c2,c3 = key r8+8 ----
        const int pA = __shfl_sync(full, pos, r8), pB = __shfl_sync(full, pos, r8 + 8);
        const unsigned mA = __shfl_sync(full, msk, r8), mB = __shfl_sync(full, msk, r8 + 8);
        const float x0 = (((mA >> cr0) & 1u) && pA <= lim0) ? __fmul_rn(__fadd_rn(sa[0], sb[0]), scale) : -1e30f;
        const float x1 = (((mA >> cr1) & 1u) && pA <= lim1) ? __fmul_rn(__fadd_rn(sa[1], sb[1]), scale) : -1e30f;
        const float x2 = (((mB >> cr0) & 1u) && pB <= lim0) ? __fmul_rn(__fadd_rn(sa[2], sb[2]), scale) : -1e30f;
        const float x3 = (((mB >> cr1) & 1u) && pB <= lim1) ? __fmul_rn(__fadd_rn(sa[3], sb[3]), scale) : -1e30f;
        float t0 = fmaxf(x0, x2), t1 = fmaxf(x1, x3);
#pragma unroll
        for (int off = 4; off <= 16; off <<= 1) {
            t0 = fmaxf(t0, __shfl_xor_sync(full, t0, off));
            t1 = fmaxf(t1, __shfl_xor_sync(full, t1, off));
        }
        const float mNew0 = fmaxf(mRun0, t0), mNew1 = fmaxf(mRun1, t1);
        const float alpha0 = __expf(mRun0 - mNew0), alpha1 = __expf(mRun1 - mNew1);
        // A vector with no valid key yet keeps its max at the sentinel; exp() of its masked scores would be 1, so it takes none.
        const bool live0 = mNew0 > -1e29f, live1 = mNew1 > -1e29f;
        const float p0 = live0 ? __expf(x0 - mNew0) : 0.f, p2 = live0 ? __expf(x2 - mNew0) : 0.f;
        const float p1 = live1 ? __expf(x1 - mNew1) : 0.f, p3 = live1 ? __expf(x3 - mNew1) : 0.f;
        float u0 = __fadd_rn(p0, p2), u1 = __fadd_rn(p1, p3);
#pragma unroll
        for (int off = 4; off <= 16; off <<= 1) {
            u0 = __fadd_rn(u0, __shfl_xor_sync(full, u0, off));
            u1 = __fadd_rn(u1, __shfl_xor_sync(full, u1, off));
        }
        lRun0 = __fmaf_rn(alpha0, lRun0, u0);
        lRun1 = __fmaf_rn(alpha1, lRun1, u1);
        mRun0 = mNew0;
        mRun1 = mNew1;
#pragma unroll
        for (int t = 0; t < OT; t++) {
            acc[t][0] = __fmul_rn(acc[t][0], alpha0);
            acc[t][1] = __fmul_rn(acc[t][1], alpha1);
            acc[t][2] = __fmul_rn(acc[t][2], alpha0);
            acc[t][3] = __fmul_rn(acc[t][3], alpha1);
        }
        // P^T as B: keys 0..7 and 8..15, each 8x8 block transposed so a lane holds keys 2*q4, +1 of vector r8.
        const unsigned pb0 = qsa_trans8(qsa_h2(p0, p1), lane), pb1 = qsa_trans8(qsa_h2(p2, p3), lane);
        // ---- O^T += V^T · P^T: value rows 2*q4, +1 (step 0) and 8+2*q4, +1 (step 1); output rows r8 and r8+8 of each tile ----
#pragma unroll
        for (int st = 0; st < 2; st++) {
            const long va = __shfl_sync(full, ro, 8 * st + 2 * q4), vb = __shfl_sync(full, ro, 8 * st + 2 * q4 + 1);
            unsigned a0[OT / 2], a1[OT / 2], b0[OT / 2], b1[OT / 2];
            const KV_T* vpa = vc + va + r8 * OT;
            const KV_T* vpb = vc + vb + r8 * OT;
            qsa_ld_h<OT>(vpa, vec, a0);
            qsa_ld_h<OT>(&vpa[8 * OT], vec, a1);
            qsa_ld_h<OT>(vpb, vec, b0);
            qsa_ld_h<OT>(&vpb[8 * OT], vec, b1);
            const unsigned pb = st == 0 ? pb0 : pb1;
#pragma unroll
            for (int t = 0; t < OT; t++) {
                // half t%2 of word t/2, from the two keys: (key 2*q4, key 2*q4+1) at output rows r8 and r8+8
                const unsigned sel = (t & 1) ? 0x7632u : 0x5410u;
                qsa_mma(acc[t], __byte_perm(a0[t / 2], b0[t / 2], sel), __byte_perm(a1[t / 2], b1[t / 2], sel), pb);
            }
        }
    }

    // ---- one split: normalise into ctx; several: this split's unnormalised sum, max and denominator, attn_qsa_rows' part layout ----
#pragma unroll
    for (int e = 0; e < 2; e++) {
        const int n = 2 * q4 + e, row = row0 + n / G;
        if (row >= M) continue;
        const long qh = (long)row * nH + kvh * G + n % G;
        const float mR = e == 0 ? mRun0 : mRun1, lR = e == 0 ? lRun0 : lRun1;
        if (nSplit == 1) {
            const float inv = lR > 0.f ? __fdiv_rn(1.0f, lR) : 0.f;
            float* o = ctx + qh * HD;
#pragma unroll
            for (int t = 0; t < OT; t++) {
                o[r8 * OT + t] = __fmul_rn(acc[t][e], inv);
                o[(r8 + 8) * OT + t] = __fmul_rn(acc[t][2 + e], inv);
            }
            continue;
        }
        float* pp = part + (qh * nSplit + split) * (HD + 2);
#pragma unroll
        for (int t = 0; t < OT; t++) {
            pp[r8 * OT + t] = acc[t][e];
            pp[(r8 + 8) * OT + t] = acc[t][2 + e];
        }
        if (r8 == 0) {
            pp[HD] = mR > -1e29f ? mR : QSA_NEG_INF;
            pp[HD + 1] = lR;
        }
    }
}

// attn_qsa_rows_mma: grid (nKV, ceil(tiles/QSA_MMA_WARPS), splits), 32*QSA_MMA_WARPS threads, no shared memory. The arguments and
// outputs are attn_qsa_rows', with the union built for R = 8/G rows a tile (G = nH/nKV divides 8); hd is 32, 64, 128 or 256.
extern "C" __global__ void __launch_bounds__(QSA_MMA_WARPS * 32)
    attn_qsa_rows_mma(const float* __restrict__ q, const KV_T* __restrict__ kc, const KV_T* __restrict__ vc, const int* __restrict__ kvt,
                      const int* __restrict__ ent, const unsigned* __restrict__ emask, const int* __restrict__ ecount, int entCap, int nH,
                      int nKV, int hd, int startPos, int M, int R, int block, float scale, float* __restrict__ ctx,
                      float* __restrict__ part) {
    switch (hd) {
    case 32:
        attn_qsa_mma_impl<32>(q, kc, vc, kvt, ent, emask, ecount, entCap, nH, nKV, startPos, M, R, block, scale, ctx, part);
        break;
    case 64:
        attn_qsa_mma_impl<64>(q, kc, vc, kvt, ent, emask, ecount, entCap, nH, nKV, startPos, M, R, block, scale, ctx, part);
        break;
    case 128:
        attn_qsa_mma_impl<128>(q, kc, vc, kvt, ent, emask, ecount, entCap, nH, nKV, startPos, M, R, block, scale, ctx, part);
        break;
    case 256:
        attn_qsa_mma_impl<256>(q, kc, vc, kvt, ent, emask, ecount, entCap, nH, nKV, startPos, M, R, block, scale, ctx, part);
        break;
    }
}

// qsa_idx_scores_row: qsa_idx_scores for a decoded row, one thread a complete block, grid (ceil(nBlk/QSA_THREADS), M), QSA_THREADS
// threads; the row's query (heads*dim <= QSA_MAX_IDX) is staged in shared memory, the block's key read as float4 (dim a multiple of 4).
// Each score is qsa_idx_scores' float sequence: every head's dot multiplied and added unfused in dim order, the heads' relu terms
// added in head order, the sum multiplied once by scale; so every score is the same bits, without a 32-row tile for one row.
extern "C" __global__ void __launch_bounds__(QSA_THREADS) qsa_idx_scores_row(const float* __restrict__ qo, const float* __restrict__ keys,
                                                                            int heads, int dim, int block, int startPos, int M,
                                                                            float scale, int ldS, float* __restrict__ scores) {
    __shared__ float sQ[QSA_MAX_IDX];
    const int row = blockIdx.y;
    if (row >= M) return;
    const int nb = (startPos + row + 1) / block;
    const int b0 = blockIdx.x * QSA_THREADS;
    if (b0 >= nb) return; // the whole CTA, before its barrier
    for (int e = threadIdx.x; e < heads * dim; e += QSA_THREADS) sQ[e] = qo[(long)row * heads * dim + e];
    __syncthreads();
    const int blk = b0 + threadIdx.x;
    if (blk >= nb) return;
    const float4* kr = reinterpret_cast<const float4*>(keys + (long)blk * dim);
    float acc = 0.0f;
    for (int h = 0; h < heads; h++) {
        const float* qh = sQ + h * dim;
        float dot = 0.0f;
        for (int c4 = 0; c4 < dim / 4; c4++) {
            const float4 k = kr[c4];
            const int c = 4 * c4;
            dot = __fadd_rn(dot, __fmul_rn(qh[c], k.x));
            dot = __fadd_rn(dot, __fmul_rn(qh[c + 1], k.y));
            dot = __fadd_rn(dot, __fmul_rn(qh[c + 2], k.z));
            dot = __fadd_rn(dot, __fmul_rn(qh[c + 3], k.w));
        }
        acc = __fadd_rn(acc, fmaxf(dot, 0.0f));
    }
    scores[(long)row * ldS + blk] = __fmul_rn(acc, scale);
}
