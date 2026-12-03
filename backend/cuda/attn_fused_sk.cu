// attn_fused_sk.cu -- the fused prefill attention with its keys split across blocks (split-K, as flash-decoding does), for a
// pass whose (head, query tile) grid is too small to fill the device: a long prompt's continuation cut into short chunks, or a
// 256-row pass at hd 256 (24 heads x 4 tiles = 96 blocks, at most two resident on an SM at 254 registers a thread).
//
// attn_fused_sk_impl is attn_fused_bm.cu's attn_fused_impl (vectorised K/V staging, BM x BN tiles) with two changes:
//   1. blockIdx.z picks a split: keys [lo, lo + keysPerSplit) of the tile's union range, keysPerSplit a multiple of BN. The sink
//      (gpt-oss) seeds split 0 only.
//   2. with ctx set (one split) it normalises and stores as attn_fused does; otherwise each block stores its unnormalised O and
//      each row's running (max, sum) to partO / partML, and attn_sk_combine folds the splits: m = max_z m_z, O = sum_z exp(m_z - m) O_z, l = sum_z exp(m_z - m) l_z, ctx = O / l.
// A split that holds no key of a row leaves (-1e30, 0, 0), which the fold weighs to nothing.
//
// Not bit-identical to attn_fused: the splits re-associate the softmax fold, the same category (and the same gate) as the fused
// kernel's own online rescale against attn_batched.
//
// Regenerate with:  ./build_ptx.sh attn_fused_sk
#include <cuda_fp16.h>
#include "kvtype.cuh"
#include "kvpage.cuh"
#include "attnscore.cuh"

#define KPAD 8          // half-elements of padding per row, to break shared-memory bank conflicts

__device__ __forceinline__ void mma_m16n8k8_f32(float &d0, float &d1, float &d2, float &d3,
                                                unsigned int a0, unsigned int a1, unsigned int b0,
                                                float c0, float c1, float c2, float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(b0), "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

#ifdef KV_I8
// One 8-byte K/V load of 8 int8 elements: the f16 build's element count, so the batching in stage_tile_vec is the f16 build's. Each element
// is dequantized with its row's scale and rounded to f16 (KV_LDHS's value).
union kv_vec16 {
    uint2 u;
    signed char c[8];
};
#define KV_VEC_T uint2
constexpr int KV_VW = 8;

__device__ __forceinline__ __half kv_vec_half_s(const kv_vec16& v, int j, float sc) { return __float2half_rn((float)v.c[j] * sc); }
#define KV_VEC_HALF(v, j, sc) kv_vec_half_s(v, j, sc)
#else
// One 16-byte K/V load: 4 f32 or 8 f16 elements.
union kv_vec16 {
    uint4 u;
    float f[4];
    __half h[8];
};
#define KV_VEC_T uint4
constexpr int KV_VW = 16 / (int)sizeof(KV_T);

__device__ __forceinline__ __half kv_vec_half(const kv_vec16& v, int j) {
#ifdef KV_F16
    return v.h[j];
#else
    return __float2half_rn(v.f[j]);
#endif
}
#define KV_VEC_HALF(v, j, sc) kv_vec_half(v, j)
#endif

// stage_tile_vec stages one FULL key tile (BN keys) of K as Ksh[BN][kStride] and V as Vtsh[HD][vStride], the same halves
// the scalar staging writes, with vector loads (16 bytes; 8 bytes of int8 in the i8 build) issued a batch at a time before any of them is converted or stored. K
// lanes run along a key row (coalesced). V lanes run along key pairs: each lane loads two rows and stores half2(key,
// key+1) per column, so a warp's V^T stores land on distinct banks. rowOf(kk) is key kk's row in the cache.
template <int HD, int BM, int BN, int kStride, int vStride, typename RowOf>
__device__ __forceinline__ void stage_tile_vec(const KV_T* __restrict__ kc, const KV_T* __restrict__ vc, long colOff,
                                               __half* Ksh, __half* Vtsh, RowOf rowOf, int kvDim KV_SCALE_PARAMS) {
    constexpr int NT = (BM / 16) * 32;
    constexpr int DV = HD / KV_VW;          // vector loads a key row
    constexpr int NK = BN * DV;             // K loads a tile
    constexpr int NV = (BN / 2) * DV;       // V units (two loads each) a tile
    // Loads in flight a batch: at hd 256 Q and the O accumulator already hold ~192 registers a thread, so the batch is held to 2 K
    // loads and 1 V pair to stay out of local memory (251 registers, no spill at sm_120); attn_fused_bm.cu's 8 and 4 spill 420 bytes
    // here, and 4 and 2 still spill 284.
    constexpr int KB = HD >= 256 ? 2 : 8, VB = HD >= 256 ? 1 : 4;
    constexpr int BK = (NK / NT) < KB ? (NK / NT) : KB;
    constexpr int BV = (NV / NT) < VB ? (NV / NT) : VB;
    static_assert(NK % (NT * BK) == 0 && NV % (NT * BV) == 0, "a full tile divides into whole batches");
    const int tid = threadIdx.x;
#pragma unroll 1
    for (int base = 0; base < NK; base += NT * BK) {
        kv_vec16 r[BK];
#pragma unroll
        for (int i = 0; i < BK; i++) {
            const int v = base + i * NT + tid, kk = v / DV, dv = v - kk * DV;
            const KV_T* src = kc + rowOf(kk) * kvDim + colOff + dv * KV_VW;
            r[i].u = *reinterpret_cast<const KV_VEC_T*>(src);
        }
#pragma unroll
        for (int i = 0; i < BK; i++) {
            const int v = base + i * NT + tid, kk = v / DV, dv = v - kk * DV;
            __half* dst = &Ksh[kk * kStride + dv * KV_VW];
#ifdef KV_F16
            *reinterpret_cast<uint4*>(dst) = r[i].u;
#elif defined(KV_I8)
            const float sk = kscl[rowOf(kk) * (kvDim / HD) + colOff / HD];
            __half2 a = __floats2half2_rn((float)r[i].c[0] * sk, (float)r[i].c[1] * sk);
            __half2 b = __floats2half2_rn((float)r[i].c[2] * sk, (float)r[i].c[3] * sk);
            __half2 c = __floats2half2_rn((float)r[i].c[4] * sk, (float)r[i].c[5] * sk);
            __half2 e = __floats2half2_rn((float)r[i].c[6] * sk, (float)r[i].c[7] * sk);
            uint4 w;
            w.x = *reinterpret_cast<unsigned int*>(&a);
            w.y = *reinterpret_cast<unsigned int*>(&b);
            w.z = *reinterpret_cast<unsigned int*>(&c);
            w.w = *reinterpret_cast<unsigned int*>(&e);
            *reinterpret_cast<uint4*>(dst) = w;
#else
            __half2 a = __floats2half2_rn(r[i].f[0], r[i].f[1]);
            __half2 b = __floats2half2_rn(r[i].f[2], r[i].f[3]);
            uint2 w;
            w.x = *reinterpret_cast<unsigned int*>(&a);
            w.y = *reinterpret_cast<unsigned int*>(&b);
            *reinterpret_cast<uint2*>(dst) = w;
#endif
        }
    }
#pragma unroll 1
    for (int base = 0; base < NV; base += NT * BV) {
        kv_vec16 r0[BV], r1[BV];
#pragma unroll
        for (int i = 0; i < BV; i++) {
            const int u = base + i * NT + tid, kp = u % (BN / 2), dv = u / (BN / 2);
            const KV_T* src0 = vc + rowOf(2 * kp) * kvDim + colOff + dv * KV_VW;
            const KV_T* src1 = vc + rowOf(2 * kp + 1) * kvDim + colOff + dv * KV_VW;
            r0[i].u = *reinterpret_cast<const KV_VEC_T*>(src0);
            r1[i].u = *reinterpret_cast<const KV_VEC_T*>(src1);
        }
#pragma unroll
        for (int i = 0; i < BV; i++) {
            const int u = base + i * NT + tid, kp = u % (BN / 2), dv = u / (BN / 2);
#ifdef KV_I8
            const float sv0 = vscl[rowOf(2 * kp) * (kvDim / HD) + colOff / HD], sv1 = vscl[rowOf(2 * kp + 1) * (kvDim / HD) + colOff / HD];
#endif
#pragma unroll
            for (int j = 0; j < KV_VW; j++) {
                __half2 p = __halves2half2(KV_VEC_HALF(r0[i], j, sv0), KV_VEC_HALF(r1[i], j, sv1));
                *reinterpret_cast<__half2*>(&Vtsh[(dv * KV_VW + j) * vStride + 2 * kp]) = p;
            }
        }
    }
}

template <int HD, int BM, int BN>
__device__ __forceinline__ void attn_fused_sk_impl(const float* __restrict__ q,
                                                const KV_T* __restrict__ kc,
                                                const KV_T* __restrict__ vc,
                                                const int* __restrict__ kvt, int nH, int nKV,
                                                int startPos, float scale, int window, int M,
                                                float* __restrict__ ctx, float* __restrict__ partO, float* __restrict__ partML,
                                                int keysPerSplit, const float* __restrict__ sinks KV_SCALE_PARAMS) {
    static_assert(BN <= 64, "the staging below assumes a key tile lies in at most two 64-row blocks");
    constexpr int OT = HD / 8;   // 8-wide n-slices of the output, constexpr so acc[] stays in regs
    constexpr int NG = BN / 8;   // 8-wide key groups per tile

    const int h = blockIdx.x;
    if (h >= nH) return;
    const int qTile = blockIdx.y * BM;
    if (qTile >= M) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int qRow0 = lane >> 2;          // this lane's first query row within the warp's 16
    const int qRow1 = qRow0 + 8;          // and its second
    const int colBase = (lane & 3) * 2;   // this lane's column pair within each 8-wide group

    const int kvDim = nKV * HD, group = nH / nKV, kvh = h / group;
    const int qDim = nH * HD;

    extern __shared__ __half sh[];
    __half* Ksh  = sh;                                 // [BN][HD + KPAD]
    __half* Vtsh = sh + (size_t)BN * (HD + KPAD);      // [HD][BN + KPAD]
    constexpr int kStride = HD + KPAD;
    constexpr int vStride = BN + KPAD;

    const int mBase = qTile + warp * 16;
    const int m0abs = mBase + qRow0, m1abs = mBase + qRow1;
    const bool has0 = m0abs < M, has1 = m1abs < M;

    // ---- Q into registers as A fragments: qFrag[c] is the 16x8 chunk at hd = 8c. ----
    unsigned int qFrag[OT][2];
#pragma unroll
    for (int c = 0; c < OT; c++) {
        const int k0 = c * 8;
        float v00 = 0.f, v01 = 0.f, v10 = 0.f, v11 = 0.f;
        if (has0) {
            const float* qh = q + (long)m0abs * qDim + h * HD;
            v00 = qh[k0 + colBase]; v01 = qh[k0 + colBase + 1];
        }
        if (has1) {
            const float* qh = q + (long)m1abs * qDim + h * HD;
            v10 = qh[k0 + colBase]; v11 = qh[k0 + colBase + 1];
        }
        __half2 p0 = __floats2half2_rn(v00, v01);
        __half2 p1 = __floats2half2_rn(v10, v11);
        qFrag[c][0] = *reinterpret_cast<unsigned int*>(&p0);
        qFrag[c][1] = *reinterpret_cast<unsigned int*>(&p1);
    }

    // ---- online softmax state ----
    // Seeding with the sink is what makes it "max and denominator only": an imaginary key whose
    // logit is sinkV and whose value vector is zero. It then rides the ordinary rescale.
    const bool hasSink = (sinks != nullptr) && blockIdx.z == 0;
    const float sinkV = hasSink ? sinks[h] : 0.f;
    float mRun0 = hasSink ? sinkV : -1e30f, mRun1 = mRun0;
    float lRun0 = hasSink ? 1.f : 0.f,      lRun1 = lRun0;
    float acc[OT][4];
#pragma unroll
    for (int t = 0; t < OT; t++) { acc[t][0] = 0.f; acc[t][1] = 0.f; acc[t][2] = 0.f; acc[t][3] = 0.f; }

    // Per-row causal extent and window start. Rows within a tile differ, so the staging loop uses
    // the block's union and the MASK does the per-row work -- the same seams attn_batched applies
    // per block, applied here per element.
    const int nKeys0 = startPos + (has0 ? m0abs : 0) + 1;
    const int nKeys1 = startPos + (has1 ? m1abs : 0) + 1;
    const int winStart0 = (window > 0 && nKeys0 > window) ? nKeys0 - window : 0;
    const int winStart1 = (window > 0 && nKeys1 > window) ? nKeys1 - window : 0;
    const int tileLastRow = (qTile + BM - 1 < M) ? qTile + BM - 1 : M - 1;
    const int blockMaxKeys = startPos + tileLastRow + 1;
    int blockMinWinStart = 0;
    if (window > 0) {
        const int firstRowKeys = startPos + qTile + 1;
        blockMinWinStart = (firstRowKeys > window) ? firstRowKeys - window : 0;
    }

    // A full tile stages with vector loads when both caches are 16-byte aligned (a key row's offset is a multiple of HD
    // elements, so the base pointers decide it); a partial tile, or a misaligned cache, takes the scalar loops.
    const bool vecOK = ((reinterpret_cast<unsigned long long>(kc) | reinterpret_cast<unsigned long long>(vc)) & 15) == 0;
    // This block's split: keys [lo, hi) of the block's union range, keysPerSplit (a multiple of BN) at a time from its start.
    const int lo = blockMinWinStart + (int)blockIdx.z * keysPerSplit;
    const int hi = (lo + keysPerSplit < blockMaxKeys) ? lo + keysPerSplit : blockMaxKeys;
    for (int s0 = lo; s0 < hi; s0 += BN) {
        const int nk = (hi - s0 < BN) ? hi - s0 : BN;
        __syncthreads();
        // ---- stage K [nk][HD] and V^T [HD][nk], f32 -> f16 ----
        // A tile of BN <= 64 keys lies in at most two blocks: keys [s0, s0 + split) in s0's, the rest in the next one's. Their first rows
        // are looked up once per tile; the second only when the tile reaches it (the table may end at s0's block).
        const int split = 64 - (s0 & 63);
        const long row0 = KV_ROW(kvt, s0), row1 = (split < nk) ? (long)kvt[(s0 >> 6) + 1] * 64 - split : 0;
        if (nk == BN && vecOK) {
            stage_tile_vec<HD, BM, BN, kStride, vStride>(
                kc, vc, (long)kvh * HD, Ksh, Vtsh, [&](int kk) { return (kk < split ? row0 : row1) + kk; }, kvDim KV_SCALE_ARGS);
        } else {
            for (int idx = threadIdx.x; idx < nk * HD; idx += blockDim.x) {
                const int kk = idx / HD, dd = idx - kk * HD;
                const KV_T* src = kc + ((kk < split ? row0 : row1) + kk) * kvDim + kvh * HD;
                Ksh[kk * kStride + dd] = KV_LDHS(src + dd, kscl[((kk < split ? row0 : row1) + kk) * nKV + kvh]);
            }
            for (int idx = threadIdx.x; idx < nk * HD; idx += blockDim.x) {
                const int kk = idx / HD, dd = idx - kk * HD;
                const KV_T* src = vc + ((kk < split ? row0 : row1) + kk) * kvDim + kvh * HD;
                Vtsh[dd * vStride + kk] = KV_LDHS(src + dd, vscl[((kk < split ? row0 : row1) + kk) * nKV + kvh]);
            }
        }
        __syncthreads();

        // ---- S = Q . K^T for this tile, in registers ----
        float s[NG][4];
#pragma unroll
        for (int g = 0; g < NG; g++) { s[g][0] = 0.f; s[g][1] = 0.f; s[g][2] = 0.f; s[g][3] = 0.f; }
#pragma unroll
        for (int g = 0; g < NG; g++) {
            const int kIdx = g * 8 + (lane >> 2);
#pragma unroll
            for (int c = 0; c < OT; c++) {
                // B (8x8 col-major): b0,b1 = key lane/4 of this group, hd (lane%4)*2 and +1.
                unsigned int b0 = 0;
                if (kIdx < nk) b0 = *reinterpret_cast<const unsigned int*>(&Ksh[kIdx * kStride + c * 8 + colBase]);
                mma_m16n8k8_f32(s[g][0], s[g][1], s[g][2], s[g][3], qFrag[c][0], qFrag[c][1], b0,
                                s[g][0], s[g][1], s[g][2], s[g][3]);
            }
        }

        // ---- mask + online softmax ----
        // C: c0,c1 = row qRow0 at key cols colBase, +1 ; c2,c3 = row qRow1 at the same cols.
        //
        // THE SENTINEL IS SAFE FOR EVERY MASKED ELEMENT EXCEPT ONE CASE, AND THAT CASE IS PER-ROW.
        // Masking to -1e30 and letting exp() flush it works whenever the row's running max is a
        // real score: exp(-1e30 - m) underflows to 0. It breaks only when the row has seen NO valid
        // key at all, because then mNew is ALSO -1e30 and exp(-1e30 + 1e30) = exp(0) = 1, so every
        // masked element would add 1.0 to the denominator. With causal masking an early query row
        // in the tile has no valid key in the LAST key tile, so this is reached on essentially every
        // prompt -- it is not a corner case. One bool per row settles it; a per-element validity
        // array would cost ~32 registers to say the same thing.
        float tileMax0 = -1e30f, tileMax1 = -1e30f;
#pragma unroll
        for (int g = 0; g < NG; g++) {
            const int kA = s0 + g * 8 + colBase, kB = kA + 1;
            const int lim = s0 + nk;
            const float a0 = (kA >= winStart0 && kA < nKeys0 && kA < lim) ? attn_score_rn(s[g][0], scale) : -1e30f;
            const float a1 = (kB >= winStart0 && kB < nKeys0 && kB < lim) ? attn_score_rn(s[g][1], scale) : -1e30f;
            const float b0 = (kA >= winStart1 && kA < nKeys1 && kA < lim) ? attn_score_rn(s[g][2], scale) : -1e30f;
            const float b1 = (kB >= winStart1 && kB < nKeys1 && kB < lim) ? attn_score_rn(s[g][3], scale) : -1e30f;
            s[g][0] = a0; s[g][1] = a1; s[g][2] = b0; s[g][3] = b1;
            tileMax0 = fmaxf(tileMax0, fmaxf(a0, a1));
            tileMax1 = fmaxf(tileMax1, fmaxf(b0, b1));
        }
        // A row's 8 columns live across the 4 lanes of a quad; reduce over lanes 1 and 2.
#pragma unroll
        for (int off = 1; off <= 2; off <<= 1) {
            tileMax0 = fmaxf(tileMax0, __shfl_xor_sync(0xffffffffu, tileMax0, off));
            tileMax1 = fmaxf(tileMax1, __shfl_xor_sync(0xffffffffu, tileMax1, off));
        }
        const float mNew0 = fmaxf(mRun0, tileMax0), mNew1 = fmaxf(mRun1, tileMax1);
        const float alpha0 = __expf(mRun0 - mNew0), alpha1 = __expf(mRun1 - mNew1);

        // "live" = this row has a real max, so exp() of a masked -1e30 underflows to 0 as intended.
        const bool live0 = mNew0 > -1e29f, live1 = mNew1 > -1e29f;
        float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
        for (int g = 0; g < NG; g++) {
            const float p0 = live0 ? __expf(s[g][0] - mNew0) : 0.f;
            const float p1 = live0 ? __expf(s[g][1] - mNew0) : 0.f;
            const float p2 = live1 ? __expf(s[g][2] - mNew1) : 0.f;
            const float p3 = live1 ? __expf(s[g][3] - mNew1) : 0.f;
            s[g][0] = p0; s[g][1] = p1; s[g][2] = p2; s[g][3] = p3;
            sum0 = __fadd_rn(sum0, __fadd_rn(p0, p1));
            sum1 = __fadd_rn(sum1, __fadd_rn(p2, p3));
        }
#pragma unroll
        for (int off = 1; off <= 2; off <<= 1) {
            sum0 = __fadd_rn(sum0, __shfl_xor_sync(0xffffffffu, sum0, off));
            sum1 = __fadd_rn(sum1, __shfl_xor_sync(0xffffffffu, sum1, off));
        }
        lRun0 = __fmaf_rn(alpha0, lRun0, sum0);
        lRun1 = __fmaf_rn(alpha1, lRun1, sum1);
        mRun0 = mNew0; mRun1 = mNew1;

        // ---- O = alpha * O + P . V ----
        // The S registers already hold P in EXACTLY the A-fragment layout (row lane/4 and +8, col
        // (lane%4)*2 and +1), so P feeds the second matmul with no shared-memory round trip.
#pragma unroll
        for (int t = 0; t < OT; t++) {
            acc[t][0] = __fmul_rn(acc[t][0], alpha0);
            acc[t][1] = __fmul_rn(acc[t][1], alpha0);
            acc[t][2] = __fmul_rn(acc[t][2], alpha1);
            acc[t][3] = __fmul_rn(acc[t][3], alpha1);
        }
#pragma unroll
        for (int g = 0; g < NG; g++) {
            __half2 pa = __floats2half2_rn(s[g][0], s[g][1]);
            __half2 pb = __floats2half2_rn(s[g][2], s[g][3]);
            const unsigned int a0 = *reinterpret_cast<unsigned int*>(&pa);
            const unsigned int a1 = *reinterpret_cast<unsigned int*>(&pb);
            const int kIdx = g * 8 + colBase;
#pragma unroll
            for (int t = 0; t < OT; t++) {
                // B (8x8 col-major): b0,b1 = hd-col lane/4 of this slice, key (lane%4)*2 and +1.
                // V^T makes that pair contiguous.
                const int dIdx = t * 8 + (lane >> 2);
                unsigned int b0 = 0;
                if (kIdx + 1 < nk) {
                    b0 = *reinterpret_cast<const unsigned int*>(&Vtsh[dIdx * vStride + kIdx]);
                } else if (kIdx < nk) {
                    __half2 hv = __halves2half2(Vtsh[dIdx * vStride + kIdx], __float2half_rn(0.f));
                    b0 = *reinterpret_cast<unsigned int*>(&hv);
                }
                mma_m16n8k8_f32(acc[t][0], acc[t][1], acc[t][2], acc[t][3], a0, a1, b0,
                                acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
            }
        }
    }

    // ---- one split (ctx set): normalise and store, as attn_fused does ----
    if (ctx != nullptr) {
        const float inv0 = (lRun0 > 0.f) ? 1.f / lRun0 : 0.f;
        const float inv1 = (lRun1 > 0.f) ? 1.f / lRun1 : 0.f;
#pragma unroll
        for (int t = 0; t < OT; t++) {
            const int dcol = t * 8 + colBase;
            if (has0) {
                float* o = ctx + (long)m0abs * qDim + h * HD;
                o[dcol] = __fmul_rn(acc[t][0], inv0);
                o[dcol + 1] = __fmul_rn(acc[t][1], inv0);
            }
            if (has1) {
                float* o = ctx + (long)m1abs * qDim + h * HD;
                o[dcol] = __fmul_rn(acc[t][2], inv1);
                o[dcol + 1] = __fmul_rn(acc[t][3], inv1);
            }
        }
        return;
    }
    // ---- several splits: store this split's unnormalised O and its (max, sum); attn_sk_combine folds the splits ----
    const long zBase = (long)blockIdx.z * M;
#pragma unroll
    for (int t = 0; t < OT; t++) {
        const int dcol = t * 8 + colBase;
        if (has0) {
            float* o = partO + ((zBase + m0abs) * nH + h) * HD;
            o[dcol] = acc[t][0];
            o[dcol + 1] = acc[t][1];
        }
        if (has1) {
            float* o = partO + ((zBase + m1abs) * nH + h) * HD;
            o[dcol] = acc[t][2];
            o[dcol + 1] = acc[t][3];
        }
    }
    if (colBase == 0) {
        if (has0) {
            partML[((zBase + m0abs) * nH + h) * 2] = mRun0;
            partML[((zBase + m0abs) * nH + h) * 2 + 1] = lRun0;
        }
        if (has1) {
            partML[((zBase + m1abs) * nH + h) * 2] = mRun1;
            partML[((zBase + m1abs) * nH + h) * 2 + 1] = lRun1;
        }
    }
}

// The hd256 entry: 64-row query tiles (4 warps), 32-key tiles, as attn_fused_hd256.
extern "C" __global__ void __launch_bounds__(128, 1) attn_fused_sk_hd256(const float* __restrict__ q, const KV_T* __restrict__ kc,
                                           const KV_T* __restrict__ vc, const int* __restrict__ kvt, int nH, int nKV, int hd,
                                           int startPos, float scale, int window, int M, float* __restrict__ ctx,
                                           float* __restrict__ partO, float* __restrict__ partML, int keysPerSplit,
                                           const float* __restrict__ sinks KV_SCALE_PARAMS) {
    attn_fused_sk_impl<256, 64, 32>(q, kc, vc, kvt, nH, nKV, startPos, scale, window, M, ctx, partO, partML, keysPerSplit, sinks KV_SCALE_ARGS);
}

// attn_sk_combine folds nSplit partial results into ctx: one block per (head, row), one thread per output column.
extern "C" __global__ void attn_sk_combine(const float* __restrict__ partO, const float* __restrict__ partML, int nSplit, int M,
                                           int nH, int hd, float* __restrict__ ctx) {
    const int h = blockIdx.x, m = blockIdx.y, d = threadIdx.x;
    if (h >= nH || m >= M || d >= hd) return;
    float mx = -1e30f;
    for (int z = 0; z < nSplit; z++) mx = fmaxf(mx, partML[(((long)z * M + m) * nH + h) * 2]);
    float l = 0.f, o = 0.f;
    for (int z = 0; z < nSplit; z++) {
        const long r = ((long)z * M + m) * nH + h;
        const float mz = partML[r * 2];
        const float w = (mz > -1e29f) ? __expf(mz - mx) : 0.f;
        l = __fmaf_rn(w, partML[r * 2 + 1], l);
        o = __fmaf_rn(w, partO[r * hd + d], o);
    }
    ctx[((long)m * nH + h) * hd + d] = (l > 0.f) ? o / l : 0.f;
}
