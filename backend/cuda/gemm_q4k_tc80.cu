#include <cuda_fp16.h>
#include "iq3s.cuh"

// gemm_q4k_tc80: a prefill pass's q4k weight GEMM on the tensor cores (sm_80 and newer), for passes of tens to hundreds of
// token rows, where the per-32 rows GEMVs (prefill_g32.cu) read every weight block once per few token rows:
//
//   dst[m,n] = sum_g ( dot_g(q[n], aq[m]) * (d_n*sc_n,g * aS[m,g]) - dmin_n*m_n,g * u[m,g] ) + bias[n]   (+ dst when accum)
//
// with W the GGUF Q4_K blocks as the rows GEMV reads them (144 bytes a row per 256 k: d|dmin, twelve bytes of 6-bit scales and
// minimums, 128 bytes of nibbles), A the per-32 int8 activations and aS their scales: aS[m*2nG + g] the scale, aS[m*2nG + nG + g]
// the scale times the group's sum (quantG32), which carries the minimum.
//
// NUMERICS. Each 32-wide group's dot is an exact int32 (one m16n8k32 a group: nibbles 0..15 times int8, no rounding), folded in
// group order with the rows GEMV's per-group formula: acc = fma(dot, s_w * aS, acc), then acc = fma(-mn_w, u, acc). The rows GEMV
// splits a row's groups over lanes and reduces them at the end, so the two agree to rounding, not to the bit: this is a fast lever
// for an ordinary prompt's prefill, gated by its fidelity, never a decode-identical path.
//
// TILING. A block is TQ_BN = 16 * TQ_WARPS weight rows by BM token rows; warp w owns weight rows [16w, 16w+16) and every token
// row. One pass stages one Q4_K super-block (256 k, eight groups): the weight nibbles unpacked to int8, the activations, and
// each group's weight scale and minimum and each token's group scale and scaled sum. Rows are TQ_KT + 16 = 272 bytes, 68 words,
// so the 8 rows an ldmatrix phase reads start in banks 4r and the 16-byte rows never collide.
//
// Regenerate: ./build_ptx.sh gemm_q4k_tc80 (built as compute_80 PTX, like gemm_w4a8_tc80)

#ifndef TQ_WARPS
#define TQ_WARPS 4
#endif
#define TQ_BN (16 * TQ_WARPS)  // weight rows per block
#define TQ_KT 256              // k per pass: one Q4_K super-block
#define TQ_G (TQ_KT / 32)      // groups per pass: 8
#define TQ_RS (TQ_KT + 16)     // shared row stride in bytes

__device__ __forceinline__ unsigned q4tc_smem_u32(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void q4tc_ldsm_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void q4tc_mma(int (&d)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                         unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0), "r"(0), "r"(0), "r"(0));
}

// q4tc_i2f: float(c) for |c| < 2^22, an integer add and a float subtract instead of cvt. A group dot is at most 32*15*127.
__device__ __forceinline__ float q4tc_i2f(int c) {
    return __fsub_rn(__int_as_float(c + 0x4B400000), 12582912.0f);
}

// q4tc_byte is byte i (0..11) of a Q4_K block's scales from its three scale words.
__device__ __forceinline__ unsigned q4tc_byte(int i, unsigned s0, unsigned s1, unsigned s2) {
    unsigned w = i < 4 ? s0 : (i < 8 ? s1 : s2);
    return (w >> ((i & 3) * 8)) & 0xFFu;
}

// q4tc_scale_min is ggml's get_scale_min_k4 for group j (0..7) of one Q4_K block.
__device__ __forceinline__ void q4tc_scale_min(int j, unsigned s0, unsigned s1, unsigned s2, int* sc, int* m) {
    if (j < 4) {
        *sc = (int)(q4tc_byte(j, s0, s1, s2) & 63u);
        *m = (int)(q4tc_byte(j + 4, s0, s1, s2) & 63u);
    } else {
        unsigned hi = q4tc_byte(j + 4, s0, s1, s2);
        *sc = (int)((hi & 0x0Fu) | ((q4tc_byte(j - 4, s0, s1, s2) >> 6) << 4));
        *m = (int)((hi >> 4) | ((q4tc_byte(j, s0, s1, s2) >> 6) << 4));
    }
}

template <int BM>
__device__ __forceinline__ void gemm_q4k_tc80_impl(const unsigned int* __restrict__ W, const int* __restrict__ A,
                                                   const float* __restrict__ aS, const float* __restrict__ bias, int N, int nSB,
                                                   int M, float* __restrict__ dst, int accum) {
    static_assert(BM % 16 == 0, "token tiles go in ldmatrix.x4 pairs of 8");
    constexpr int NT = BM / 8;  // 8-token n-tiles of the mma
    constexpr int T = TQ_WARPS * 32;
    __shared__ __align__(16) unsigned char Ws[TQ_BN * TQ_RS];
    __shared__ __align__(16) unsigned char As[BM * TQ_RS];
    __shared__ float Sw[TQ_BN][TQ_G + 1], Mw[TQ_BN][TQ_G + 1];  // a weight row's group scale d*sc and minimum dmin*m
    __shared__ float Sa[BM][TQ_G + 1], Ua[BM][TQ_G + 1];        // a token's group scale and scale times sum

    const int n0 = blockIdx.x * TQ_BN;
    const int m0 = blockIdx.y * BM;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int lr = lane >> 2, tig = lane & 3;
    const int nG = nSB * 8;
    const int aWords = nSB * 64;  // activation words a token row (256 k a block, 4 int8 a word)
    const unsigned wsBase = q4tc_smem_u32(Ws), asBase = q4tc_smem_u32(As);

    float acc[NT][4];
#pragma unroll
    for (int j = 0; j < NT; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;

    for (int b = 0; b < nSB; b++) {
        __syncthreads();
        // Weights: each row's 128 nibble bytes are 8 chunks of 16; chunk c of row r holds bytes 16c.. of the nibbles, whose low
        // nibbles are k 64(c/2) + 16(c%2).. and high nibbles 32 further on.
        for (int c = threadIdx.x; c < TQ_BN * 8; c += T) {
            const int r = c >> 3, q = c & 7;
            uint4 w = make_uint4(0, 0, 0, 0);
            if (n0 + r < N) w = *reinterpret_cast<const uint4*>(W + ((long)(n0 + r) * nSB + b) * 36 + 4 + q * 4);
            const int klo = (q >> 1) * 64 + (q & 1) * 16;
            uint4* dlo = reinterpret_cast<uint4*>(Ws + r * TQ_RS + klo);
            uint4* dhi = reinterpret_cast<uint4*>(Ws + r * TQ_RS + klo + 32);
            *dlo = make_uint4(w.x & 0x0F0F0F0Fu, w.y & 0x0F0F0F0Fu, w.z & 0x0F0F0F0Fu, w.w & 0x0F0F0F0Fu);
            *dhi = make_uint4((w.x >> 4) & 0x0F0F0F0Fu, (w.y >> 4) & 0x0F0F0F0Fu, (w.z >> 4) & 0x0F0F0F0Fu, (w.w >> 4) & 0x0F0F0F0Fu);
        }
        // Each weight row's eight group scales and minimums, from its block header.
        for (int r = threadIdx.x; r < TQ_BN; r += T) {
            float s[TQ_G], mn[TQ_G];
#pragma unroll
            for (int g = 0; g < TQ_G; g++) s[g] = mn[g] = 0.f;
            if (n0 + r < N) {
                const uint4 hdr = *reinterpret_cast<const uint4*>(W + ((long)(n0 + r) * nSB + b) * 36);
                const float d = __half2float(__ushort_as_half((unsigned short)(hdr.x & 0xffffu)));
                const float dmin = __half2float(__ushort_as_half((unsigned short)(hdr.x >> 16)));
#pragma unroll
                for (int g = 0; g < TQ_G; g++) {
                    int sc, m;
                    q4tc_scale_min(g, hdr.y, hdr.z, hdr.w, &sc, &m);
                    s[g] = __fmul_rn(d, (float)sc);
                    mn[g] = __fmul_rn(dmin, (float)m);
                }
            }
#pragma unroll
            for (int g = 0; g < TQ_G; g++) {
                Sw[r][g] = s[g];
                Mw[r][g] = mn[g];
            }
        }
        // Activations: a token row's 256 int8 for this block, 16 chunks of 16 bytes; and its eight group scales.
        for (int c = threadIdx.x; c < BM * 16; c += T) {
            const int r = c >> 4, q = c & 15;
            uint4 a = make_uint4(0, 0, 0, 0);
            if (m0 + r < M) a = *reinterpret_cast<const uint4*>(A + (long)(m0 + r) * aWords + b * 64 + q * 4);
            const int off = r * TQ_RS + q * 16;
            *reinterpret_cast<uint4*>(As + off) = a;
        }
        for (int c = threadIdx.x; c < BM * TQ_G; c += T) {
            const int r = c >> 3, g = c & 7;
            float sa = 0.f, ua = 0.f;
            if (m0 + r < M) {
                const float* as = aS + (long)(m0 + r) * 2 * nG;
                sa = as[b * 8 + g];
                ua = as[nG + b * 8 + g];
            }
            Sa[r][g] = sa;
            Ua[r][g] = ua;
        }
        __syncthreads();

#pragma unroll
        for (int g = 0; g < TQ_G; g++) {
            unsigned a0, a1, a2, a3;
            {
                const int row = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                const int kb = g * 32 + (lane >> 4) * 16;
                const int off = row * TQ_RS + kb;
                q4tc_ldsm_x4(a0, a1, a2, a3, wsBase + off);
            }
            const int w0 = warp * 16 + lr, w1 = w0 + 8;
            const float s0 = Sw[w0][g], s1 = Sw[w1][g], mn0 = Mw[w0][g], mn1 = Mw[w1][g];
#pragma unroll
            for (int j = 0; j < NT; j += 2) {
                unsigned b0, b1, b2, b3;
                {
                    const int row = (j + (lane >> 4)) * 8 + (lane & 7);
                    const int kb = g * 32 + ((lane >> 3) & 1) * 16;
                    const int off = row * TQ_RS + kb;
                    q4tc_ldsm_x4(b0, b1, b2, b3, asBase + off);
                }
                int c0[4], c1[4];
                q4tc_mma(c0, a0, a1, a2, a3, b0, b1);
                q4tc_mma(c1, a0, a1, a2, a3, b2, b3);
                // c[0], c[1]: weight row lr, tokens 2*tig and 2*tig+1 of the tile; c[2], c[3]: weight row lr+8.
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    const int jj = j + h;
                    const int* c = h ? c1 : c0;
                    const int t0 = jj * 8 + tig * 2, t1 = t0 + 1;
                    const float sa0 = Sa[t0][g], sa1 = Sa[t1][g], ua0 = Ua[t0][g], ua1 = Ua[t1][g];
                    acc[jj][0] = __fmaf_rn(-mn0, ua0, __fmaf_rn(q4tc_i2f(c[0]), __fmul_rn(s0, sa0), acc[jj][0]));
                    acc[jj][1] = __fmaf_rn(-mn0, ua1, __fmaf_rn(q4tc_i2f(c[1]), __fmul_rn(s0, sa1), acc[jj][1]));
                    acc[jj][2] = __fmaf_rn(-mn1, ua0, __fmaf_rn(q4tc_i2f(c[2]), __fmul_rn(s1, sa0), acc[jj][2]));
                    acc[jj][3] = __fmaf_rn(-mn1, ua1, __fmaf_rn(q4tc_i2f(c[3]), __fmul_rn(s1, sa1), acc[jj][3]));
                }
            }
        }
    }

#pragma unroll
    for (int j = 0; j < NT; j++) {
#pragma unroll
        for (int e = 0; e < 4; e++) {
            const int n = n0 + warp * 16 + lr + (e >> 1) * 8;
            const int m = m0 + j * 8 + tig * 2 + (e & 1);
            if (n >= N || m >= M) continue;
            const float val = acc[j][e] + (bias ? bias[n] : 0.f);
            dst[(long)m * N + n] = accum ? dst[(long)m * N + n] + val : val;
        }
    }
}

extern "C" __global__ void __launch_bounds__(TQ_WARPS * 32) gemm_q4k_tc80_bm16(
    const unsigned int* __restrict__ W, const int* __restrict__ A, const float* __restrict__ aS, const float* __restrict__ bias, int N,
    int nSB, int M, float* __restrict__ dst, int accum) {
    gemm_q4k_tc80_impl<16>(W, A, aS, bias, N, nSB, M, dst, accum);
}

extern "C" __global__ void __launch_bounds__(TQ_WARPS * 32) gemm_q4k_tc80_bm32(
    const unsigned int* __restrict__ W, const int* __restrict__ A, const float* __restrict__ aS, const float* __restrict__ bias, int N,
    int nSB, int M, float* __restrict__ dst, int accum) {
    gemm_q4k_tc80_impl<32>(W, A, aS, bias, N, nSB, M, dst, accum);
}

extern "C" __global__ void __launch_bounds__(TQ_WARPS * 32) gemm_q4k_tc80_bm64(
    const unsigned int* __restrict__ W, const int* __restrict__ A, const float* __restrict__ aS, const float* __restrict__ bias, int N,
    int nSB, int M, float* __restrict__ dst, int accum) {
    gemm_q4k_tc80_impl<64>(W, A, aS, bias, N, nSB, M, dst, accum);
}

// gemm_w8a8_g32_tc80: the same tiling for a per-32 load's int8 weights (one f32 scale a row: what a q4k load keeps for a tensor the
// GGUF stores in another type, such as IQ3_S), where the rows GEMV is gemv_w8a8_g32_rows:
//
//   dst[m,n] = wScale[n] * sum_g dot_g(w[n], aq[m]) * aS[m,g] + bias[n]   (+ dst when accum)
//
// Each 32-group's dot is one exact m16n8k32 (int8 times int8) folded by the token's group scale in group order; the rows GEMV folds
// every four elements instead, so the two agree to rounding. K need not be a multiple of the 256-element pass: the tail is zeros.
template <int BM>
__device__ __forceinline__ void gemm_w8a8_g32_tc80_impl(const int* __restrict__ W, const int* __restrict__ A,
                                                        const float* __restrict__ wScale, const float* __restrict__ aS,
                                                        const float* __restrict__ bias, int N, int Kdiv4, int M,
                                                        float* __restrict__ dst, int accum) {
    static_assert(BM % 16 == 0, "token tiles go in ldmatrix.x4 pairs of 8");
    constexpr int NT = BM / 8;
    constexpr int T = TQ_WARPS * 32;
    __shared__ __align__(16) unsigned char Ws[TQ_BN * TQ_RS];
    __shared__ __align__(16) unsigned char As[BM * TQ_RS];
    __shared__ float Sa[BM][TQ_G + 1];

    const int n0 = blockIdx.x * TQ_BN;
    const int m0 = blockIdx.y * BM;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int lr = lane >> 2, tig = lane & 3;
    const int nG = Kdiv4 >> 3;       // 32-element groups a row
    const int sStride = 2 * nG;      // aS's row stride (scale, then scale times sum)
    const int nPass = (Kdiv4 + 63) / 64;
    const unsigned wsBase = q4tc_smem_u32(Ws), asBase = q4tc_smem_u32(As);

    float acc[NT][4];
#pragma unroll
    for (int j = 0; j < NT; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;

    for (int p = 0; p < nPass; p++) {
        __syncthreads();
        // 256 int8 a row this pass: 16 chunks of 16 bytes (4 words); a chunk past K stages zeros.
        for (int c = threadIdx.x; c < TQ_BN * 16; c += T) {
            const int r = c >> 4, q = c & 15, kw = p * 64 + q * 4;
            uint4 w = make_uint4(0, 0, 0, 0);
            if (n0 + r < N && kw < Kdiv4) w = *reinterpret_cast<const uint4*>(W + (long)(n0 + r) * Kdiv4 + kw);
            const int off = r * TQ_RS + q * 16;
            *reinterpret_cast<uint4*>(Ws + off) = w;
        }
        for (int c = threadIdx.x; c < BM * 16; c += T) {
            const int r = c >> 4, q = c & 15, kw = p * 64 + q * 4;
            uint4 a = make_uint4(0, 0, 0, 0);
            if (m0 + r < M && kw < Kdiv4) a = *reinterpret_cast<const uint4*>(A + (long)(m0 + r) * Kdiv4 + kw);
            const int off = r * TQ_RS + q * 16;
            *reinterpret_cast<uint4*>(As + off) = a;
        }
        for (int c = threadIdx.x; c < BM * TQ_G; c += T) {
            const int r = c >> 3, g = c & 7, gg = p * TQ_G + g;
            Sa[r][g] = (m0 + r < M && gg < nG) ? aS[(long)(m0 + r) * sStride + gg] : 0.f;
        }
        __syncthreads();

#pragma unroll
        for (int g = 0; g < TQ_G; g++) {
            unsigned a0, a1, a2, a3;
            {
                const int row = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                const int kb = g * 32 + (lane >> 4) * 16;
                const int off = row * TQ_RS + kb;
                q4tc_ldsm_x4(a0, a1, a2, a3, wsBase + off);
            }
#pragma unroll
            for (int j = 0; j < NT; j += 2) {
                unsigned b0, b1, b2, b3;
                {
                    const int row = (j + (lane >> 4)) * 8 + (lane & 7);
                    const int kb = g * 32 + ((lane >> 3) & 1) * 16;
                    const int off = row * TQ_RS + kb;
                    q4tc_ldsm_x4(b0, b1, b2, b3, asBase + off);
                }
                int c0[4], c1[4];
                q4tc_mma(c0, a0, a1, a2, a3, b0, b1);
                q4tc_mma(c1, a0, a1, a2, a3, b2, b3);
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    const int jj = j + h;
                    const int* c = h ? c1 : c0;
                    const int t0 = jj * 8 + tig * 2, t1 = t0 + 1;
                    const float sa0 = Sa[t0][g], sa1 = Sa[t1][g];
                    acc[jj][0] = __fmaf_rn(q4tc_i2f(c[0]), sa0, acc[jj][0]);
                    acc[jj][1] = __fmaf_rn(q4tc_i2f(c[1]), sa1, acc[jj][1]);
                    acc[jj][2] = __fmaf_rn(q4tc_i2f(c[2]), sa0, acc[jj][2]);
                    acc[jj][3] = __fmaf_rn(q4tc_i2f(c[3]), sa1, acc[jj][3]);
                }
            }
        }
    }

#pragma unroll
    for (int j = 0; j < NT; j++) {
#pragma unroll
        for (int e = 0; e < 4; e++) {
            const int n = n0 + warp * 16 + lr + (e >> 1) * 8;
            const int m = m0 + j * 8 + tig * 2 + (e & 1);
            if (n >= N || m >= M) continue;
            const float val = __fmaf_rn(acc[j][e], wScale[n], bias ? bias[n] : 0.f);
            dst[(long)m * N + n] = accum ? dst[(long)m * N + n] + val : val;
        }
    }
}

extern "C" __global__ void __launch_bounds__(TQ_WARPS * 32) gemm_w8a8_g32_tc80_bm16(
    const int* __restrict__ W, const int* __restrict__ A, const float* __restrict__ wScale, const float* __restrict__ aS,
    const float* __restrict__ bias, int N, int Kdiv4, int M, float* __restrict__ dst, int accum) {
    gemm_w8a8_g32_tc80_impl<16>(W, A, wScale, aS, bias, N, Kdiv4, M, dst, accum);
}

extern "C" __global__ void __launch_bounds__(TQ_WARPS * 32) gemm_w8a8_g32_tc80_bm32(
    const int* __restrict__ W, const int* __restrict__ A, const float* __restrict__ wScale, const float* __restrict__ aS,
    const float* __restrict__ bias, int N, int Kdiv4, int M, float* __restrict__ dst, int accum) {
    gemm_w8a8_g32_tc80_impl<32>(W, A, wScale, aS, bias, N, Kdiv4, M, dst, accum);
}

extern "C" __global__ void __launch_bounds__(TQ_WARPS * 32) gemm_w8a8_g32_tc80_bm64(
    const int* __restrict__ W, const int* __restrict__ A, const float* __restrict__ wScale, const float* __restrict__ aS,
    const float* __restrict__ bias, int N, int Kdiv4, int M, float* __restrict__ dst, int accum) {
    gemm_w8a8_g32_tc80_impl<64>(W, A, wScale, aS, bias, N, Kdiv4, M, dst, accum);
}

// gemm_iq3s_tc80: the same tiling for the file's own IQ3_S blocks in iq3sPlanes' layout (cuda/pack_stream.go: qs, qh, signs, scales
// and d planes; block n*nSB + b), where the rows GEMV is gemv_iq3s_g32_rows. A group of 32 is int8 codes (iq3sSigned) times one
// scale d*(1 + 2*sc), so each pass stages the codes unpacked to int8, one m16n8k32 a group gives the exact integer dot, and the fold
// is the rows GEMV's per-group formula, in group order:
//
//   acc = fma(float((1 + 2*sc) * dot), d * aS, acc)        ((1 + 2*sc) * dot is at most 31*32*15*127 < 2^22: exact)
//
// The rows GEMV splits a row's groups over lanes and reduces them at the end, so the two agree to rounding, not to the bit. The grid
// (2 KiB) is copied to shared memory once a block, for the staging's gathers.
template <int BM>
__device__ __forceinline__ void gemm_iq3s_tc80_impl(const unsigned char* __restrict__ W, const int* __restrict__ A,
                                                    const float* __restrict__ aS, const float* __restrict__ bias, int N, int nSB,
                                                    int M, float* __restrict__ dst, int accum) {
    static_assert(BM % 16 == 0, "token tiles go in ldmatrix.x4 pairs of 8");
    constexpr int NT = BM / 8;
    constexpr int T = TQ_WARPS * 32;
    __shared__ __align__(16) unsigned char Ws[TQ_BN * TQ_RS];
    __shared__ __align__(16) unsigned char As[BM * TQ_RS];
    __shared__ unsigned int grid[512];
    __shared__ int Sc[TQ_BN][TQ_G + 1];  // a weight row's group multiplier 1 + 2*sc
    __shared__ float Dw[TQ_BN];          // and its block scale d
    __shared__ float Sa[BM][TQ_G + 1];

    const int n0 = blockIdx.x * TQ_BN;
    const int m0 = blockIdx.y * BM;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int lr = lane >> 2, tig = lane & 3;
    const int nG = nSB * 8;
    const int aWords = nSB * 64;
    const long nBlk = (long)N * nSB;
    const unsigned char* qhp = W + 64 * nBlk;
    const unsigned char* sgp = W + 72 * nBlk;
    const unsigned char* scp = W + 104 * nBlk;
    const unsigned short* dp = reinterpret_cast<const unsigned short*>(W + 108 * nBlk);
    const unsigned wsBase = q4tc_smem_u32(Ws), asBase = q4tc_smem_u32(As);

    for (int i = threadIdx.x; i < 512; i += T) grid[i] = iq3sGrid[i];

    float acc[NT][4];
#pragma unroll
    for (int j = 0; j < NT; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;

    for (int b = 0; b < nSB; b++) {
        __syncthreads();
        // Weights: work item (r, j) unpacks group j of row r (its eight qs bytes, qh byte, sign word and scale nibble) to 32 int8
        // at bytes 32j.. of the row; a row past N stages zeros.
        for (int c = threadIdx.x; c < TQ_BN * TQ_G; c += T) {
            const int r = c >> 3, j = c & 7;
            uint4 lo = make_uint4(0, 0, 0, 0), hi = lo;
            int sc = 0;
            float d = 0.f;
            if (n0 + r < N) {
                const long nb = (long)(n0 + r) * nSB + b;
                const uint2 qs = *reinterpret_cast<const uint2*>(W + ((nb << 6) | (j << 3)));
                const unsigned qh = qhp[(nb << 3) | j];
                const unsigned sg = *reinterpret_cast<const unsigned int*>(sgp + ((nb << 5) | (j << 2)));
                const unsigned scb = scp[(nb << 2) | (j >> 1)];
                sc = (int)((((scb >> ((j & 1) << 2)) & 15u) << 1) | 1u);
                d = __half2float(__ushort_as_half(dp[nb]));
                lo.x = iq3sSigned(grid[(qs.x & 0xffu) | ((qh & 1u) << 8)], sg, 0);
                lo.y = iq3sSigned(grid[((qs.x >> 8) & 0xffu) | (((qh >> 1) & 1u) << 8)], sg, 1);
                lo.z = iq3sSigned(grid[((qs.x >> 16) & 0xffu) | (((qh >> 2) & 1u) << 8)], sg, 2);
                lo.w = iq3sSigned(grid[(qs.x >> 24) | (((qh >> 3) & 1u) << 8)], sg, 3);
                hi.x = iq3sSigned(grid[(qs.y & 0xffu) | (((qh >> 4) & 1u) << 8)], sg, 4);
                hi.y = iq3sSigned(grid[((qs.y >> 8) & 0xffu) | (((qh >> 5) & 1u) << 8)], sg, 5);
                hi.z = iq3sSigned(grid[((qs.y >> 16) & 0xffu) | (((qh >> 6) & 1u) << 8)], sg, 6);
                hi.w = iq3sSigned(grid[(qs.y >> 24) | (((qh >> 7) & 1u) << 8)], sg, 7);
            }
            uint4* dw = reinterpret_cast<uint4*>(Ws + r * TQ_RS + j * 32);
            dw[0] = lo;
            dw[1] = hi;
            Sc[r][j] = sc;
            if (j == 0) Dw[r] = d;
        }
        for (int c = threadIdx.x; c < BM * 16; c += T) {
            const int r = c >> 4, q = c & 15;
            uint4 a = make_uint4(0, 0, 0, 0);
            if (m0 + r < M) a = *reinterpret_cast<const uint4*>(A + (long)(m0 + r) * aWords + b * 64 + q * 4);
            *reinterpret_cast<uint4*>(As + r * TQ_RS + q * 16) = a;
        }
        for (int c = threadIdx.x; c < BM * TQ_G; c += T) {
            const int r = c >> 3, g = c & 7;
            Sa[r][g] = m0 + r < M ? aS[(long)(m0 + r) * 2 * nG + b * 8 + g] : 0.f;
        }
        __syncthreads();

        const int w0 = warp * 16 + lr, w1 = w0 + 8;
        const float d0 = Dw[w0], d1 = Dw[w1];
#pragma unroll
        for (int g = 0; g < TQ_G; g++) {
            unsigned a0, a1, a2, a3;
            {
                const int row = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                const int kb = g * 32 + (lane >> 4) * 16;
                q4tc_ldsm_x4(a0, a1, a2, a3, wsBase + row * TQ_RS + kb);
            }
            const int sc0 = Sc[w0][g], sc1 = Sc[w1][g];
#pragma unroll
            for (int j = 0; j < NT; j += 2) {
                unsigned b0, b1, b2, b3;
                {
                    const int row = (j + (lane >> 4)) * 8 + (lane & 7);
                    const int kb = g * 32 + ((lane >> 3) & 1) * 16;
                    q4tc_ldsm_x4(b0, b1, b2, b3, asBase + row * TQ_RS + kb);
                }
                int c0[4], c1[4];
                q4tc_mma(c0, a0, a1, a2, a3, b0, b1);
                q4tc_mma(c1, a0, a1, a2, a3, b2, b3);
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    const int jj = j + h;
                    const int* c = h ? c1 : c0;
                    const int t0 = jj * 8 + tig * 2, t1 = t0 + 1;
                    const float sa0 = Sa[t0][g], sa1 = Sa[t1][g];
                    acc[jj][0] = __fmaf_rn(q4tc_i2f(sc0 * c[0]), __fmul_rn(d0, sa0), acc[jj][0]);
                    acc[jj][1] = __fmaf_rn(q4tc_i2f(sc0 * c[1]), __fmul_rn(d0, sa1), acc[jj][1]);
                    acc[jj][2] = __fmaf_rn(q4tc_i2f(sc1 * c[2]), __fmul_rn(d1, sa0), acc[jj][2]);
                    acc[jj][3] = __fmaf_rn(q4tc_i2f(sc1 * c[3]), __fmul_rn(d1, sa1), acc[jj][3]);
                }
            }
        }
    }

#pragma unroll
    for (int j = 0; j < NT; j++) {
#pragma unroll
        for (int e = 0; e < 4; e++) {
            const int n = n0 + warp * 16 + lr + (e >> 1) * 8;
            const int m = m0 + j * 8 + tig * 2 + (e & 1);
            if (n >= N || m >= M) continue;
            const float val = __fadd_rn(acc[j][e], bias ? bias[n] : 0.f);
            dst[(long)m * N + n] = accum ? dst[(long)m * N + n] + val : val;
        }
    }
}

extern "C" __global__ void __launch_bounds__(TQ_WARPS * 32) gemm_iq3s_tc80_bm16(
    const unsigned char* __restrict__ W, const int* __restrict__ A, const float* __restrict__ aS, const float* __restrict__ bias,
    int N, int nSB, int M, float* __restrict__ dst, int accum) {
    gemm_iq3s_tc80_impl<16>(W, A, aS, bias, N, nSB, M, dst, accum);
}

extern "C" __global__ void __launch_bounds__(TQ_WARPS * 32) gemm_iq3s_tc80_bm32(
    const unsigned char* __restrict__ W, const int* __restrict__ A, const float* __restrict__ aS, const float* __restrict__ bias,
    int N, int nSB, int M, float* __restrict__ dst, int accum) {
    gemm_iq3s_tc80_impl<32>(W, A, aS, bias, N, nSB, M, dst, accum);
}

extern "C" __global__ void __launch_bounds__(TQ_WARPS * 32) gemm_iq3s_tc80_bm64(
    const unsigned char* __restrict__ W, const int* __restrict__ A, const float* __restrict__ aS, const float* __restrict__ bias,
    int N, int nSB, int M, float* __restrict__ dst, int accum) {
    gemm_iq3s_tc80_impl<64>(W, A, aS, bias, N, nSB, M, dst, accum);
}

// gemm_q4k_tc80v2: gemm_q4k_tc80 with its staging overlapped (#82 follow-on, prefill). gemm_q4k_tc80 ran at a flat ~39 TOPS
// at every pass width: each 256-k pass loaded and unpacked its tiles behind a __syncthreads, then ran the MMAs, so the loads'
// latency and the tensor cores took turns. Here a pass is half a Q4_K block (128 k, four groups), staged with cp.async into one
// of two buffers while the other is computed; the weight nibbles stay packed in shared memory (64 bytes a row a stage) and are
// split into the low and high groups' int8 after ldmatrix, in registers (each packed byte is k i of a pair's low group and k i
// of its high group, so one ldmatrix of the packed bytes is both groups' A fragments after a mask and a shift).
//
// NUMERICS. The fold is gemm_q4k_tc80's: the same formula, per group, in group order, so each output equals gemm_q4k_tc80's to
// the bit (and so sits within the same rounding of the rows GEMV).
#define TQ2_WS 80   // a weight row's stage stride: 64 packed bytes + 16, so 8 ldmatrix rows land in 8 distinct 16-byte slots
#define TQ2_AS 144  // a token row's stage stride: 128 int8 + 16

__device__ __forceinline__ void q4tc_cp16(unsigned dst, const void* src, bool ok) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(ok ? 16 : 0));
}
__device__ __forceinline__ void q4tc_cp4(unsigned dst, const void* src, bool ok) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(dst), "l"(src), "r"(ok ? 4 : 0));
}
__device__ __forceinline__ void q4tc_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N_>
__device__ __forceinline__ void q4tc_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N_)); }

template <int BM>
__device__ __forceinline__ void gemm_q4k_tc80v2_impl(const unsigned int* __restrict__ W, const int* __restrict__ A,
                                                     const float* __restrict__ aS, const float* __restrict__ bias, int N, int nSB,
                                                     int M, float* __restrict__ dst, int accum) {
    static_assert(BM % 16 == 0, "token tiles go in ldmatrix.x4 pairs of 8");
    constexpr int NT = BM / 8;
    constexpr int T = TQ_WARPS * 32;
    __shared__ __align__(16) unsigned char Ws[2][TQ_BN * TQ2_WS];
    __shared__ __align__(16) unsigned char As[2][BM * TQ2_AS];
    __shared__ __align__(16) uint4 Hs[2][TQ_BN];          // block headers, by block parity
    __shared__ __align__(16) float Sa[2][BM][4], Ua[2][BM][4];  // a stage's four group scales and scaled sums a token
    __shared__ float Sw[TQ_BN][TQ_G + 1], Mw[TQ_BN][TQ_G + 1];

    const int n0 = blockIdx.x * TQ_BN;
    const int m0 = blockIdx.y * BM;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int lr = lane >> 2, tig = lane & 3;
    const int nG = nSB * 8;
    const int aWords = nSB * 64;
    const int S = nSB * 2;  // stages: half blocks

    auto issue = [&](int s) {
        const int buf = s & 1, b = s >> 1, half = s & 1;
        // weights: 4 chunks of 16 packed bytes a row
        for (int c = threadIdx.x; c < TQ_BN * 4; c += T) {
            const int r = c >> 2, q = c & 3;
            const bool ok = n0 + r < N;
            const unsigned int* src = W + ((long)(ok ? n0 + r : 0) * nSB + b) * 36 + 4 + half * 16 + q * 4;
            q4tc_cp16(q4tc_smem_u32(&Ws[buf][r * TQ2_WS + q * 16]), src, ok);
        }
        if (half == 0) {
            for (int r = threadIdx.x; r < TQ_BN; r += T) {
                const bool ok = n0 + r < N;
                q4tc_cp16(q4tc_smem_u32(&Hs[b & 1][r]), W + ((long)(ok ? n0 + r : 0) * nSB + b) * 36, ok);
            }
        }
        // activations: 8 chunks of 16 bytes a token row
        for (int c = threadIdx.x; c < BM * 8; c += T) {
            const int r = c >> 3, q = c & 7;
            const bool ok = m0 + r < M;
            const int* src = A + (long)(ok ? m0 + r : 0) * aWords + b * 64 + half * 32 + q * 4;
            q4tc_cp16(q4tc_smem_u32(&As[buf][r * TQ2_AS + q * 16]), src, ok);
        }
        // a token's four group scales, then its four scaled sums
        for (int c = threadIdx.x; c < BM * 2; c += T) {
            const int r = c >> 1, u = c & 1;
            const bool ok = m0 + r < M;
            const float* src = aS + (long)(ok ? m0 + r : 0) * 2 * nG + u * nG + b * 8 + half * 4;
            q4tc_cp16(q4tc_smem_u32(u ? &Ua[buf][r][0] : &Sa[buf][r][0]), src, ok);
        }
        q4tc_commit();
    };

    float acc[NT][4];
#pragma unroll
    for (int j = 0; j < NT; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;

    issue(0);
    for (int s = 0; s < S; s++) {
        const int buf = s & 1, b = s >> 1, half = s & 1;
        if (s + 1 < S) {
            issue(s + 1);
            q4tc_wait<1>();
        } else {
            q4tc_wait<0>();
        }
        __syncthreads();
        if (half == 0) {
            // the block's eight group scales and minimums a weight row, four (row, group) pairs a thread
            for (int c = threadIdx.x; c < TQ_BN * TQ_G; c += T) {
                const int r = c >> 3, g = c & 7;
                const uint4 hdr = Hs[b & 1][r];
                const float d = __half2float(__ushort_as_half((unsigned short)(hdr.x & 0xffffu)));
                const float dmin = __half2float(__ushort_as_half((unsigned short)(hdr.x >> 16)));
                int sc, m;
                q4tc_scale_min(g, hdr.y, hdr.z, hdr.w, &sc, &m);
                Sw[r][g] = __fmul_rn(d, (float)sc);
                Mw[r][g] = __fmul_rn(dmin, (float)m);
            }
            __syncthreads();
        }
        const unsigned wsBase = q4tc_smem_u32(&Ws[buf][0]), asBase = q4tc_smem_u32(&As[buf][0]);
#pragma unroll
        for (int jp = 0; jp < 2; jp++) {
            unsigned p0, p1, p2, p3;
            {
                const int row = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                const int kb = jp * 32 + (lane >> 4) * 16;
                q4tc_ldsm_x4(p0, p1, p2, p3, wsBase + row * TQ2_WS + kb);
            }
#pragma unroll
            for (int hl = 0; hl < 2; hl++) {
                const int gg = jp * 2 + hl;     // group within the stage
                const int g = half * 4 + gg;    // group within the block
                const unsigned a0 = hl ? (p0 >> 4) & 0x0F0F0F0Fu : p0 & 0x0F0F0F0Fu;
                const unsigned a1 = hl ? (p1 >> 4) & 0x0F0F0F0Fu : p1 & 0x0F0F0F0Fu;
                const unsigned a2 = hl ? (p2 >> 4) & 0x0F0F0F0Fu : p2 & 0x0F0F0F0Fu;
                const unsigned a3 = hl ? (p3 >> 4) & 0x0F0F0F0Fu : p3 & 0x0F0F0F0Fu;
                const int w0 = warp * 16 + lr, w1 = w0 + 8;
                const float s0 = Sw[w0][g], s1 = Sw[w1][g], mn0 = Mw[w0][g], mn1 = Mw[w1][g];
#pragma unroll
                for (int j = 0; j < NT; j += 2) {
                    unsigned b0, b1, b2, b3;
                    {
                        const int row = (j + (lane >> 4)) * 8 + (lane & 7);
                        const int kb = gg * 32 + ((lane >> 3) & 1) * 16;
                        q4tc_ldsm_x4(b0, b1, b2, b3, asBase + row * TQ2_AS + kb);
                    }
                    int c0[4], c1[4];
                    q4tc_mma(c0, a0, a1, a2, a3, b0, b1);
                    q4tc_mma(c1, a0, a1, a2, a3, b2, b3);
#pragma unroll
                    for (int h = 0; h < 2; h++) {
                        const int jj = j + h;
                        const int* c = h ? c1 : c0;
                        const int t0 = jj * 8 + tig * 2, t1 = t0 + 1;
                        const float sa0 = Sa[buf][t0][gg], sa1 = Sa[buf][t1][gg], ua0 = Ua[buf][t0][gg], ua1 = Ua[buf][t1][gg];
                        acc[jj][0] = __fmaf_rn(-mn0, ua0, __fmaf_rn(q4tc_i2f(c[0]), __fmul_rn(s0, sa0), acc[jj][0]));
                        acc[jj][1] = __fmaf_rn(-mn0, ua1, __fmaf_rn(q4tc_i2f(c[1]), __fmul_rn(s0, sa1), acc[jj][1]));
                        acc[jj][2] = __fmaf_rn(-mn1, ua0, __fmaf_rn(q4tc_i2f(c[2]), __fmul_rn(s1, sa0), acc[jj][2]));
                        acc[jj][3] = __fmaf_rn(-mn1, ua1, __fmaf_rn(q4tc_i2f(c[3]), __fmul_rn(s1, sa1), acc[jj][3]));
                    }
                }
            }
        }
        __syncthreads();  // the buffer this stage read is the next issue's
    }

#pragma unroll
    for (int j = 0; j < NT; j++) {
#pragma unroll
        for (int e = 0; e < 4; e++) {
            const int n = n0 + warp * 16 + lr + (e >> 1) * 8;
            const int m = m0 + j * 8 + tig * 2 + (e & 1);
            if (n >= N || m >= M) continue;
            const float val = acc[j][e] + (bias ? bias[n] : 0.f);
            dst[(long)m * N + n] = accum ? dst[(long)m * N + n] + val : val;
        }
    }
}

extern "C" __global__ void __launch_bounds__(TQ_WARPS * 32) gemm_q4k_tc80v2_bm16(
    const unsigned int* __restrict__ W, const int* __restrict__ A, const float* __restrict__ aS, const float* __restrict__ bias, int N,
    int nSB, int M, float* __restrict__ dst, int accum) {
    gemm_q4k_tc80v2_impl<16>(W, A, aS, bias, N, nSB, M, dst, accum);
}

extern "C" __global__ void __launch_bounds__(TQ_WARPS * 32) gemm_q4k_tc80v2_bm32(
    const unsigned int* __restrict__ W, const int* __restrict__ A, const float* __restrict__ aS, const float* __restrict__ bias, int N,
    int nSB, int M, float* __restrict__ dst, int accum) {
    gemm_q4k_tc80v2_impl<32>(W, A, aS, bias, N, nSB, M, dst, accum);
}

extern "C" __global__ void __launch_bounds__(TQ_WARPS * 32) gemm_q4k_tc80v2_bm64(
    const unsigned int* __restrict__ W, const int* __restrict__ A, const float* __restrict__ aS, const float* __restrict__ bias, int N,
    int nSB, int M, float* __restrict__ dst, int accum) {
    gemm_q4k_tc80v2_impl<64>(W, A, aS, bias, N, nSB, M, dst, accum);
}

// gemm_q4k_tc80v5: v2 rebuilt for occupancy (ncu on v2: 255 registers a thread, spilling; 39 KB of shared memory a block; two
// 4-warp blocks a SM, 2 warps a scheduler, an instruction every ~1.9 cycles, "wait" and short-scoreboard the top stalls).
//   - Registers: the group loop is not unrolled (only the token tiles are), so one group's MMA results are live at a time,
//     not a whole stage's; __launch_bounds__(128, 3) holds it to three blocks' worth.
//   - Shared memory, ~30 KB: no Sw/Mw tables (each thread decodes its two rows' scale and minimum for the group from the
//     block header, ~20 instructions against the fold's ~200), and the weight and token rows XOR-swizzled in 16-byte chunks
//     instead of padded (weight chunk c of row r at c ^ ((r >> 1) & 3), token chunk c at c ^ (r & 7)): conflict-free ldmatrix
//     at 64- and 128-byte strides.
// The fold is v1's formula in v1's order: each output equals gemm_q4k_tc80's to the bit.
#define TQ5_WS 64   // a weight row's stage bytes: 64 packed, swizzled
#define TQ5_AS 128  // a token row's stage bytes: 128 int8, swizzled

__device__ __forceinline__ int q4tc5_wsw(int r, int c) { return r * TQ5_WS + ((c ^ ((r >> 1) & 3)) << 4); }
__device__ __forceinline__ int q4tc5_asw(int r, int c) { return r * TQ5_AS + ((c ^ (r & 7)) << 4); }

template <int BM>
__device__ __forceinline__ void gemm_q4k_tc80v5_impl(const unsigned int* __restrict__ W, const int* __restrict__ A,
                                                     const float* __restrict__ aS, const float* __restrict__ bias, int N, int nSB,
                                                     int M, float* __restrict__ dst, int accum) {
    static_assert(BM % 16 == 0, "token tiles go in ldmatrix.x4 pairs of 8");
    constexpr int NT = BM / 8;
    constexpr int T = TQ_WARPS * 32;
    __shared__ __align__(128) unsigned char Ws[2][TQ_BN * TQ5_WS];
    __shared__ __align__(128) unsigned char As[2][BM * TQ5_AS];
    __shared__ __align__(16) uint4 Hs[2][TQ_BN];
    __shared__ __align__(16) float Sa[2][BM][4], Ua[2][BM][4];

    const int n0 = blockIdx.x * TQ_BN;
    const int m0 = blockIdx.y * BM;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int lr = lane >> 2, tig = lane & 3;
    const int nG = nSB * 8;
    const int S = nSB * 2;
    const int w0 = warp * 16 + lr, w1 = w0 + 8;

    float acc[NT][4];
#pragma unroll
    for (int j = 0; j < NT; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;

    auto issue = [&](int s) {
        const int buf = s & 1, b = s >> 1, half = s & 1;
        for (int c = threadIdx.x; c < TQ_BN * 4; c += T) {
            const int r = c >> 2, q = c & 3;
            const bool ok = n0 + r < N;
            q4tc_cp16(q4tc_smem_u32(&Ws[buf][q4tc5_wsw(r, q)]), W + ((long)(ok ? n0 + r : 0) * nSB + b) * 36 + 4 + half * 16 + q * 4, ok);
        }
        if (half == 0) {
            for (int r = threadIdx.x; r < TQ_BN; r += T) {
                const bool ok = n0 + r < N;
                q4tc_cp16(q4tc_smem_u32(&Hs[b & 1][r]), W + ((long)(ok ? n0 + r : 0) * nSB + b) * 36, ok);
            }
        }
        for (int c = threadIdx.x; c < BM * 8; c += T) {
            const int r = c >> 3, q = c & 7;
            const bool ok = m0 + r < M;
            q4tc_cp16(q4tc_smem_u32(&As[buf][q4tc5_asw(r, q)]), A + (long)(ok ? m0 + r : 0) * (nSB * 64) + b * 64 + half * 32 + q * 4, ok);
        }
        for (int c = threadIdx.x; c < BM * 2; c += T) {
            const int r = c >> 1, u = c & 1;
            const bool ok = m0 + r < M;
            q4tc_cp16(q4tc_smem_u32(u ? &Ua[buf][r][0] : &Sa[buf][r][0]),
                      aS + (long)(ok ? m0 + r : 0) * 2 * nG + u * nG + b * 8 + half * 4, ok);
        }
        q4tc_commit();
    };

    issue(0);
#pragma unroll 1
    for (int s = 0; s < S; s++) {
        const int buf = s & 1, b = s >> 1, half = s & 1;
        if (s + 1 < S) {
            issue(s + 1);
            q4tc_wait<1>();
        } else {
            q4tc_wait<0>();
        }
        __syncthreads();
        const uint4 h0 = Hs[b & 1][w0], h1 = Hs[b & 1][w1];
        const float d0 = __half2float(__ushort_as_half((unsigned short)(h0.x & 0xffffu)));
        const float dm0 = __half2float(__ushort_as_half((unsigned short)(h0.x >> 16)));
        const float d1 = __half2float(__ushort_as_half((unsigned short)(h1.x & 0xffffu)));
        const float dm1 = __half2float(__ushort_as_half((unsigned short)(h1.x >> 16)));
        const unsigned wsBase = q4tc_smem_u32(&Ws[buf][0]), asBase = q4tc_smem_u32(&As[buf][0]);
#pragma unroll 1
        for (int gg = 0; gg < 4; gg++) {
            const int g = half * 4 + gg;
            // this group's scale and minimum for the thread's two weight rows, as v1's table held them
            int sc, mq;
            q4tc_scale_min(g, h0.y, h0.z, h0.w, &sc, &mq);
            const float s0 = __fmul_rn(d0, (float)sc), mn0 = __fmul_rn(dm0, (float)mq);
            q4tc_scale_min(g, h1.y, h1.z, h1.w, &sc, &mq);
            const float s1 = __fmul_rn(d1, (float)sc), mn1 = __fmul_rn(dm1, (float)mq);
            unsigned a0, a1, a2, a3;
            {
                const int row = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                const int chunk = (gg >> 1) * 2 + (lane >> 4);  // 16-byte chunk of the pair's 32 packed bytes
                q4tc_ldsm_x4(a0, a1, a2, a3, wsBase + q4tc5_wsw(row, chunk));
                const int sh = (gg & 1) * 4;
                a0 = (a0 >> sh) & 0x0F0F0F0Fu;
                a1 = (a1 >> sh) & 0x0F0F0F0Fu;
                a2 = (a2 >> sh) & 0x0F0F0F0Fu;
                a3 = (a3 >> sh) & 0x0F0F0F0Fu;
            }
#pragma unroll
            for (int j = 0; j < NT; j += 2) {
                unsigned b0, b1, b2, b3;
                {
                    const int row = (j + (lane >> 4)) * 8 + (lane & 7);
                    const int chunk = gg * 2 + ((lane >> 3) & 1);
                    q4tc_ldsm_x4(b0, b1, b2, b3, asBase + q4tc5_asw(row, chunk));
                }
                int c0[4], c1[4];
                q4tc_mma(c0, a0, a1, a2, a3, b0, b1);
                q4tc_mma(c1, a0, a1, a2, a3, b2, b3);
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    const int jj = j + h;
                    const int* c = h ? c1 : c0;
                    const int t0 = jj * 8 + tig * 2, t1 = t0 + 1;
                    const float sa0 = Sa[buf][t0][gg], sa1 = Sa[buf][t1][gg], ua0 = Ua[buf][t0][gg], ua1 = Ua[buf][t1][gg];
                    acc[jj][0] = __fmaf_rn(-mn0, ua0, __fmaf_rn(q4tc_i2f(c[0]), __fmul_rn(s0, sa0), acc[jj][0]));
                    acc[jj][1] = __fmaf_rn(-mn0, ua1, __fmaf_rn(q4tc_i2f(c[1]), __fmul_rn(s0, sa1), acc[jj][1]));
                    acc[jj][2] = __fmaf_rn(-mn1, ua0, __fmaf_rn(q4tc_i2f(c[2]), __fmul_rn(s1, sa0), acc[jj][2]));
                    acc[jj][3] = __fmaf_rn(-mn1, ua1, __fmaf_rn(q4tc_i2f(c[3]), __fmul_rn(s1, sa1), acc[jj][3]));
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int j = 0; j < NT; j++) {
#pragma unroll
        for (int e = 0; e < 4; e++) {
            const int n = n0 + warp * 16 + lr + (e >> 1) * 8;
            const int m = m0 + j * 8 + tig * 2 + (e & 1);
            if (n >= N || m >= M) continue;
            const float val = acc[j][e] + (bias ? bias[n] : 0.f);
            dst[(long)m * N + n] = accum ? dst[(long)m * N + n] + val : val;
        }
    }
}

#define Q4TC5(name, BM, MINB)                                                                                               \
    extern "C" __global__ void __launch_bounds__(TQ_WARPS * 32, MINB) name(                                                \
        const unsigned int* __restrict__ W, const int* __restrict__ A, const float* __restrict__ aS,                        \
        const float* __restrict__ bias, int N, int nSB, int M, float* __restrict__ dst, int accum) {                       \
        gemm_q4k_tc80v5_impl<BM>(W, A, aS, bias, N, nSB, M, dst, accum);                                                   \
    }
Q4TC5(gemm_q4k_tc80v5_bm64, 64, 3)
Q4TC5(gemm_q4k_tc80v5_bm64b2, 64, 2)
Q4TC5(gemm_q4k_tc80v5_bm32, 32, 4)
#undef Q4TC5

// ---- K256: per-256 activations for the q4k prefill GEMM (#86's open step) ----
//
// gemm_q4k_tc80v5 spends ~52% of its instructions folding each 32-group's exact int32 dot into fp32 (ncu: IMMA 2.3%): the
// per-32 activation scale makes every group's dot a float of its own. Quantizing a token's activations per 256 (one scale a
// Q4_K block, llama.cpp's q8_K for these weights) moves the group's weight scale into the integer domain:
//
//   dst[m,n] = sum_b s_b[m] * ( d_b[n] * sum_g sc_g[n]*dot_g  -  dmin_b[n] * sum_g mn_g[n]*isum_g[m] )
//
// with isum_g the group's int8 code sum. Per output and group: one IMAD for the dot, one for the minimum; one float fold a block.
// It is a fidelity change against the per-32 path (coarser activations), so it is its own kernel, gated on its own.

// quant_k256_batched: row m of x [M, K] (K a multiple of 256) to int8 codes q [M, K/4 words], one scale a 256-block
// s [M, K/256], and each 32-group's code sum isum [M, K/32]. grid.x = M, blockDim 256: thread t holds element 256·b + t.
extern "C" __global__ void __launch_bounds__(256) quant_k256_batched(const float* __restrict__ x, int K, int* __restrict__ q,
                                                                    float* __restrict__ s, int* __restrict__ isum, int M) {
    __shared__ float red[8];
    const int m = blockIdx.x, t = threadIdx.x, lane = t & 31, w = t >> 5;
    const int nSB = K / 256;
    const float* xr = x + (long)m * K;
    for (int b = 0; b < nSB; b++) {
        const float v = xr[b * 256 + t];
        float ma = fabsf(v);
        for (int o = 16; o > 0; o >>= 1) ma = fmaxf(ma, __shfl_xor_sync(0xffffffffu, ma, o));
        if (lane == 0) red[w] = ma;
        __syncthreads();
        float bm = red[0];
        for (int i = 1; i < 8; i++) bm = fmaxf(bm, red[i]);
        __syncthreads();
        const float sc = bm / 127.f;
        const float inv = sc > 0.f ? 1.f / sc : 0.f;
        int c = __float2int_rn(v * inv);
        c = max(-127, min(127, c));
        int sum = c;
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        int packed = 0;
        for (int k = 0; k < 4; k++) packed |= (__shfl_sync(0xffffffffu, c, (4 * lane + k) & 31) & 0xff) << (8 * k);
        if (lane < 8) q[(long)m * (K / 4) + b * 64 + w * 8 + lane] = packed;
        if (lane == 0) isum[(long)m * (K / 32) + b * 8 + w] = sum;
        if (t == 0) s[(long)m * nSB + b] = sc;
    }
}

template <int BM>
__device__ __forceinline__ void gemm_q4k_tc80k_impl(const unsigned int* __restrict__ W, const int* __restrict__ A,
                                                    const float* __restrict__ aS256, const int* __restrict__ aSum,
                                                    const float* __restrict__ bias, int N, int nSB, int M, float* __restrict__ dst,
                                                    int accum) {
    static_assert(BM % 16 == 0, "token tiles go in ldmatrix.x4 pairs of 8");
    constexpr int NT = BM / 8;
    constexpr int T = TQ_WARPS * 32;
    __shared__ __align__(128) unsigned char Ws[2][TQ_BN * TQ5_WS];
    __shared__ __align__(128) unsigned char As[2][BM * TQ5_AS];
    __shared__ __align__(16) uint4 Hs[2][TQ_BN];
    __shared__ __align__(16) int Is[2][BM][4];  // a stage's four group code sums a token
    __shared__ __align__(16) float Sb[2][BM];   // a block's scale a token, by block parity

    const int n0 = blockIdx.x * TQ_BN;
    const int m0 = blockIdx.y * BM;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int lr = lane >> 2, tig = lane & 3;
    const int nG = nSB * 8;
    const int S = nSB * 2;
    const int w0 = warp * 16 + lr, w1 = w0 + 8;

    float acc[NT][4];
    int idot[NT][4], imin[NT][4];
#pragma unroll
    for (int j = 0; j < NT; j++)
#pragma unroll
        for (int e = 0; e < 4; e++) acc[j][e] = 0.f, idot[j][e] = 0, imin[j][e] = 0;

    auto issue = [&](int s) {
        const int buf = s & 1, b = s >> 1, half = s & 1;
        for (int c = threadIdx.x; c < TQ_BN * 4; c += T) {
            const int r = c >> 2, q = c & 3;
            const bool ok = n0 + r < N;
            q4tc_cp16(q4tc_smem_u32(&Ws[buf][q4tc5_wsw(r, q)]), W + ((long)(ok ? n0 + r : 0) * nSB + b) * 36 + 4 + half * 16 + q * 4, ok);
        }
        if (half == 0) {
            for (int r = threadIdx.x; r < TQ_BN; r += T) {
                const bool ok = n0 + r < N;
                q4tc_cp16(q4tc_smem_u32(&Hs[b & 1][r]), W + ((long)(ok ? n0 + r : 0) * nSB + b) * 36, ok);
            }
            for (int r = threadIdx.x; r < BM; r += T) {
                const bool ok = m0 + r < M;
                q4tc_cp4(q4tc_smem_u32(&Sb[b & 1][r]), aS256 + (long)(ok ? m0 + r : 0) * nSB + b, ok);
            }
        }
        for (int c = threadIdx.x; c < BM * 8; c += T) {
            const int r = c >> 3, q = c & 7;
            const bool ok = m0 + r < M;
            q4tc_cp16(q4tc_smem_u32(&As[buf][q4tc5_asw(r, q)]), A + (long)(ok ? m0 + r : 0) * (nSB * 64) + b * 64 + half * 32 + q * 4, ok);
        }
        for (int r = threadIdx.x; r < BM; r += T) {
            const bool ok = m0 + r < M;
            q4tc_cp16(q4tc_smem_u32(&Is[buf][r][0]), aSum + (long)(ok ? m0 + r : 0) * nG + b * 8 + half * 4, ok);
        }
        q4tc_commit();
    };

    issue(0);
#pragma unroll 1
    for (int s = 0; s < S; s++) {
        const int buf = s & 1, b = s >> 1, half = s & 1;
        if (s + 1 < S) {
            issue(s + 1);
            q4tc_wait<1>();
        } else {
            q4tc_wait<0>();
        }
        __syncthreads();
        const uint4 h0 = Hs[b & 1][w0], h1 = Hs[b & 1][w1];
        const unsigned wsBase = q4tc_smem_u32(&Ws[buf][0]), asBase = q4tc_smem_u32(&As[buf][0]);
        int mq0[4], mq1[4];
#pragma unroll 1
        for (int gg = 0; gg < 4; gg++) {
            const int g = half * 4 + gg;
            int sc0, sc1, mm;
            q4tc_scale_min(g, h0.y, h0.z, h0.w, &sc0, &mm);
            mq0[0] = mm;
            q4tc_scale_min(g, h1.y, h1.z, h1.w, &sc1, &mm);
            mq1[0] = mm;
            unsigned a0, a1, a2, a3;
            {
                const int row = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                const int chunk = (gg >> 1) * 2 + (lane >> 4);
                q4tc_ldsm_x4(a0, a1, a2, a3, wsBase + q4tc5_wsw(row, chunk));
                const int sh = (gg & 1) * 4;
                a0 = (a0 >> sh) & 0x0F0F0F0Fu;
                a1 = (a1 >> sh) & 0x0F0F0F0Fu;
                a2 = (a2 >> sh) & 0x0F0F0F0Fu;
                a3 = (a3 >> sh) & 0x0F0F0F0Fu;
            }
#pragma unroll
            for (int j = 0; j < NT; j += 2) {
                unsigned b0, b1, b2, b3;
                {
                    const int row = (j + (lane >> 4)) * 8 + (lane & 7);
                    const int chunk = gg * 2 + ((lane >> 3) & 1);
                    q4tc_ldsm_x4(b0, b1, b2, b3, asBase + q4tc5_asw(row, chunk));
                }
                int c0[4], c1[4];
                q4tc_mma(c0, a0, a1, a2, a3, b0, b1);
                q4tc_mma(c1, a0, a1, a2, a3, b2, b3);
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    const int jj = j + h;
                    const int* c = h ? c1 : c0;
                    const int t0 = jj * 8 + tig * 2;
                    const int i0 = Is[buf][t0][gg], i1 = Is[buf][t0 + 1][gg];
                    idot[jj][0] += c[0] * sc0;
                    idot[jj][1] += c[1] * sc0;
                    idot[jj][2] += c[2] * sc1;
                    idot[jj][3] += c[3] * sc1;
                    imin[jj][0] += mq0[0] * i0;
                    imin[jj][1] += mq0[0] * i1;
                    imin[jj][2] += mq1[0] * i0;
                    imin[jj][3] += mq1[0] * i1;
                }
            }
        }
        if (half == 1) {
            // the block's fold: one float step a block for each output
            const float d0 = __half2float(__ushort_as_half((unsigned short)(h0.x & 0xffffu)));
            const float dm0 = __half2float(__ushort_as_half((unsigned short)(h0.x >> 16)));
            const float d1 = __half2float(__ushort_as_half((unsigned short)(h1.x & 0xffffu)));
            const float dm1 = __half2float(__ushort_as_half((unsigned short)(h1.x >> 16)));
#pragma unroll
            for (int jj = 0; jj < NT; jj++) {
                const int t0 = jj * 8 + tig * 2;
                const float s0 = Sb[b & 1][t0], s1 = Sb[b & 1][t0 + 1];
                acc[jj][0] = __fmaf_rn(__int2float_rn(idot[jj][0]), d0 * s0, __fmaf_rn(__int2float_rn(imin[jj][0]), -(dm0 * s0), acc[jj][0]));
                acc[jj][1] = __fmaf_rn(__int2float_rn(idot[jj][1]), d0 * s1, __fmaf_rn(__int2float_rn(imin[jj][1]), -(dm0 * s1), acc[jj][1]));
                acc[jj][2] = __fmaf_rn(__int2float_rn(idot[jj][2]), d1 * s0, __fmaf_rn(__int2float_rn(imin[jj][2]), -(dm1 * s0), acc[jj][2]));
                acc[jj][3] = __fmaf_rn(__int2float_rn(idot[jj][3]), d1 * s1, __fmaf_rn(__int2float_rn(imin[jj][3]), -(dm1 * s1), acc[jj][3]));
#pragma unroll
                for (int e = 0; e < 4; e++) idot[jj][e] = 0, imin[jj][e] = 0;
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int j = 0; j < NT; j++) {
#pragma unroll
        for (int e = 0; e < 4; e++) {
            const int n = n0 + warp * 16 + lr + (e >> 1) * 8;
            const int m = m0 + j * 8 + tig * 2 + (e & 1);
            if (n >= N || m >= M) continue;
            const float val = acc[j][e] + (bias ? bias[n] : 0.f);
            dst[(long)m * N + n] = accum ? dst[(long)m * N + n] + val : val;
        }
    }
}

#define Q4TCK(name, BM, MINB)                                                                                               \
    extern "C" __global__ void __launch_bounds__(TQ_WARPS * 32, MINB) name(                                                \
        const unsigned int* __restrict__ W, const int* __restrict__ A, const float* __restrict__ aS256,                    \
        const int* __restrict__ aSum, const float* __restrict__ bias, int N, int nSB, int M, float* __restrict__ dst,      \
        int accum) {                                                                                                         \
        gemm_q4k_tc80k_impl<BM>(W, A, aS256, aSum, bias, N, nSB, M, dst, accum);                                           \
    }
Q4TCK(gemm_q4k_tc80k_bm64, 64, 2)
Q4TCK(gemm_q4k_tc80k_bm32, 32, 3)
#undef Q4TCK
