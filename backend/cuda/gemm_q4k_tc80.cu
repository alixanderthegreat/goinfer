#include <cuda_fp16.h>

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
