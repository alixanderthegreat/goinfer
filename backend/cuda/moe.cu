// moe.cu — sparse mixture-of-experts decode kernels for the cgo-free CUDA backend.
//
// Mirrors the design already validated on WebGPU (gpu/moe.go) and Metal (metal/moe.go): the
// router runs ON the GPU and writes idx[k]/wgt[k]; the experts are ROW-STACKED into one
// buffer per projection, so an expert is selected by INDEXING (idx[slot]*rowsPerExpert + row)
// rather than by binding a different buffer per token. That keeps the launch geometry fixed
// and the dispatch chain static, which is what the resident runner needs.
//
// Compiled to PTX offline by build_ptx.sh (NVRTC compute_75), go:embed'd, driver-JIT'd.

#include <cuda_fp16.h>

// NVRTC compiles without the host <math.h>, so INFINITY is not defined. __int_as_float is the
// CUDA-native spelling and is what the fp32 +inf bit pattern means anyway.
#define MOE_NEG_INF (-__int_as_float(0x7f800000))

// MOE_MAX_E bounds moe_route's shared scratch (score[]/sel[] below): 512 covers the 384-expert
// families (Kimi-K2, DeepSeek-V4-Pro). buildMoE rejects a model with more.
//
// CHANGING THIS FILE REQUIRES REGENERATING THE AUDITED moe.ptx, at the PINNED toolchain (NVRTC
// 12.6.85) and only after the byte-identical rebuild-unchanged control run: see
// cuda/testdata/REGEN.md and the policy note in router_f32.cu.
#define MOE_MAX_E 512 // router cap; buildMoE rejects larger
#define MOE_MAX_G 64  // group-limited routing cap
#define MOE_ROUTE_MAX_THREADS 1024 // 32 warps: the cross-warp step reduces one partial a warp in one warp

extern "C" {

// moe_route: score -> select top-k -> weights, for one token, in ONE block of any size (1 up to
// MOE_ROUTE_MAX_THREADS; the resident launches 256). Semantics mirror decoder's CPU router exactly
// (see gpu/moe.go, metal/moe.go), and the outputs are bit-identical at every block size:
//
//   sigmoid=0 -> softmax over logits; sigmoid=1 -> per-expert sigmoid (DeepSeek/GLM).
//   sel = score + bias   (bias is zeros when the arch has none)
//   nGroup>1 -> DeepSeek group-limited: partition into nGroup contiguous groups, score each by
//               the SUM OF ITS TOP-2 sel values, keep the best topkGroup groups, mask the rest.
//   top-k on sel (strict > so ties take the LOWEST index — matches the CPU), but the emitted
//   weight is score[best], NOT sel[best]: the bias steers SELECTION only, never the weight.
//   norm=1 -> renormalize the k weights to sum 1; scale != 0,1 -> routed_scaling_factor.
//
// What runs in parallel is what is exact in any order: each element's score and sel, the softmax
// max (fmaxf), and each top-k round's argmax (the largest value, ties to the lowest index). What
// depends on order stays on thread 0 in index order, as in the serial router: the softmax sum, the
// group scores and group pick, and the weights' sum, norm and scale. The reductions run in warp
// shuffles, then once across the warps' partials, so a round costs two block barriers.
__device__ __forceinline__ void moe_route_pick(float v, int i, float& bv, int& bi) {
    if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
}

// moe_route_warp_pick folds the (value, index) pairs of a warp's first width lanes into lane 0.
__device__ __forceinline__ void moe_route_warp_pick(float& bv, int& bi, int lane, int width) {
    unsigned mask = width == 32 ? 0xffffffffu : (1u << width) - 1u;
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(mask, bv, off);
        int oi = __shfl_down_sync(mask, bi, off);
        if (lane + off < width) moe_route_pick(ov, oi, bv, bi);
    }
}

// moe_route_warp_max folds fmaxf over a warp's first width lanes into lane 0.
__device__ __forceinline__ float moe_route_warp_max(float v, int lane, int width) {
    unsigned mask = width == 32 ? 0xffffffffu : (1u << width) - 1u;
    for (int off = 16; off > 0; off >>= 1) {
        float o = __shfl_down_sync(mask, v, off);
        if (lane + off < width) v = fmaxf(v, o);
    }
    return v;
}

__global__ void moe_route(const float* __restrict__ logits, const float* __restrict__ bias,
                          unsigned int* __restrict__ outIdx, float* __restrict__ outWgt,
                          int nE, int k, int sigmoid, int norm, float scale,
                          int nGroup, int topkGroup) {
    __shared__ float score[MOE_MAX_E];
    __shared__ float sel[MOE_MAX_E];
    __shared__ float redV[MOE_MAX_G]; // one partial a warp; the group scores when nGroup > 1
    __shared__ int redI[MOE_MAX_G];   // the partials' indices; the kept groups when nGroup > 1
    __shared__ float inv;
    if (blockIdx.x != 0) return;
    const int t = threadIdx.x, nt = blockDim.x;
    const int lane = t & 31, warp = t >> 5, nWarps = (nt + 31) >> 5;
    const int width = min(32, nt - (warp << 5)); // the last warp of a block that is not a multiple of 32 is partial

    if (sigmoid) {
        for (int i = t; i < nE; i += nt) score[i] = 1.0f / (1.0f + __expf(-logits[i]));
    } else {
        float mx = logits[0];
        for (int i = t; i < nE; i += nt) mx = fmaxf(mx, logits[i]);
        mx = moe_route_warp_max(mx, lane, width);
        if (lane == 0) redV[warp] = mx;
        __syncthreads();
        if (warp == 0) {
            mx = lane < nWarps ? redV[lane] : logits[0];
            mx = moe_route_warp_max(mx, lane, width);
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
                float t1 = MOE_NEG_INF, t2 = MOE_NEG_INF;
                for (int i = g * gsz; i < (g + 1) * gsz; i++) {
                    float v = sel[i];
                    if (v > t1) { t2 = t1; t1 = v; }
                    else if (v > t2) { t2 = v; }
                }
                gscore[g] = t1 + t2;
            }
            for (int g = 0; g < nGroup; g++) keep[g] = 0;
            for (int j = 0; j < topkGroup; j++) {
                int bg = 0; float bv = MOE_NEG_INF; bool found = false;
                for (int g = 0; g < nGroup; g++) if (!keep[g] && gscore[g] > bv) { bv = gscore[g]; bg = g; found = true; }
                if (found) keep[bg] = 1;
            }
            for (int g = 0; g < nGroup; g++)
                if (!keep[g])
                    for (int i = g * gsz; i < (g + 1) * gsz; i++) sel[i] = MOE_NEG_INF;
        }
        __syncthreads();
    }

    // Each round: a thread keeps the first index of its largest sel (strict >, ascending), then the
    // block keeps the largest value, ties to the lowest index; an empty pick (every sel -inf or NaN)
    // is index 0, as the serial scan's initial best. (-inf, MOE_MAX_E) is the neutral pair.
    float wsum = 0.f;
    for (int j = 0; j < k; j++) {
        float bv = MOE_NEG_INF; int bi = MOE_MAX_E;
        for (int i = t; i < nE; i += nt) if (sel[i] > bv) { bv = sel[i]; bi = i; }
        moe_route_warp_pick(bv, bi, lane, width);
        if (lane == 0) { redV[warp] = bv; redI[warp] = bi; }
        __syncthreads();
        if (warp == 0) {
            bv = lane < nWarps ? redV[lane] : MOE_NEG_INF;
            bi = lane < nWarps ? redI[lane] : MOE_MAX_E;
            moe_route_warp_pick(bv, bi, lane, width);
            if (t == 0) {
                int best = bi == MOE_MAX_E ? 0 : bi;
                outIdx[j] = (unsigned int)best;
                outWgt[j] = score[best]; // the WEIGHT is the raw score; bias only steered selection
                wsum += score[best];
                sel[best] = MOE_NEG_INF;
            }
        }
        __syncthreads();
    }
    if (t == 0) {
        if (norm && wsum > 0.f) for (int j = 0; j < k; j++) outWgt[j] /= wsum;
        if (scale != 0.f && scale != 1.f) for (int j = 0; j < k; j++) outWgt[j] *= scale;
    }
}

// gemv_f32_a8: the ROUTER projection — f32 weights [nE, H] against the int8-quantized
// activation. The router stays f32 because its output steers a DISCRETE choice: quantizing it
// risks flipping an expert near a tie, and a flipped expert is a cliff, not a small error
// (goinfer's own SSM work traced a 66%-agreement wall to exactly that class of discrete flip).
// One block per output row.
__global__ void gemv_f32_a8(const float* __restrict__ W, const int* __restrict__ a,
                            const float* __restrict__ aScalePtr, int N, int K,
                            float* __restrict__ dst) {
    int n = blockIdx.x;
    if (n >= N) return;
    const float* wr = W + (long)n * K;
    float aScale = *aScalePtr;
    int t = threadIdx.x, nt = blockDim.x;
    float acc = 0.f;
    // a packs 4 int8 per int, matching the dense path's activation layout.
    for (int k4 = t; k4 < K / 4; k4 += nt) {
        int packed = a[k4];
        #pragma unroll
        for (int b = 0; b < 4; b++) {
            int q = (int)(char)((packed >> (8 * b)) & 0xff);
            acc += wr[4 * k4 + b] * (float)q;
        }
    }
    extern __shared__ float red[];
    red[t] = acc; __syncthreads();
    for (int o = nt >> 1; o > 0; o >>= 1) { if (t < o) red[t] += red[t + o]; __syncthreads(); }
    if (t == 0) dst[n] = red[0] * aScale;
}

// gemv_w4a8_moe: an INDEXED stacked-expert W4A8 GEMV. Identical math to gemv_w4a8_fwd, except
// the weight row is offset by the ROUTED expert: idx[slot]*rowsPerExpert + row. That is the
// whole trick — one buffer holds every expert's rows, so selecting an expert is arithmetic on
// the row index and the launch geometry never changes with the routing.
__global__ void gemv_w4a8_moe(const unsigned int* __restrict__ W, const int* __restrict__ a,
                              const __half* __restrict__ gs, const float* __restrict__ aScalePtr,
                              const unsigned int* __restrict__ idx, int slot, int rowsPerExpert,
                              int N, int Kwords, int Kgroups, float* __restrict__ dst) {
    int row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    if (row >= N) return;
    int lane = threadIdx.x & 31;
    long wrow = (long)idx[slot] * rowsPerExpert + row;
    const unsigned int* wr = W + wrow * Kwords;
    const __half* sr = gs + wrow * Kgroups;
    float aScale = *aScalePtr;
    float facc = 0.f;
    int base = 0;
    for (; base + 64 <= Kwords; base += 64) {
        int wi = base + lane, wj = wi + 32;
        unsigned int w0 = wr[wi], w1 = wr[wj];
        int p0 = 0, p1 = 0;
        p0 = __dp4a((int)__vsub4(w0 & 0x0F0F0F0Fu, 0x08080808u), a[2 * wi], p0);
        p0 = __dp4a((int)__vsub4((w0 >> 4) & 0x0F0F0F0Fu, 0x08080808u), a[2 * wi + 1], p0);
        p1 = __dp4a((int)__vsub4(w1 & 0x0F0F0F0Fu, 0x08080808u), a[2 * wj], p1);
        p1 = __dp4a((int)__vsub4((w1 >> 4) & 0x0F0F0F0Fu, 0x08080808u), a[2 * wj + 1], p1);
        facc += (float)p0 * __half2float(sr[wi >> 2]) + (float)p1 * __half2float(sr[wj >> 2]);
    }
    for (; base < Kwords; base += 32) {
        int wi = base + lane;
        if (wi < Kwords) { // ragged tail: Kwords need NOT be a multiple of 32
            unsigned int word = wr[wi];
            int p = 0;
            p = __dp4a((int)__vsub4(word & 0x0F0F0F0Fu, 0x08080808u), a[2 * wi], p);
            p = __dp4a((int)__vsub4((word >> 4) & 0x0F0F0F0Fu, 0x08080808u), a[2 * wi + 1], p);
            facc += (float)p * __half2float(sr[wi >> 2]);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) facc += __shfl_down_sync(0xffffffffu, facc, off);
    if (lane == 0) dst[row] = facc * aScale;
}

// gemv_w4a8_moe_wacc: the same indexed GEMV, but the epilogue WEIGHT-ACCUMULATES into dst:
//   dst[row] += wgt[slot] * result
// This is the expert combine. Accumulating in the epilogue means the k experts sum straight
// into the residual stream with no separate combine pass and no per-expert scratch.
__global__ void gemv_w4a8_moe_wacc(const unsigned int* __restrict__ W, const int* __restrict__ a,
                                   const __half* __restrict__ gs, const float* __restrict__ aScalePtr,
                                   const unsigned int* __restrict__ idx, const float* __restrict__ wgt,
                                   int slot, int rowsPerExpert, int N, int Kwords, int Kgroups,
                                   float* __restrict__ dst) {
    int row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    if (row >= N) return;
    int lane = threadIdx.x & 31;
    long wrow = (long)idx[slot] * rowsPerExpert + row;
    const unsigned int* wr = W + wrow * Kwords;
    const __half* sr = gs + wrow * Kgroups;
    float aScale = *aScalePtr;
    float facc = 0.f;
    int base = 0;
    for (; base + 64 <= Kwords; base += 64) {
        int wi = base + lane, wj = wi + 32;
        unsigned int w0 = wr[wi], w1 = wr[wj];
        int p0 = 0, p1 = 0;
        p0 = __dp4a((int)__vsub4(w0 & 0x0F0F0F0Fu, 0x08080808u), a[2 * wi], p0);
        p0 = __dp4a((int)__vsub4((w0 >> 4) & 0x0F0F0F0Fu, 0x08080808u), a[2 * wi + 1], p0);
        p1 = __dp4a((int)__vsub4(w1 & 0x0F0F0F0Fu, 0x08080808u), a[2 * wj], p1);
        p1 = __dp4a((int)__vsub4((w1 >> 4) & 0x0F0F0F0Fu, 0x08080808u), a[2 * wj + 1], p1);
        facc += (float)p0 * __half2float(sr[wi >> 2]) + (float)p1 * __half2float(sr[wj >> 2]);
    }
    for (; base < Kwords; base += 32) {
        int wi = base + lane;
        if (wi < Kwords) {
            unsigned int word = wr[wi];
            int p = 0;
            p = __dp4a((int)__vsub4(word & 0x0F0F0F0Fu, 0x08080808u), a[2 * wi], p);
            p = __dp4a((int)__vsub4((word >> 4) & 0x0F0F0F0Fu, 0x08080808u), a[2 * wi + 1], p);
            facc += (float)p * __half2float(sr[wi >> 2]);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) facc += __shfl_down_sync(0xffffffffu, facc, off);
    if (lane == 0) dst[row] += wgt[slot] * (facc * aScale);
}

// gemv_w4a8_moe_wacc_bias: gemv_w4a8_moe_wacc plus gpt-oss's PER-EXPERT DOWN-PROJECTION BIAS.
//
//   dst[row] += wgt[slot] * (Down_e · act + downBias[e][row])
//
// THE BIAS IS INSIDE THE PARENTHESES AND THAT IS THE WHOLE POINT. The router weight scales the
// expert's OUTPUT, and the bias is part of that output — decoder/forward_gptoss.go computes
// `dst = Down·h + downBias` per expert and only then `out += w·dst`. Adding it after the scale
// (dst += w*(Down·h) + bias) would be wrong by a factor of w, and wrong AGAIN because every one
// of the k routed experts would add it rather than each contributing its own scaled copy.
//
// TWO INDEX ARRAYS, NOT ONE, and they differ only when expert caching is on:
//   idx[slot]  WHERE THE WEIGHTS LIVE   → a SLOT id under caching (the weight row moved)
//   bidx[slot] WHICH EXPERT IS RUNNING  → always the EXPERT id (this table never moves)
// Binding one for the other is the defect fixed in d9829ce for the gate‖up bias table; it is
// silent, because the two coincide whenever caching is off. bias == nullptr disables the term,
// so a family without per-expert down biases can share this kernel.
__global__ void gemv_w4a8_moe_wacc_bias(const unsigned int* __restrict__ W, const int* __restrict__ a,
                                        const __half* __restrict__ gs, const float* __restrict__ aScalePtr,
                                        const unsigned int* __restrict__ idx, const unsigned int* __restrict__ bidx,
                                        const float* __restrict__ bias, const float* __restrict__ wgt,
                                        int slot, int rowsPerExpert, int N, int Kwords, int Kgroups,
                                        float* __restrict__ dst) {
    int row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    if (row >= N) return;
    int lane = threadIdx.x & 31;
    long wrow = (long)idx[slot] * rowsPerExpert + row;
    const unsigned int* wr = W + wrow * Kwords;
    const __half* sr = gs + wrow * Kgroups;
    float aScale = *aScalePtr;
    float facc = 0.f;
    int base = 0;
    for (; base + 64 <= Kwords; base += 64) {
        int wi = base + lane, wj = wi + 32;
        unsigned int w0 = wr[wi], w1 = wr[wj];
        int p0 = 0, p1 = 0;
        p0 = __dp4a((int)__vsub4(w0 & 0x0F0F0F0Fu, 0x08080808u), a[2 * wi], p0);
        p0 = __dp4a((int)__vsub4((w0 >> 4) & 0x0F0F0F0Fu, 0x08080808u), a[2 * wi + 1], p0);
        p1 = __dp4a((int)__vsub4(w1 & 0x0F0F0F0Fu, 0x08080808u), a[2 * wj], p1);
        p1 = __dp4a((int)__vsub4((w1 >> 4) & 0x0F0F0F0Fu, 0x08080808u), a[2 * wj + 1], p1);
        facc += (float)p0 * __half2float(sr[wi >> 2]) + (float)p1 * __half2float(sr[wj >> 2]);
    }
    for (; base < Kwords; base += 32) {
        int wi = base + lane;
        if (wi < Kwords) {
            unsigned int word = wr[wi];
            int p = 0;
            p = __dp4a((int)__vsub4(word & 0x0F0F0F0Fu, 0x08080808u), a[2 * wi], p);
            p = __dp4a((int)__vsub4((word >> 4) & 0x0F0F0F0Fu, 0x08080808u), a[2 * wi + 1], p);
            facc += (float)p * __half2float(sr[wi >> 2]);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) facc += __shfl_down_sync(0xffffffffu, facc, off);
    if (lane == 0) {
        float b = bias ? bias[(long)bidx[slot] * N + row] : 0.f;
        dst[row] += wgt[slot] * (facc * aScale + b);
    }
}

// shared_gate_combine: the always-on shared expert's contribution.
//   gated   (Qwen-MoE):     dst[i] += sigmoid(gl[0]) * shDown[i]
//   ungated (GLM/DeepSeek): dst[i] += shDown[i]
__global__ void shared_gate_combine(float* __restrict__ dst, const float* __restrict__ shDown,
                                    const float* __restrict__ gl, int N, int ungated) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float g = ungated ? 1.0f : (1.0f / (1.0f + __expf(-gl[0])));
    dst[i] += g * shDown[i];
}

} // extern "C"
