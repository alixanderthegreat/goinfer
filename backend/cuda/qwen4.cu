// qwen4.cu — the Qwen4-MoE (qwen4_moe) decode steps that are not a GEMV, a Gated DeltaNet step (deltanet.cu) or QSA's indexer
// and sparse attention (qsa.cu). The reference is the CPU forward (internal/runtime/qwen4):
//
//   - q4_rep:          layer 0 copies the token's embedding into every hyper-connection stream.
//   - q4_group_norm:   Qwen4MoeTextRMSNorm over groups of n values with a (1+w) weight: the hyper-connection norm, and the n-gram
//                      block's key, query and conv norms. The sum of squares is in double, as the CPU takes it.
//   - q4_hc_down_act:  the mixer's low-rank activation, silu(down/hc).
//   - q4_hc_mix:       the mixed input, the mean over streams of sigmoid(up)*norm.
//   - q4_hc_inject:    stream s += sub * 2*sigmoid(inject_s/hc).
//   - q4_gnorm_sig:    the DeltaNet output norm w*rms(o) gated by sigmoid(z) (output_gate_type "sigmoid"); delta_gnorm gates by
//                      silu(z).
//   - q4_ple_gate:     the n-gram block's per-stream gate, sigmoid(signed sqrt(key_s·query_s/√H)), times the value.
//   - q4_ple_conv:     the n-gram block's dilated causal depthwise conv over the gated norms, added with the gated value into the
//                      streams, and this position's gated norm pushed into its ring slot.
//   - q4_dequant_w4:   a hyper-connection matrix held as int4 (upW's layout) widened to the floats WeightMat.Row gives, for the
//                      fast prefill class's f32 GEMMs. Decode multiplies it with gemv_w4f32.
//
// Every float multiply-add is an explicit intrinsic (TestKernelFMALint).

#include <cuda_fp16.h>

extern "C" {

__device__ __forceinline__ float q4_sigmoid(float x) { return (float)(1.0 / (1.0 + exp(-(double)x))); }

__device__ __forceinline__ float q4_silu(float x) { return __fmul_rn(x, q4_sigmoid(x)); }

// q4_rep: hyper[s*H + j] = x[j] for every stream s. Grid over H*streams.
__global__ void q4_rep(const float* __restrict__ x, float* __restrict__ hyper, int H, int streams) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= H * streams) return;
    hyper[t] = x[t % H];
}

// q4_group_norm: grid = groups, blockDim a power of two. dst[g*n + i] = src[g*n + i] * inv_g * (1 + w[g*n + i]), inv_g =
// 1/sqrt(mean of the group's squares + eps). dst may be src.
__global__ void q4_group_norm(const float* __restrict__ src, const float* __restrict__ w, float* dst, int n, double eps) {
    extern __shared__ double q4red[];
    const int g = blockIdx.x, t = threadIdx.x, nt = blockDim.x;
    const float* x = src + (long)g * n;
    double ss = 0.0;
    for (int i = t; i < n; i += nt) ss = __fma_rn((double)x[i], (double)x[i], ss);
    q4red[t] = ss;
    __syncthreads();
    // The tree pairs t with t+o for o = nt/2 .. 1. Down to o = 32 through shared memory; the last five steps inside warp 0 by shuffle,
    // which pairs lane t with lane t+o exactly as the shared-memory steps did, so thread 0 adds the same values in the same order.
    for (int o = nt >> 1; o >= 32; o >>= 1) {
        if (t < o) q4red[t] = __dadd_rn(q4red[t], q4red[t + o]);
        __syncthreads();
    }
    if (t < 32) {
        double v = q4red[t];
        for (int o = (nt >= 64 ? 16 : nt >> 1); o > 0; o >>= 1) v = __dadd_rn(v, __shfl_down_sync(0xffffffffu, v, o));
        if (t == 0) q4red[0] = v;
    }
    __syncthreads();
    // The double divide and square root once, by thread 0 (FP64 is a small fraction of FP32 on consumer cards: every thread taking it
    // was most of this kernel's time). The same expression, so the same bits.
    __shared__ float q4inv;
    if (t == 0) q4inv = (float)(1.0 / sqrt(q4red[0] / n + eps));
    __syncthreads();
    const float inv = q4inv;
    for (int i = t; i < n; i += nt) {
        const long k = (long)g * n + i;
        dst[k] = __fmul_rn(__fmul_rn(src[k], inv), __fadd_rn(1.0f, w[k]));
    }
}

// q4_hc_down_act: down[i] = silu(down[i] * invHC), in place.
__global__ void q4_hc_down_act(float* __restrict__ down, int n, float invHC) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    down[i] = q4_silu(__fmul_rn(down[i], invHC));
}

// q4_hc_mix: mixed[j] = (Σ_s sigmoid(up[s*H + j]) * norm[s*H + j]) * invHC, the streams summed in order.
__global__ void q4_hc_mix(const float* __restrict__ up, const float* __restrict__ norm, float* __restrict__ mixed, int H, int streams,
                          float invHC) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= H) return;
    float m = 0.0f;
    for (int s = 0; s < streams; s++) m = __fadd_rn(m, __fmul_rn(q4_sigmoid(up[s * H + j]), norm[s * H + j]));
    mixed[j] = __fmul_rn(m, invHC);
}

// q4_hc_inject: hyper[s*H + j] += sub[j] * 2*sigmoid(inj[s] * invHC). Grid over H*streams; streams <= Q4_MAX_STREAMS and <= blockDim.
// Each block takes the streams' gates once into shared memory (a double sigmoid each) instead of once per element.
#define Q4_MAX_STREAMS 32
__global__ void q4_hc_inject(float* __restrict__ hyper, const float* __restrict__ sub, const float* __restrict__ inj, int H, int streams,
                             float invHC) {
    __shared__ float gate[Q4_MAX_STREAMS];
    if (threadIdx.x < streams) gate[threadIdx.x] = __fmul_rn(2.0f, q4_sigmoid(__fmul_rn(inj[threadIdx.x], invHC)));
    __syncthreads();
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= H * streams) return;
    const int s = t / H;
    hyper[t] = __fadd_rn(hyper[t], __fmul_rn(sub[t - s * H], gate[s]));
}

// q4_gnorm_sig: delta_gnorm with the sigmoid output gate. One block per value head, blockDim a power of two.
// out = core/rms(core) * normW * sigmoid(z).
__global__ void q4_gnorm_sig(const float* __restrict__ core, const float* __restrict__ z, const float* __restrict__ normW,
                             float* __restrict__ out, int nv, int hv, float eps) {
    extern __shared__ double q4red[];
    const int h = blockIdx.x;
    if (h >= nv) return;
    const int t = threadIdx.x, nt = blockDim.x, base = h * hv;
    double ss = 0.0;
    for (int i = t; i < hv; i += nt) ss = __fma_rn((double)core[base + i], (double)core[base + i], ss);
    q4red[t] = ss;
    __syncthreads();
    for (int o = nt >> 1; o > 0; o >>= 1) {
        if (t < o) q4red[t] = __dadd_rn(q4red[t], q4red[t + o]);
        __syncthreads();
    }
    const float inv = (float)(1.0 / sqrt(q4red[0] / hv + (double)eps));
    for (int i = t; i < hv; i += nt) {
        const float g = __fmul_rn(__fmul_rn(core[base + i], inv), normW[i]);
        out[base + i] = __fmul_rn(g, q4_sigmoid(z[base + i]));
    }
}

// q4_ple_gate: grid = streams, blockDim a power of two. g_s = key_s·query_s/√H (the dot in float, in order per thread, the
// partials summed in a tree), its signed square root with |g| floored at 1e-6 (0 stays 0), then gated[s*H + j] = sigmoid(that) *
// val[j].
__global__ void q4_ple_gate(const float* __restrict__ key, const float* __restrict__ query, const float* __restrict__ val,
                            float* __restrict__ gated, int H, float invSqrtH) {
    extern __shared__ float q4redf[];
    const int s = blockIdx.x, t = threadIdx.x, nt = blockDim.x;
    const float* k = key + (long)s * H;
    const float* q = query + (long)s * H;
    float d = 0.0f;
    for (int j = t; j < H; j += nt) d = __fmaf_rn(k[j], q[j], d);
    q4redf[t] = d;
    __syncthreads();
    for (int o = nt >> 1; o > 0; o >>= 1) {
        if (t < o) q4redf[t] = __fadd_rn(q4redf[t], q4redf[t + o]);
        __syncthreads();
    }
    const float g = __fmul_rn(q4redf[0], invSqrtH);
    float ss = 0.0f;
    if (g != 0.0f) {
        double a = g < 0.0f ? -(double)g : (double)g;
        if (a < 1e-6) a = 1e-6;
        ss = (float)(g < 0.0f ? -sqrt(a) : sqrt(a));
    }
    const float sg = q4_sigmoid(ss);
    for (int j = t; j < H; j += nt) gated[(long)s * H + j] = __fmul_rn(sg, val[j]);
}

// q4_ple_conv: one thread per channel c of n = streams*H. acc = w[c][K-1]*gnorm[c] + Σ_k w[c][k]*ring[(pos-lag_k) % histLen][c] over
// the taps whose lag (K-1-k)*dil the position has reached; hyper[c] += gated[c] + silu(acc); then ring[pos % histLen][c] = gnorm[c].
// The slot written is read only by this thread, before the write.
__global__ void q4_ple_conv(const float* __restrict__ gnorm, const float* __restrict__ gated, const float* __restrict__ convW,
                            float* __restrict__ ring, float* __restrict__ hyper, int n, int K, int dil, int pos) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n) return;
    const int histLen = (K - 1) * dil;
    float acc = __fmul_rn(convW[c * K + K - 1], gnorm[c]);
    for (int k = 0; k < K - 1; k++) {
        const int lag = (K - 1 - k) * dil;
        if (pos >= lag) acc = __fadd_rn(acc, __fmul_rn(convW[c * K + k], ring[(long)((pos - lag) % histLen) * n + c]));
    }
    hyper[c] = __fadd_rn(hyper[c], __fadd_rn(gated[c], q4_silu(acc)));
    if (histLen > 0) ring[(long)(pos % histLen) * n + c] = gnorm[c];
}

// q4_w4_value is weight k of an int4 row held in upW's layout (gemv_w4f32.cu: word k/8; within it, k%8 < 4 is byte k%8's low
// nibble and the rest byte k%8-4's high nibble; a stored nibble is the value + 8), times its group's f16 scale (one per 32):
// WeightMat.Row's float32(nib-8) * scale, the same rounding.
__device__ __forceinline__ float q4_w4_value(const unsigned int* __restrict__ wr, const __half* __restrict__ sr, int k) {
    const unsigned int word = wr[k >> 3];
    const int j = k & 7;
    const int shift = j < 4 ? 8 * j : 8 * (j - 4) + 4;
    return __fmul_rn((float)((int)((word >> shift) & 0xFu) - 8), __half2float(sr[k >> 5]));
}

// q4_dequant_w4: dst[n*K + k] = W[n,k] widened as q4_w4_value widens it, for an int4 W ([N][K/8] words, [N][K/32] f16 scales; K a
// multiple of 32). A thread per weight.
__global__ void q4_dequant_w4(const unsigned int* __restrict__ W, const __half* __restrict__ gs, int N, int K, float* __restrict__ dst) {
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)N * K) return;
    const int n = (int)(i / K), k = (int)(i - (long)n * K);
    dst[i] = q4_w4_value(W + (long)n * (K >> 3), gs + (long)n * (K >> 5), k);
}

} // extern "C"
