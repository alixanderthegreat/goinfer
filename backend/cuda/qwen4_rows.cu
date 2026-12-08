// qwen4_rows.cu — the Qwen4-MoE (qwen4_moe) batched prefill's kernels (qwen4_prefill.go): row-batched twins of qwen4.cu's decode
// steps, of the f32 GEMV gemv_f32_f32 (router_f32.cu), and of moe_route and the gated shared_gate_combine (moe.cu). Each output
// element is the value the decode kernel computes for that row, bit for bit: the same operations in the same order, written as
// explicit intrinsics, with only the row offsets new.
//
//   - q4_rep_rows, q4_group_norm_rows, q4_hc_mix_rows, q4_hc_inject_rows, q4_gnorm_sig_rows, q4_ple_gate_rows: qwen4.cu's kernel
//                        for M rows, the row on grid y or in the flat index.
//   - q4_ple_conv_rows:  q4_ple_conv over the rows in order, one thread a channel, so the ring advances as M decode steps advance it
//                        (a row's taps reach at most histLen positions back, the slot it then overwrites).
//   - q4_gemm_f32_rows:  dst[m][n] = W[n]·a[m] for Q4G_TN weight rows x Q4G_TM activation rows a block. Thread t accumulates k = t,
//                        t+256, ... with fused multiply-adds and the 256 partials are summed in gemv_f32_f32's tree, so each value
//                        is gemv_f32_f32's at 256 threads.
//   - q4_sgemm_f32:      the fast class's dst = a·Wᵀ: Q4S_BM activation rows by Q4S_BN weight rows a block, Q4S_BK of K staged a
//                        step, each thread Q4S_TM x Q4S_TN outputs in registers. Each sum runs over k in order, so a value differs
//                        from gemv_f32_f32's only by its summation order.
//   - q4_gather_rows, q4_scatter_rows: the fast class's expert rows, gathered in expert order for the tensor-core GEMMs and their
//                        outputs scattered back to rank-major rows. Copies only.
//   - q4_route_rows:     moe_route for M rows, one thread a row (no group-limited routing).
//   - q4_shared_combine_rows: shared_gate_combine's gated form, dst[m][i] += sigmoid(gl[m]) * shDown[m][i].
//
// Every float multiply-add is an explicit intrinsic (TestKernelFMALint).

#define Q4G_THREADS 256 // q4_gemm_f32_rows' threads: the lanes of gemv_f32_f32's reduction
#define Q4G_TN 4        // weight rows a q4_gemm_f32_rows block
#define Q4G_TM 8        // activation rows a q4_gemm_f32_rows block
#define Q4R_MAX_E 512   // q4_route_rows' expert cap, moe.cu's MOE_MAX_E
#define Q4S_BM 64       // activation rows a q4_sgemm_f32 block
#define Q4S_BN 64       // weight rows a q4_sgemm_f32 block
#define Q4S_BK 16       // K a q4_sgemm_f32 step stages
#define Q4S_THREADS 256 // q4_sgemm_f32's threads: (Q4S_BM/Q4S_TM) x (Q4S_BN/Q4S_TN)
#define Q4S_TM 4        // activation rows a q4_sgemm_f32 thread
#define Q4S_TN 4        // weight rows a q4_sgemm_f32 thread
#define Q4R_NEG_INF __int_as_float(0xff800000)

extern "C" {

__device__ __forceinline__ float q4r_sigmoid(float x) { return (float)(1.0 / (1.0 + exp(-(double)x))); }

__device__ __forceinline__ float q4r_silu(float x) { return __fmul_rn(x, q4r_sigmoid(x)); }

// q4_rep_rows: hyper[m][s*H + j] = x[m][j] for every stream s. Flat over M*streams*H.
__global__ void q4_rep_rows(const float* __restrict__ x, float* __restrict__ hyper, int H, int streams, int M) {
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    const long n = (long)H * streams;
    if (t >= n * M) return;
    const long m = t / n;
    hyper[t] = x[m * H + (t - m * n) % H];
}

// q4_group_norm_rows: q4_group_norm on grid (groups, M), blockDim a power of two. Row m's group g is src[(m*groups + g)*n ..], its
// weight w[g*n ..]. dst may be src.
__global__ void q4_group_norm_rows(const float* __restrict__ src, const float* __restrict__ w, float* dst, int n, double eps) {
    extern __shared__ double q4rred[];
    const int g = blockIdx.x, t = threadIdx.x, nt = blockDim.x;
    const long base = ((long)blockIdx.y * gridDim.x + g) * n;
    const float* x = src + base;
    double ss = 0.0;
    for (int i = t; i < n; i += nt) ss = __fma_rn((double)x[i], (double)x[i], ss);
    q4rred[t] = ss;
    __syncthreads();
    for (int o = nt >> 1; o > 0; o >>= 1) {
        if (t < o) q4rred[t] = __dadd_rn(q4rred[t], q4rred[t + o]);
        __syncthreads();
    }
    const float inv = (float)(1.0 / sqrt(q4rred[0] / n + eps));
    __syncthreads();
    for (int i = t; i < n; i += nt) {
        const long k = (long)g * n + i;
        dst[base + i] = __fmul_rn(__fmul_rn(src[base + i], inv), __fadd_rn(1.0f, w[k]));
    }
}

// q4_hc_mix_rows: q4_hc_mix on grid (ceil(H/blockDim), M): mixed[m][j] = (Σ_s sigmoid(up[m][s*H + j]) * norm[m][s*H + j]) * invHC.
__global__ void q4_hc_mix_rows(const float* __restrict__ up, const float* __restrict__ norm, float* __restrict__ mixed, int H, int streams,
                               float invHC) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= H) return;
    const long rb = (long)blockIdx.y * streams * H;
    float m = 0.0f;
    for (int s = 0; s < streams; s++) m = __fadd_rn(m, __fmul_rn(q4r_sigmoid(up[rb + s * H + j]), norm[rb + s * H + j]));
    mixed[(long)blockIdx.y * H + j] = __fmul_rn(m, invHC);
}

// q4_hc_inject_rows: q4_hc_inject for M rows, flat over M*streams*H: hyper[m][s*H + j] += sub[m][j] * 2*sigmoid(inj[m][s] * invHC).
__global__ void q4_hc_inject_rows(float* __restrict__ hyper, const float* __restrict__ sub, const float* __restrict__ inj, int H, int streams,
                                  float invHC, int M) {
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    const long n = (long)H * streams;
    if (t >= n * M) return;
    const long m = t / n;
    const long r = t - m * n;
    const long s = r / H;
    const float g = __fmul_rn(2.0f, q4r_sigmoid(__fmul_rn(inj[m * streams + s], invHC)));
    hyper[t] = __fadd_rn(hyper[t], __fmul_rn(sub[m * H + r - s * H], g));
}

// q4_gnorm_sig_rows: q4_gnorm_sig on grid (nv, M), blockDim a power of two: row m's heads are core/z/out[m*nv*hv ..].
__global__ void q4_gnorm_sig_rows(const float* __restrict__ core, const float* __restrict__ z, const float* __restrict__ normW,
                                  float* __restrict__ out, int nv, int hv, float eps) {
    extern __shared__ double q4rred[];
    const int h = blockIdx.x;
    if (h >= nv) return;
    const int t = threadIdx.x, nt = blockDim.x;
    const long base = (long)blockIdx.y * nv * hv + (long)h * hv;
    double ss = 0.0;
    for (int i = t; i < hv; i += nt) ss = __fma_rn((double)core[base + i], (double)core[base + i], ss);
    q4rred[t] = ss;
    __syncthreads();
    for (int o = nt >> 1; o > 0; o >>= 1) {
        if (t < o) q4rred[t] = __dadd_rn(q4rred[t], q4rred[t + o]);
        __syncthreads();
    }
    const float inv = (float)(1.0 / sqrt(q4rred[0] / hv + (double)eps));
    for (int i = t; i < hv; i += nt) {
        const float g = __fmul_rn(__fmul_rn(core[base + i], inv), normW[i]);
        out[base + i] = __fmul_rn(g, q4r_sigmoid(z[base + i]));
    }
}

// q4_ple_gate_rows: q4_ple_gate on grid (streams, M), blockDim a power of two. Row m's key and query are [m][streams*H], its value
// [m][H], its gated output [m][streams*H].
__global__ void q4_ple_gate_rows(const float* __restrict__ key, const float* __restrict__ query, const float* __restrict__ val,
                                 float* __restrict__ gated, int H, float invSqrtH) {
    extern __shared__ float q4rredf[];
    const int s = blockIdx.x, t = threadIdx.x, nt = blockDim.x;
    const long rs = ((long)blockIdx.y * gridDim.x + s) * H;
    const float* k = key + rs;
    const float* q = query + rs;
    const float* v = val + (long)blockIdx.y * H;
    float d = 0.0f;
    for (int j = t; j < H; j += nt) d = __fmaf_rn(k[j], q[j], d);
    q4rredf[t] = d;
    __syncthreads();
    for (int o = nt >> 1; o > 0; o >>= 1) {
        if (t < o) q4rredf[t] = __fadd_rn(q4rredf[t], q4rredf[t + o]);
        __syncthreads();
    }
    const float g = __fmul_rn(q4rredf[0], invSqrtH);
    float ss = 0.0f;
    if (g != 0.0f) {
        double a = g < 0.0f ? -(double)g : (double)g;
        if (a < 1e-6) a = 1e-6;
        ss = (float)(g < 0.0f ? -sqrt(a) : sqrt(a));
    }
    const float sg = q4r_sigmoid(ss);
    for (int j = t; j < H; j += nt) gated[rs + j] = __fmul_rn(sg, v[j]);
}

// q4_ple_conv_rows: q4_ple_conv for the rows at startPos.. startPos+M-1, in order, one thread a channel c of n = streams*H. Row m
// reads gnorm, gated and hyper at [m][c].
__global__ void q4_ple_conv_rows(const float* __restrict__ gnorm, const float* __restrict__ gated, const float* __restrict__ convW,
                                 float* __restrict__ ring, float* __restrict__ hyper, int n, int K, int dil, int startPos, int M) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n) return;
    const int histLen = (K - 1) * dil;
    for (int m = 0; m < M; m++) {
        const int pos = startPos + m;
        const long o = (long)m * n + c;
        float acc = __fmul_rn(convW[c * K + K - 1], gnorm[o]);
        for (int k = 0; k < K - 1; k++) {
            const int lag = (K - 1 - k) * dil;
            if (pos >= lag) acc = __fadd_rn(acc, __fmul_rn(convW[c * K + k], ring[(long)((pos - lag) % histLen) * n + c]));
        }
        hyper[o] = __fadd_rn(hyper[o], __fadd_rn(gated[o], q4r_silu(acc)));
        if (histLen > 0) ring[(long)(pos % histLen) * n + c] = gnorm[o];
    }
}

// q4_gemm_f32_rows: grid (ceil(N/Q4G_TN), ceil(M/Q4G_TM)), Q4G_THREADS threads. dst[m*N + n] = Σ_k W[n*K + k] * a[m*K + k] for the
// block's weight rows n and activation rows m, each summed as gemv_f32_f32 sums it at 256 threads.
__global__ void __launch_bounds__(Q4G_THREADS) q4_gemm_f32_rows(const float* __restrict__ W, const float* __restrict__ a, int N, int K, int M,
                                                                float* __restrict__ dst) {
    __shared__ float red[Q4G_TN * Q4G_TM][Q4G_THREADS];
    const int n0 = blockIdx.x * Q4G_TN, m0 = blockIdx.y * Q4G_TM, t = threadIdx.x;
    const float* wr[Q4G_TN];
    const float* ar[Q4G_TM];
#pragma unroll
    for (int i = 0; i < Q4G_TN; i++) wr[i] = W + (long)min(n0 + i, N - 1) * K;
#pragma unroll
    for (int j = 0; j < Q4G_TM; j++) ar[j] = a + (long)min(m0 + j, M - 1) * K;
    float acc[Q4G_TN][Q4G_TM];
#pragma unroll
    for (int i = 0; i < Q4G_TN; i++)
#pragma unroll
        for (int j = 0; j < Q4G_TM; j++) acc[i][j] = 0.0f;
    for (int k = t; k < K; k += Q4G_THREADS) {
        float w[Q4G_TN];
#pragma unroll
        for (int i = 0; i < Q4G_TN; i++) w[i] = wr[i][k];
#pragma unroll
        for (int j = 0; j < Q4G_TM; j++) {
            const float x = ar[j][k];
#pragma unroll
            for (int i = 0; i < Q4G_TN; i++) acc[i][j] = __fmaf_rn(w[i], x, acc[i][j]);
        }
    }
#pragma unroll
    for (int i = 0; i < Q4G_TN; i++)
#pragma unroll
        for (int j = 0; j < Q4G_TM; j++) red[i * Q4G_TM + j][t] = acc[i][j];
    __syncthreads();
    for (int o = Q4G_THREADS >> 1; o > 0; o >>= 1) {
        for (int e = t; e < Q4G_TN * Q4G_TM * o; e += Q4G_THREADS) {
            const int q = e / o, u = e - q * o;
            red[q][u] = __fadd_rn(red[q][u], red[q][u + o]);
        }
        __syncthreads();
    }
    if (t < Q4G_TN * Q4G_TM) {
        const int i = t / Q4G_TM, j = t - i * Q4G_TM;
        if (n0 + i < N && m0 + j < M) dst[(long)(m0 + j) * N + n0 + i] = red[t][0];
    }
}

// q4_sgemm_f32: grid (ceil(N/Q4S_BN), ceil(M/Q4S_BM)), Q4S_THREADS threads. dst[m*N + n] = Σ_k a[m*K + k] * W[n*K + k], each sum one
// chain of fused multiply-adds over k in order. Both operands are K-contiguous rows, staged transposed in shared memory a Q4S_BK slice
// at a time (rows past M or N and k past K read as zero); thread (ty, tx) holds the outputs of rows ty*Q4S_TM.. by weight rows
// tx*Q4S_TN.. of the block.
__global__ void __launch_bounds__(Q4S_THREADS) q4_sgemm_f32(const float* __restrict__ W, const float* __restrict__ a, int N, int K, int M,
                                                            float* __restrict__ dst) {
    __shared__ float sA[Q4S_BK][Q4S_BM + 4];
    __shared__ float sW[Q4S_BK][Q4S_BN + 4];
    const int t = threadIdx.x, tx = t % (Q4S_BN / Q4S_TN), ty = t / (Q4S_BN / Q4S_TN);
    const int n0 = blockIdx.x * Q4S_BN, m0 = blockIdx.y * Q4S_BM;
    // The staging: each thread loads Q4S_BM*Q4S_BK/Q4S_THREADS (4) consecutive k of one row of each operand.
    const int lr = t / (Q4S_BK / 4), lk = (t % (Q4S_BK / 4)) * 4;
    float acc[Q4S_TM][Q4S_TN];
#pragma unroll
    for (int i = 0; i < Q4S_TM; i++)
#pragma unroll
        for (int j = 0; j < Q4S_TN; j++) acc[i][j] = 0.0f;
    const bool aRow = m0 + lr < M, wRow = n0 + lr < N;
    const float* ap = a + (long)min(m0 + lr, M - 1) * K;
    const float* wp = W + (long)min(n0 + lr, N - 1) * K;
    for (int k0 = 0; k0 < K; k0 += Q4S_BK) {
#pragma unroll
        for (int u = 0; u < 4; u++) {
            const int k = k0 + lk + u;
            sA[lk + u][lr] = aRow && k < K ? ap[k] : 0.0f;
            sW[lk + u][lr] = wRow && k < K ? wp[k] : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < Q4S_BK; kk++) {
            float av[Q4S_TM], wv[Q4S_TN];
#pragma unroll
            for (int i = 0; i < Q4S_TM; i++) av[i] = sA[kk][ty * Q4S_TM + i];
#pragma unroll
            for (int j = 0; j < Q4S_TN; j++) wv[j] = sW[kk][tx * Q4S_TN + j];
#pragma unroll
            for (int i = 0; i < Q4S_TM; i++)
#pragma unroll
                for (int j = 0; j < Q4S_TN; j++) acc[i][j] = __fmaf_rn(av[i], wv[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < Q4S_TM; i++) {
        const int m = m0 + ty * Q4S_TM + i;
        if (m >= M) continue;
#pragma unroll
        for (int j = 0; j < Q4S_TN; j++) {
            const int n = n0 + tx * Q4S_TN + j;
            if (n < N) dst[(long)m * N + n] = acc[i][j];
        }
    }
}

// q4_gather_rows: grid P, 256 threads. Pair p's quantized activation row src[idx[p]] (words int32 words) and its scale into row p.
__global__ void q4_gather_rows(const int* __restrict__ src, const float* __restrict__ srcScale, const unsigned int* __restrict__ idx, int words,
                               int* __restrict__ dst, float* __restrict__ dstScale) {
    const int p = blockIdx.x;
    const long r = idx[p];
    for (int w = threadIdx.x; w < words; w += blockDim.x) dst[(long)p * words + w] = src[r * words + w];
    if (threadIdx.x == 0) dstScale[p] = srcScale[r];
}

// q4_scatter_rows: grid (ceil(N/256), P), 256 threads. Row p of src (N floats) into row idx[p] of dst.
__global__ void q4_scatter_rows(const float* __restrict__ src, const unsigned int* __restrict__ idx, int N, float* __restrict__ dst) {
    const int p = blockIdx.y, j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < N) dst[(long)idx[p] * N + j] = src[(long)p * N + j];
}

// q4_route_rows: moe_route for M rows, grid M, thread 0 of each block working: row m's logits are logits[m*nE ..], its expert ids and
// weights outIdx/outWgt[m*k ..]. sigmoid, norm and scale as moe_route takes them; nGroup is 1 (no group-limited routing).
__global__ void q4_route_rows(const float* __restrict__ logitsAll, const float* __restrict__ bias, unsigned int* __restrict__ outIdxAll,
                              float* __restrict__ outWgtAll, int nE, int k, int sigmoid, int norm, float scale) {
    if (threadIdx.x != 0) return;
    const long m = blockIdx.x;
    const float* logits = logitsAll + m * nE;
    unsigned int* outIdx = outIdxAll + m * k;
    float* outWgt = outWgtAll + m * k;
    float score[Q4R_MAX_E];
    float sel[Q4R_MAX_E];
    if (sigmoid) {
        for (int i = 0; i < nE; i++) score[i] = 1.0f / __fadd_rn(1.0f, __expf(-logits[i]));
    } else {
        float mx = logits[0];
        for (int i = 1; i < nE; i++) mx = fmaxf(mx, logits[i]);
        float sum = 0.f;
        for (int i = 0; i < nE; i++) {
            float e = __expf(logits[i] - mx);
            score[i] = e;
            sum = __fadd_rn(sum, e);
        }
        float inv = 1.0f / sum;
        for (int i = 0; i < nE; i++) score[i] = __fmul_rn(score[i], inv);
    }
    for (int i = 0; i < nE; i++) sel[i] = __fadd_rn(score[i], bias[i]);
    float wsum = 0.f;
    for (int j = 0; j < k; j++) {
        int best = 0;
        float bv = Q4R_NEG_INF;
        for (int i = 0; i < nE; i++)
            if (sel[i] > bv) {
                bv = sel[i];
                best = i;
            }
        outIdx[j] = (unsigned int)best;
        outWgt[j] = score[best];
        wsum = __fadd_rn(wsum, score[best]);
        sel[best] = Q4R_NEG_INF;
    }
    if (norm && wsum > 0.f)
        for (int j = 0; j < k; j++) outWgt[j] = outWgt[j] / wsum;
    if (scale != 0.f && scale != 1.f)
        for (int j = 0; j < k; j++) outWgt[j] = __fmul_rn(outWgt[j], scale);
}

// q4_shared_combine_rows: flat over M*H, dst[m][i] += sigmoid(gl[m]) * shDown[m][i], shared_gate_combine's gated arithmetic (the
// gate a correctly rounded reciprocal of 1 + __expf(-gl), the add fused).
__global__ void q4_shared_combine_rows(float* __restrict__ dst, const float* __restrict__ shDown, const float* __restrict__ gl, int H, int M) {
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)H * M) return;
    const float g = 1.0f / __fadd_rn(1.0f, __expf(-gl[i / H]));
    dst[i] = __fmaf_rn(g, shDown[i], dst[i]);
}

} // extern "C"
