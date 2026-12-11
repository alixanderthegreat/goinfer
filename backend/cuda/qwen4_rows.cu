// qwen4_rows.cu — the Qwen4-MoE (qwen4_moe) batched prefill's kernels (qwen4_prefill.go): row-batched twins of qwen4.cu's decode
// steps, of the f32 GEMV gemv_f32_f32 (router_f32.cu), and of moe_route and the gated shared_gate_combine (moe.cu). Each output
// element is the value the decode kernel computes for that row, bit for bit: the same operations in the same order, written as
// explicit intrinsics, with only the row offsets new.
//
//   - q4_group_norm_rows, q4_hc_mix_rows, q4_gnorm_sig_rows, q4_ple_gate_rows: qwen4.cu's kernel for M rows, the row on grid y.
//   - q4_hc_pre_rows:    q4_rep or q4_hc_inject, then q4_group_norm and the inject logits' gemv_f32_f32, for one row a block.
//   - q4_ple_conv_rows:  q4_ple_conv over the rows in order, one thread a channel, so the ring advances as M decode steps advance it
//                        (a row's taps reach at most histLen positions back, the slot it then overwrites).
//   - q4_gemm_f32_rows:  dst[m][n] = W[n]·a[m] for Q4G_TN weight rows x Q4G_TM activation rows a block. Thread t accumulates k = t,
//                        t+256, ... with fused multiply-adds and the 256 partials are summed in gemv_f32_f32's tree, so each value
//                        is gemv_f32_f32's at 256 threads.
//   - q4_sgemm_f32, q4_sgemm_f32_wide: the fast class's dst = a·Wᵀ in 64- and 128-square blocks (q4_sgemm_tile), each thread 16
//                        or 64 outputs in registers. Each sum runs over k in order, so a value differs
//                        from gemv_f32_f32's only by its summation order.
//   - q4_gather_rows:    the fast class's expert rows, gathered in expert order for the grouped tensor-core GEMMs. A copy.
//   - q4_route_rows:     moe_route for M rows, a block a row (no group-limited routing).
//   - q4_moe_fold_rows:  moe_fold_wacc's rank-order fold of the routed experts, then shared_gate_combine's gated form,
//                        dst[m][i] += sigmoid(gl[m]) * shDown[m][i], in one pass.
//
// Every float multiply-add is an explicit intrinsic (TestKernelFMALint).

#define Q4G_THREADS 256 // q4_gemm_f32_rows' threads: the lanes of gemv_f32_f32's reduction
#define Q4G_TN 4        // weight rows a q4_gemm_f32_rows block
#define Q4G_TM 8        // activation rows a q4_gemm_f32_rows block
#define Q4R_MAX_E 512   // q4_route_rows' expert cap, moe.cu's MOE_MAX_E
#define Q4S_BM 64       // activation rows a q4_sgemm_f32 block
#define Q4S_BN 64       // weight rows a q4_sgemm_f32 block
#define Q4S_BK 16       // K a q4_sgemm_f32 step stages
#define Q4S_THREADS 256 // q4_sgemm_f32's and q4_sgemm_f32_wide's threads, 16 x 16
#define Q4S_WIDE 128    // activation rows and weight rows a q4_sgemm_f32_wide block
#define Q4S_WIDE_BK 8   // K a q4_sgemm_f32_wide step stages
#define Q4P_THREADS 256 // q4_hc_pre_rows' threads: the lanes of q4_group_norm's and gemv_f32_f32's reductions
#define Q4P_MAX_S 4     // q4_hc_pre_rows' most streams
#define Q4R_NEG_INF __int_as_float(0xff800000)

extern "C" {

__device__ __forceinline__ float q4r_sigmoid(float x) { return (float)(1.0 / (1.0 + exp(-(double)x))); }

// The double-float arithmetic of q4r_sigmoid_fast: a value is hi + lo, |lo| at most half an ulp of hi.
__device__ __forceinline__ void q4d_two_sum(float a, float b, float& s, float& e) {
    s = __fadd_rn(a, b);
    const float bb = __fsub_rn(s, a);
    e = __fadd_rn(__fsub_rn(a, __fsub_rn(s, bb)), __fsub_rn(b, bb));
}

__device__ __forceinline__ void q4d_fast_two_sum(float a, float b, float& s, float& e) {
    s = __fadd_rn(a, b);
    e = __fsub_rn(b, __fsub_rn(s, a));
}

__device__ __forceinline__ void q4d_add(float ah, float al, float bh, float bl, float& h, float& l) {
    float s, e;
    q4d_two_sum(ah, bh, s, e);
    q4d_fast_two_sum(s, __fadd_rn(e, __fadd_rn(al, bl)), h, l);
}

__device__ __forceinline__ void q4d_mul(float ah, float al, float bh, float bl, float& h, float& l) {
    const float p = __fmul_rn(ah, bh);
    float e = __fmaf_rn(ah, bh, -p);
    e = __fmaf_rn(ah, bl, e);
    e = __fmaf_rn(al, bh, e);
    q4d_fast_two_sum(p, e, h, l);
}

// q4r_sigmoid_fast is q4r_sigmoid bit for bit, mostly without double arithmetic: e^-x in double-float (2^k times a degree-12 Taylor
// polynomial of r = -x - k*ln2, ln2 in three parts so k*ln2's first two are exact), 1 + e^-x, and its reciprocal by one Newton step,
// carry the value to well within Q4F_MARGIN of q4r_sigmoid's double; when that interval rounds to one float, it is the result. Near
// a rounding boundary, past |x| = 40 on the negative side, and for NaN, the double is computed (q4r_sigmoid); past 40 on the positive
// side 1 + e^-x is 1 in double, so the result is 1. TestQwen4Rows_sigmoidFastExact checks every float.
#define Q4F_MARGIN __int_as_float(0x2d800000) // 2^-36
// q4r_sigmoid_try is q4r_sigmoid_fast's double-float path: the result, with ok false where q4r_sigmoid must decide it.
__device__ __forceinline__ float q4r_sigmoid_try(float x, bool& ok) {
    ok = true;
    if (x > 40.0f) return 1.0f;
    ok = false;
    if (!(x >= -40.0f)) return 0.0f;
    const float z = -x;
    const float k = rintf(__fmul_rn(z, __int_as_float(0x3fb8aa3b))); // log2(e)
    float rh, rl;
    q4d_two_sum(z, __fmul_rn(-k, __int_as_float(0x3f317200)), rh, rl);
    q4d_add(rh, rl, __fmul_rn(-k, __int_as_float(0x35bfbe00)), 0.0f, rh, rl);
    q4d_add(rh, rl, __fmul_rn(-k, __int_as_float(0x2d8e7bcd)), 0.0f, rh, rl);
    // 1/d! for d = 12 down to 0, each as hi and lo.
    const unsigned int c[13][2] = {{0x310f76c7u, 0x24ff8d89u}, {0x32d7322bu, 0x25fea89cu}, {0x3493f27eu, 0xa808760au},
                                   {0x3638ef1du, 0x292ad8e6u}, {0x37d00d01u, 0xaabfcbfdu}, {0x39500d01u, 0xac3fcbfdu},
                                   {0x3ab60b61u, 0xae13e93fu}, {0x3c088889u, 0xafeeeeefu}, {0x3d2aaaabu, 0xb0aaaaabu},
                                   {0x3e2aaaabu, 0xb1aaaaabu}, {0x3f000000u, 0u},          {0x3f800000u, 0u},
                                   {0x3f800000u, 0u}};
    float qh = __int_as_float(c[0][0]), ql = __int_as_float(c[0][1]);
#pragma unroll
    for (int d = 1; d < 13; d++) {
        q4d_mul(qh, ql, rh, rl, qh, ql);
        q4d_add(qh, ql, __int_as_float(c[d][0]), __int_as_float(c[d][1]), qh, ql);
    }
    const float scale = __int_as_float((127 + (int)k) << 23);
    float sh, sl;
    q4d_add(1.0f, 0.0f, __fmul_rn(qh, scale), __fmul_rn(ql, scale), sh, sl);
    const float y0 = __frcp_rn(sh);
    const float res = __fmaf_rn(-sl, y0, __fmaf_rn(-sh, y0, 1.0f));
    float yh, yl;
    q4d_fast_two_sum(y0, __fmul_rn(y0, res), yh, yl);
    // Half the smaller gap to yh's neighbours: the gap below, which is the smaller one when yh is a power of two.
    const float half = __fmul_rn(0.5f, __fsub_rn(yh, __int_as_float(__float_as_int(yh) - 1)));
    ok = __fadd_rn(fabsf(yl), __fmul_rn(yh, Q4F_MARGIN)) < half;
    return yh;
}

__device__ __forceinline__ float q4r_sigmoid_fast(float x) {
    bool ok;
    const float y = q4r_sigmoid_try(x, ok);
    return ok ? y : q4r_sigmoid(x);
}

__device__ __forceinline__ float q4r_silu(float x) { return __fmul_rn(x, q4r_sigmoid_fast(x)); }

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

// q4_hc_pre_rows: grid M, Q4P_THREADS threads, a block per row: what precedes a hyper-connection mixer's low-rank mix, each value the
// one the unfused kernels give it. Row m's streams hyper[m][streams*H] are first set or updated:
//   - rep non-null: hyper[m][s*H + j] = rep[m][j] (q4_rep_rows);
//   - sub non-null: hyper[m][s*H + j] += sub[m][j] * 2*sigmoid(inj[m][s] * invHC) (q4_hc_inject_rows, the gate taken once a stream).
// Then, with normW non-null, each stream's norm into norm (q4_group_norm_rows at 256 lanes), and with injW non-null the inject logits
// of the normed streams into injOut[m][streams] (q4_gemm_f32_rows: thread t sums k = t, t+256, ... and the 256 partials go through
// gemv_f32_f32's tree). inj is read before injOut is written, so they may be the same buffer. streams <= Q4P_MAX_S.
__global__ void __launch_bounds__(Q4P_THREADS) q4_hc_pre_rows(float* __restrict__ hyper, const float* __restrict__ rep, const float* __restrict__ sub,
                                                             const float* inj, const float* __restrict__ normW, const float* __restrict__ injW,
                                                             float* __restrict__ norm, float* injOut, int H, int streams, float invHC, double eps) {
    __shared__ float gate[Q4P_MAX_S];
    __shared__ double red[Q4P_MAX_S][Q4P_THREADS];
    __shared__ float redf[Q4P_MAX_S][Q4P_THREADS];
    const int t = threadIdx.x;
    const long m = blockIdx.x, n = (long)streams * H;
    float* hy = hyper + m * n;
    if (rep != nullptr) {
        for (long k = t; k < n; k += Q4P_THREADS) hy[k] = rep[m * H + k % H];
        __syncthreads();
    } else if (sub != nullptr) {
        if (t < streams) gate[t] = __fmul_rn(2.0f, q4r_sigmoid_fast(__fmul_rn(inj[m * streams + t], invHC)));
        __syncthreads();
        const float* sb = sub + m * H;
        for (long k = t; k < n; k += Q4P_THREADS) {
            const long s = k / H;
            hy[k] = __fadd_rn(hy[k], __fmul_rn(sb[k - s * H], gate[s]));
        }
        __syncthreads();
    }
    if (normW == nullptr) return;
#pragma unroll
    for (int s = 0; s < Q4P_MAX_S; s++) {
        double ss = 0.0;
        if (s < streams)
            for (int i = t; i < H; i += Q4P_THREADS) ss = __fma_rn((double)hy[(long)s * H + i], (double)hy[(long)s * H + i], ss);
        red[s][t] = ss;
    }
    __syncthreads();
    for (int o = Q4P_THREADS >> 1; o > 0; o >>= 1) {
        if (t < o)
#pragma unroll
            for (int s = 0; s < Q4P_MAX_S; s++) red[s][t] = __dadd_rn(red[s][t], red[s][t + o]);
        __syncthreads();
    }
    float inv[Q4P_MAX_S];
#pragma unroll
    for (int s = 0; s < Q4P_MAX_S; s++) inv[s] = (float)(1.0 / sqrt(red[s][0] / H + eps));
    float acc[Q4P_MAX_S];
#pragma unroll
    for (int q = 0; q < Q4P_MAX_S; q++) acc[q] = 0.0f;
    float* nr = norm + m * n;
#pragma unroll
    for (int s = 0; s < Q4P_MAX_S; s++) {
        if (s >= streams) break;
        // k runs over stream s's slice in the order thread t meets it in k = t, t+256, ... over the whole row.
        const long k0 = (long)s * H, k1 = k0 + H;
        for (long k = k0 + ((t - k0) % Q4P_THREADS + Q4P_THREADS) % Q4P_THREADS; k < k1; k += Q4P_THREADS) {
            const float v = __fmul_rn(__fmul_rn(hy[k], inv[s]), __fadd_rn(1.0f, normW[k]));
            nr[k] = v;
            if (injW != nullptr)
#pragma unroll
                for (int q = 0; q < Q4P_MAX_S; q++)
                    if (q < streams) acc[q] = __fmaf_rn(injW[q * n + k], v, acc[q]);
        }
    }
    if (injW == nullptr) return;
#pragma unroll
    for (int q = 0; q < Q4P_MAX_S; q++) redf[q][t] = acc[q];
    __syncthreads();
    for (int o = Q4P_THREADS >> 1; o > 0; o >>= 1) {
        if (t < o)
#pragma unroll
            for (int q = 0; q < Q4P_MAX_S; q++) redf[q][t] = __fadd_rn(redf[q][t], redf[q][t + o]);
        __syncthreads();
    }
    if (t < streams) injOut[m * streams + t] = redf[t][0];
}

// q4_hc_mix_rows: q4_hc_mix on grid (ceil(H/blockDim), M): mixed[m][j] = (Σ_s sigmoid(up[m][s*H + j]) * norm[m][s*H + j]) * invHC.
__global__ void q4_hc_mix_rows(const float* __restrict__ up, const float* __restrict__ norm, float* __restrict__ mixed, int H, int streams,
                               float invHC) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= H) return;
    const long rb = (long)blockIdx.y * streams * H;
    float m = 0.0f;
    for (int s = 0; s < streams; s++) m = __fadd_rn(m, __fmul_rn(q4r_sigmoid_fast(up[rb + s * H + j]), norm[rb + s * H + j]));
    mixed[(long)blockIdx.y * H + j] = __fmul_rn(m, invHC);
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
        out[base + i] = __fmul_rn(g, q4r_sigmoid_fast(z[base + i]));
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
    const float sg = q4r_sigmoid_fast(ss);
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

// q4_ple_conv_rows_spec: q4_ple_conv_rows in a speculative verify (recurrent_spec.go, goinfer #158). It reads the ring for positions
// before startPos and the pass's own earlier rows from gnorm (what q4_ple_conv_rows would have stored in the ring, the same bits), and
// never writes the ring: the rows the loop keeps are written at the fold (qwen4FoldRing), so a rejected row cannot overwrite a position
// the next pass reads.
__global__ void q4_ple_conv_rows_spec(const float* __restrict__ gnorm, const float* __restrict__ gated, const float* __restrict__ convW,
                                      const float* __restrict__ ring, float* __restrict__ hyper, int n, int K, int dil, int startPos, int M) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n) return;
    const int histLen = (K - 1) * dil;
    for (int m = 0; m < M; m++) {
        const int pos = startPos + m;
        const long o = (long)m * n + c;
        float acc = __fmul_rn(convW[c * K + K - 1], gnorm[o]);
        for (int k = 0; k < K - 1; k++) {
            const int lag = (K - 1 - k) * dil;
            if (pos >= lag) {
                const int src = pos - lag;
                const float h = src >= startPos ? gnorm[(long)(src - startPos) * n + c] : ring[(long)(src % histLen) * n + c];
                acc = __fadd_rn(acc, __fmul_rn(convW[c * K + k], h));
            }
        }
        hyper[o] = __fadd_rn(hyper[o], __fadd_rn(gated[o], q4r_silu(acc)));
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

} // extern "C"

// q4_sgemm_tile: the block of q4_sgemm_f32 and q4_sgemm_f32_wide at activation rows blockIdx.y*BM.. by weight rows blockIdx.x*BN..,
// Q4S_THREADS threads on a 16 x 16 grid. dst[m*N + n] = Σ_k a[m*K + k] * W[n*K + k], each sum one chain of fused multiply-adds over k in
// order from zero. Both operands are K-contiguous rows, staged transposed in shared memory BK of k at a time, double-buffered, the next
// slice loaded into registers while the current one is multiplied (rows past M or N and k past K read as zero, which adds nothing).
// Thread (ty, tx) holds rows q*64 + ty*4 + i and weight rows p*64 + tx*4 + j, so its shared reads are 16-byte vectors that 8
// neighbouring lanes take from consecutive banks.
template <int BM, int BN, int BK>
__device__ __forceinline__ void q4_sgemm_tile(const float* __restrict__ W, const float* __restrict__ a, int N, int K, int M,
                                              float* __restrict__ dst) {
    constexpr int TM = BM / 16, TN = BN / 16, KQ = BK / 4;
    static_assert(BM * BK == 4 * Q4S_THREADS && BN * BK == 4 * Q4S_THREADS, "one 4-wide k chunk of each operand a thread a slice");
    __shared__ __align__(16) float sA[2][BK][BM + 4];
    __shared__ __align__(16) float sW[2][BK][BN + 4];
    const int t = threadIdx.x, tx = t % 16, ty = t / 16;
    const int n0 = blockIdx.x * BN, m0 = blockIdx.y * BM;
    const int lr = t / KQ, lk = (t % KQ) * 4;
    const bool aRow = m0 + lr < M, wRow = n0 + lr < N;
    const float* ap = a + (long)min(m0 + lr, M - 1) * K;
    const float* wp = W + (long)min(n0 + lr, N - 1) * K;
    const bool vec = (K & 3) == 0 && (((unsigned long long)a | (unsigned long long)W) & 15) == 0;
    float ra[4], rw[4];
    auto load = [&](int k0) {
        const int k = k0 + lk;
        if (vec && k + 3 < K) {
            const float4 va = aRow ? *reinterpret_cast<const float4*>(ap + k) : make_float4(0.f, 0.f, 0.f, 0.f);
            const float4 vw = wRow ? *reinterpret_cast<const float4*>(wp + k) : make_float4(0.f, 0.f, 0.f, 0.f);
            ra[0] = va.x, ra[1] = va.y, ra[2] = va.z, ra[3] = va.w;
            rw[0] = vw.x, rw[1] = vw.y, rw[2] = vw.z, rw[3] = vw.w;
        } else {
#pragma unroll
            for (int u = 0; u < 4; u++) {
                ra[u] = aRow && k + u < K ? ap[k + u] : 0.0f;
                rw[u] = wRow && k + u < K ? wp[k + u] : 0.0f;
            }
        }
    };
    auto store = [&](int b) {
#pragma unroll
        for (int u = 0; u < 4; u++) {
            sA[b][lk + u][lr] = ra[u];
            sW[b][lk + u][lr] = rw[u];
        }
    };
    float acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; i++)
#pragma unroll
        for (int j = 0; j < TN; j++) acc[i][j] = 0.0f;
    load(0);
    store(0);
    __syncthreads();
    int cur = 0;
    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = k0 + BK < K;
        if (more) load(k0 + BK);
#pragma unroll
        for (int kk = 0; kk < BK; kk++) {
            float av[TM], wv[TN];
#pragma unroll
            for (int q = 0; q < TM / 4; q++) {
                const float4 v = *reinterpret_cast<const float4*>(&sA[cur][kk][q * 64 + ty * 4]);
                av[q * 4] = v.x, av[q * 4 + 1] = v.y, av[q * 4 + 2] = v.z, av[q * 4 + 3] = v.w;
            }
#pragma unroll
            for (int q = 0; q < TN / 4; q++) {
                const float4 v = *reinterpret_cast<const float4*>(&sW[cur][kk][q * 64 + tx * 4]);
                wv[q * 4] = v.x, wv[q * 4 + 1] = v.y, wv[q * 4 + 2] = v.z, wv[q * 4 + 3] = v.w;
            }
#pragma unroll
            for (int i = 0; i < TM; i++)
#pragma unroll
                for (int j = 0; j < TN; j++) acc[i][j] = __fmaf_rn(av[i], wv[j], acc[i][j]);
        }
        if (more) store(cur ^ 1);
        __syncthreads();
        cur ^= 1;
    }
#pragma unroll
    for (int i = 0; i < TM; i++) {
        const int m = m0 + (i / 4) * 64 + ty * 4 + i % 4;
        if (m >= M) continue;
#pragma unroll
        for (int q = 0; q < TN / 4; q++) {
            const int n = n0 + q * 64 + tx * 4;
            float* d = dst + (long)m * N + n;
            if ((N & 3) == 0 && n + 3 < N && (((unsigned long long)dst) & 15) == 0) {
                *reinterpret_cast<float4*>(d) = make_float4(acc[i][q * 4], acc[i][q * 4 + 1], acc[i][q * 4 + 2], acc[i][q * 4 + 3]);
            } else {
#pragma unroll
                for (int j = 0; j < 4; j++)
                    if (n + j < N) d[j] = acc[i][q * 4 + j];
            }
        }
    }
}

extern "C" {

// q4_sgemm_f32: grid (ceil(N/Q4S_BN), ceil(M/Q4S_BM)), Q4S_THREADS threads, q4_sgemm_tile at Q4S_BM x Q4S_BN.
__global__ void __launch_bounds__(Q4S_THREADS) q4_sgemm_f32(const float* __restrict__ W, const float* __restrict__ a, int N, int K, int M,
                                                            float* __restrict__ dst) {
    q4_sgemm_tile<Q4S_BM, Q4S_BN, Q4S_BK>(W, a, N, K, M, dst);
}

// q4_sgemm_f32_wide: grid (ceil(N/Q4S_WIDE), ceil(M/Q4S_WIDE)), Q4S_THREADS threads, q4_sgemm_tile at Q4S_WIDE square, for GEMMs with
// enough such blocks to fill the device. Each value is q4_sgemm_f32's.
__global__ void __launch_bounds__(Q4S_THREADS) q4_sgemm_f32_wide(const float* __restrict__ W, const float* __restrict__ a, int N, int K,
                                                                 int M, float* __restrict__ dst) {
    q4_sgemm_tile<Q4S_WIDE, Q4S_WIDE, Q4S_WIDE_BK>(W, a, N, K, M, dst);
}

// q4_gather_rows: grid P, 256 threads. Pair p's quantized activation row src[idx[p]] (words int32 words) and its scale into row p.
__global__ void q4_gather_rows(const int* __restrict__ src, const float* __restrict__ srcScale, const unsigned int* __restrict__ idx, int words,
                               int* __restrict__ dst, float* __restrict__ dstScale) {
    const int p = blockIdx.x;
    const long r = idx[p];
    for (int w = threadIdx.x; w < words; w += blockDim.x) dst[(long)p * words + w] = src[r * words + w];
    if (threadIdx.x == 0) dstScale[p] = srcScale[r];
}

// The (value, index) and max folds of q4_route_rows' reductions over a warp's first width lanes, into lane 0. A pick keeps the
// larger value, ties to the lower index, which is the serial scan's first index of its largest value.
__device__ __forceinline__ void q4r_pick(float v, int i, float& bv, int& bi) {
    if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
}

__device__ __forceinline__ void q4r_warp_pick(float& bv, int& bi, int lane, int width) {
    const unsigned mask = width == 32 ? 0xffffffffu : (1u << width) - 1u;
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(mask, bv, off);
        const int oi = __shfl_down_sync(mask, bi, off);
        if (lane + off < width) q4r_pick(ov, oi, bv, bi);
    }
}

__device__ __forceinline__ float q4r_warp_max(float v, int lane, int width) {
    const unsigned mask = width == 32 ? 0xffffffffu : (1u << width) - 1u;
    for (int off = 16; off > 0; off >>= 1) {
        const float o = __shfl_down_sync(mask, v, off);
        if (lane + off < width) v = fmaxf(v, o);
    }
    return v;
}

// q4_route_rows: moe_route for M rows, grid M, a block of any size up to 1024 threads a row: row m's logits are logits[m*nE ..], its
// expert ids and weights outIdx/outWgt[m*k ..]. sigmoid, norm and scale as moe_route takes them; nGroup is 1 (no group-limited
// routing). The block works as moe_route's does: what is exact in any order (each score and sel, the softmax max, each round's
// argmax) runs across the threads; the softmax sum and the weights' sum, norm and scale stay on thread 0 in index order, so the
// result does not depend on the block size. The scratch is shared memory.
__global__ void q4_route_rows(const float* __restrict__ logitsAll, const float* __restrict__ bias, unsigned int* __restrict__ outIdxAll,
                              float* __restrict__ outWgtAll, int nE, int k, int sigmoid, int norm, float scale) {
    __shared__ float score[Q4R_MAX_E];
    __shared__ float sel[Q4R_MAX_E];
    __shared__ float redV[32]; // one partial a warp
    __shared__ int redI[32];
    __shared__ float inv;
    const long m = blockIdx.x;
    const float* logits = logitsAll + m * nE;
    unsigned int* outIdx = outIdxAll + m * k;
    float* outWgt = outWgtAll + m * k;
    const int t = threadIdx.x, nt = blockDim.x;
    const int lane = t & 31, warp = t >> 5, nWarps = (nt + 31) >> 5;
    const int width = min(32, nt - (warp << 5)); // the last warp of a block that is not a multiple of 32 is partial

    if (sigmoid) {
        for (int i = t; i < nE; i += nt) score[i] = 1.0f / __fadd_rn(1.0f, __expf(-logits[i]));
    } else {
        float mx = logits[0];
        for (int i = t; i < nE; i += nt) mx = fmaxf(mx, logits[i]);
        mx = q4r_warp_max(mx, lane, width);
        if (lane == 0) redV[warp] = mx;
        __syncthreads();
        if (warp == 0) {
            mx = lane < nWarps ? redV[lane] : logits[0];
            mx = q4r_warp_max(mx, lane, width);
            if (lane == 0) redV[0] = mx;
        }
        __syncthreads();
        mx = redV[0];
        for (int i = t; i < nE; i += nt) score[i] = __expf(logits[i] - mx);
        __syncthreads();
        if (t == 0) {
            float sum = 0.f;
            for (int i = 0; i < nE; i++) sum = __fadd_rn(sum, score[i]);
            inv = 1.0f / sum;
        }
        __syncthreads();
        for (int i = t; i < nE; i += nt) score[i] = __fmul_rn(score[i], inv);
    }
    for (int i = t; i < nE; i += nt) sel[i] = __fadd_rn(score[i], bias[i]);
    __syncthreads();

    // Each round: a thread keeps the first index of its largest sel, then the block keeps the largest, ties to the lowest index; an
    // empty pick (every sel -inf or NaN) is index 0, as the serial scan's. (-inf, Q4R_MAX_E) is the neutral pair.
    float wsum = 0.f;
    for (int j = 0; j < k; j++) {
        float bv = Q4R_NEG_INF;
        int bi = Q4R_MAX_E;
        for (int i = t; i < nE; i += nt)
            if (sel[i] > bv) {
                bv = sel[i];
                bi = i;
            }
        q4r_warp_pick(bv, bi, lane, width);
        if (lane == 0) {
            redV[warp] = bv;
            redI[warp] = bi;
        }
        __syncthreads();
        if (warp == 0) {
            bv = lane < nWarps ? redV[lane] : Q4R_NEG_INF;
            bi = lane < nWarps ? redI[lane] : Q4R_MAX_E;
            q4r_warp_pick(bv, bi, lane, width);
            if (t == 0) {
                const int best = bi == Q4R_MAX_E ? 0 : bi;
                outIdx[j] = (unsigned int)best;
                outWgt[j] = score[best];
                wsum = __fadd_rn(wsum, score[best]);
                sel[best] = Q4R_NEG_INF;
            }
        }
        __syncthreads();
    }
    if (t == 0) {
        if (norm && wsum > 0.f)
            for (int j = 0; j < k; j++) outWgt[j] = outWgt[j] / wsum;
        if (scale != 0.f && scale != 1.f)
            for (int j = 0; j < k; j++) outWgt[j] = __fmul_rn(outWgt[j], scale);
    }
}

// q4_moe_fold_rows: flat over M*H, dst[m][i] = the routed experts' outputs val[j][m][i] (rank-major, [topK][M][H]) folded in rank order
// by fused multiply-adds from zero with weights wgt[m][j] (moe_fold_wacc's launches, one per rank, on a zeroed dst), then, with shDown
// non-null, the gated shared expert added as q4_shared_combine_rows adds it.
__global__ void q4_moe_fold_rows(float* __restrict__ dst, const float* __restrict__ val, const float* __restrict__ wgt,
                                 const float* __restrict__ shDown, const float* __restrict__ gl, int topK, int H, int M) {
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    const long MH = (long)H * M;
    if (i >= MH) return;
    const long m = i / H;
    float x = 0.0f;
    for (int j = 0; j < topK; j++) x = __fmaf_rn(val[j * MH + i], wgt[m * topK + j], x);
    if (shDown != nullptr) {
        const float g = 1.0f / __fadd_rn(1.0f, __expf(-gl[m]));
        x = __fmaf_rn(g, shDown[i], x);
    }
    dst[i] = x;
}

// q4_sigmoid_census: for the float bit patterns lo + i, i < n, grid-stride, counts in bad[0] those whose q4r_sigmoid_fast differs from
// q4r_sigmoid in any bit and keeps the largest such pattern in bad[1]; bad[2] counts the patterns in [-1, 1] the double-float path
// leaves to the double. TestQwen4Rows_sigmoidFastExact runs it over every float.
__global__ void q4_sigmoid_census(unsigned int lo, unsigned int n, unsigned int* bad) {
    for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const float x = __uint_as_float(lo + i);
        if (__float_as_uint(q4r_sigmoid_fast(x)) != __float_as_uint(q4r_sigmoid(x))) {
            atomicAdd(bad, 1u);
            atomicMax(bad + 1, lo + i);
        }
        bool ok;
        q4r_sigmoid_try(x, ok);
        if (!ok && fabsf(x) <= 1.0f) atomicAdd(bad + 2, 1u);
    }
}

} // extern "C"
