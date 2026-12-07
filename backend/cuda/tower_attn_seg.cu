// tower_attn_seg.cu — the CUDA towers' segmented attention at head dims 256 and 512 (EmbeddingGemma 2's text tower), a module of its own beside
// tower_base.cu.
//
// Every float multiply and add is an explicit intrinsic (__fmul_rn / __fadd_rn / __fmaf_rn), as in the repo's other kernels (kernel_fma_lint_test.go).
// The PTX must rebuild byte for byte from this file, and NVRTC 12.9.86 is not deterministic for every shape of it: the score loop over d stays rolled
// (an unrolled one, or these kernels inside tower_base.cu, gave a different PTX text from run to run). Check a change with several rebuilds.

#define TA_NEG_INF __int_as_float(0xff800000)

// tower_attn_seg_hd{256,512}: the fused, query-tiled, online-softmax float32 attention at EmbeddingGemma 2's head dims, where tower_attn_hd*'s whole-head Q tile does
// not fit in shared memory. Non-causal, softmax(scale * q k^T) v within each segment: segs is nSeg+1 int32 row offsets (blockIdx.z picks a segment, so one launch
// covers a packed batch and no query sees another segment's keys). q/out are [rows, nH*HD], k/v are [rows, nKV*HD] (grouped-query: query head h reads kv head
// h / (nH/nKV)), all with the heads in place.
//
// One block = one segment x one head x BQ queries (64 at 256, 32 at 512), 256 threads as 16 (ty) x 16 (tx); thread (ty, tx) owns query rows ty + 16 r and, in the
// 32-key score tile, keys tx and tx + 16. Q and K are staged row-major in 32-wide d chunks (Q is re-read from L2 for every key tile: a whole-head Q tile is 64 KB),
// V in 32 KB chunks of keys, and each thread accumulates BQ/16 rows x HD/16 output columns (float4 columns tx*4 + 64 j). The softmax is online in base 2 as in tower_base.cu's
// tower_attn_body, with its `dbg` defects: 1 skips the rescale when the max moves, 2 lets the key mask run one past the segment (the extra key is staged as
// zero), 3 reads each V chunk one key late.
#define TS_NT 256
#define TS_BK 32
#define TS_DC 32
#define TS_QS (TS_DC + 4)

__device__ __forceinline__ float ts_dot4(float4 a, float4 b, float acc)
{
    acc = __fmaf_rn(a.x, b.x, acc);
    acc = __fmaf_rn(a.y, b.y, acc);
    acc = __fmaf_rn(a.z, b.z, acc);
    return __fmaf_rn(a.w, b.w, acc);
}

template <int HD, int BQ>
__device__ __forceinline__ void tower_attn_seg_body(const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v, float* __restrict__ out,
                                                    const int* __restrict__ segs, int nH, int nKV, float sl2, int dbg)
{
    constexpr int RQ = BQ / 16;
    constexpr int NJ = HD / 64;
    constexpr int VK = (8192 / HD) < TS_BK ? 8192 / HD : TS_BK;
    const int STAGE = (BQ + TS_BK) * TS_QS > VK * HD ? (BQ + TS_BK) * TS_QS : VK * HD;
    __shared__ __align__(16) float st[STAGE];
    __shared__ float Ps[TS_BK * (BQ + 1)];   // [key][query]
    float* Qc = st;
    float* Kc = st + BQ * TS_QS;
    float* Vc = st;

    const int seg = blockIdx.z, h = blockIdx.y, q0 = blockIdx.x * BQ;
    const int base = segs[seg], T = segs[seg + 1] - base;
    if (q0 >= T) return;
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const long qstride = (long)nH * HD, kstride = (long)nKV * HD;
    const int g = h / (nH / nKV);
    const float* qh = q + (long)base * qstride + (long)h * HD;
    const float* kh = k + (long)base * kstride + (long)g * HD;
    const float* vh = v + (long)base * kstride + (long)g * HD;
    float* oh = out + (long)base * qstride + (long)h * HD;
    const float4 zero4 = make_float4(0.f, 0.f, 0.f, 0.f);

    float m[RQ], l[RQ], acc[RQ][NJ * 4];
#pragma unroll
    for (int r = 0; r < RQ; ++r) {
        m[r] = TA_NEG_INF;
        l[r] = 0.f;
#pragma unroll
        for (int j = 0; j < NJ * 4; ++j) acc[r][j] = 0.f;
    }
    const int nTiles = (T + TS_BK - 1) / TS_BK;
    const int kvalid = dbg == 2 ? T + 1 : T;
    for (int kt = 0; kt < nTiles; ++kt) {
        const int k0 = kt * TS_BK;
        float s[RQ][2];
#pragma unroll
        for (int r = 0; r < RQ; ++r) { s[r][0] = 0.f; s[r][1] = 0.f; }
        for (int d0 = 0; d0 < HD; d0 += TS_DC) {
            for (int idx = tid; idx < (BQ + TS_BK) * (TS_DC / 4); idx += TS_NT) {   // Q rows, then K rows, 8 float4 each
                const int r = idx / (TS_DC / 4), c = (idx % (TS_DC / 4)) * 4;
                float4 x = zero4;
                if (r < BQ) {
                    if (q0 + r < T) x = *reinterpret_cast<const float4*>(qh + (long)(q0 + r) * qstride + d0 + c);
                } else if (k0 + r - BQ < T) {
                    x = *reinterpret_cast<const float4*>(kh + (long)(k0 + r - BQ) * kstride + d0 + c);
                }
                *reinterpret_cast<float4*>(&st[r * TS_QS + c]) = x;
            }
            __syncthreads();
#pragma unroll 1   // rolled: see the file comment
            for (int dd = 0; dd < TS_DC; dd += 4) {
                const float4 k0v = *reinterpret_cast<const float4*>(&Kc[tx * TS_QS + dd]);
                const float4 k1v = *reinterpret_cast<const float4*>(&Kc[(tx + 16) * TS_QS + dd]);
#pragma unroll
                for (int r = 0; r < RQ; ++r) {
                    const float4 qv = *reinterpret_cast<const float4*>(&Qc[(ty + 16 * r) * TS_QS + dd]);
                    s[r][0] = ts_dot4(qv, k0v, s[r][0]);
                    s[r][1] = ts_dot4(qv, k1v, s[r][1]);
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (int r = 0; r < RQ; ++r) {
            const float a0 = (k0 + tx < kvalid) ? __fmul_rn(s[r][0], sl2) : TA_NEG_INF;
            const float a1 = (k0 + tx + 16 < kvalid) ? __fmul_rn(s[r][1], sl2) : TA_NEG_INF;
            float mt = fmaxf(a0, a1);
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, o));
            const float mn = fmaxf(m[r], mt);
            const float alpha = dbg == 1 ? 1.f : exp2f(m[r] - mn);
            const float p0 = exp2f(a0 - mn), p1 = exp2f(a1 - mn);
            float ps = __fadd_rn(p0, p1);
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) ps = __fadd_rn(ps, __shfl_xor_sync(0xffffffffu, ps, o));
            l[r] = __fmaf_rn(l[r], alpha, ps);
            m[r] = mn;
#pragma unroll
            for (int j = 0; j < NJ * 4; ++j) acc[r][j] = __fmul_rn(acc[r][j], alpha);
            Ps[tx * (BQ + 1) + ty + 16 * r] = p0;
            Ps[(tx + 16) * (BQ + 1) + ty + 16 * r] = p1;
        }
#pragma unroll
        for (int kc = 0; kc < TS_BK; kc += VK) {
            for (int idx = tid; idx < VK * (HD / 4); idx += TS_NT) {   // V keys k0+kc .. +VK -> Vc[key][d]
                const int kk = idx / (HD / 4), c = (idx % (HD / 4)) * 4;
                const int key = k0 + kc + kk + (dbg == 3 ? 1 : 0);
                *reinterpret_cast<float4*>(&Vc[kk * HD + c]) = key < T ? *reinterpret_cast<const float4*>(vh + (long)key * kstride + c) : zero4;
            }
            __syncthreads();
#pragma unroll 2
            for (int kk = 0; kk < VK; ++kk) {
                float p[RQ];
#pragma unroll
                for (int r = 0; r < RQ; ++r) p[r] = Ps[(kc + kk) * (BQ + 1) + ty + 16 * r];
#pragma unroll
                for (int j = 0; j < NJ; ++j) {
                    const float4 vv = *reinterpret_cast<const float4*>(&Vc[kk * HD + j * 64 + tx * 4]);
#pragma unroll
                    for (int r = 0; r < RQ; ++r) {
                        acc[r][j * 4 + 0] = __fmaf_rn(p[r], vv.x, acc[r][j * 4 + 0]);
                        acc[r][j * 4 + 1] = __fmaf_rn(p[r], vv.y, acc[r][j * 4 + 1]);
                        acc[r][j * 4 + 2] = __fmaf_rn(p[r], vv.z, acc[r][j * 4 + 2]);
                        acc[r][j * 4 + 3] = __fmaf_rn(p[r], vv.w, acc[r][j * 4 + 3]);
                    }
                }
            }
            __syncthreads();
        }
    }
#pragma unroll
    for (int r = 0; r < RQ; ++r) {
        const int row = q0 + ty + 16 * r;
        if (row >= T) continue;
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
            float4 o;
            o.x = __fdiv_rn(acc[r][j * 4 + 0], l[r]);
            o.y = __fdiv_rn(acc[r][j * 4 + 1], l[r]);
            o.z = __fdiv_rn(acc[r][j * 4 + 2], l[r]);
            o.w = __fdiv_rn(acc[r][j * 4 + 3], l[r]);
            *reinterpret_cast<float4*>(oh + (long)row * qstride + j * 64 + tx * 4) = o;
        }
    }
}

extern "C" __global__ void __launch_bounds__(TS_NT, 2) tower_attn_seg_hd256(const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
                                                                         float* __restrict__ out, const int* __restrict__ segs, int nH, int nKV, float sl2, int dbg)
{ tower_attn_seg_body<256, 64>(q, k, v, out, segs, nH, nKV, sl2, dbg); }
extern "C" __global__ void __launch_bounds__(TS_NT, 2) tower_attn_seg_hd512(const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
                                                                         float* __restrict__ out, const int* __restrict__ segs, int nH, int nKV, float sl2, int dbg)
{ tower_attn_seg_body<512, 32>(q, k, v, out, segs, nH, nKV, sl2, dbg); }
