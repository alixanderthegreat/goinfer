// gemv_bf16_rows.cu — the batched prefill's exact W16A32 GEMVs: gemv_bf16f32 and gemv_f32f32 (gemv_bf16.cu) over M rows of
// f32 activations, each output bit-identical to the decode kernel's for that row.
//
// One warp per output column n, as decode; a block's eight warps take eight columns, and blockIdx.y a group of up to
// BF16_ROWS rows. The warp walks the weight row exactly as decode does (the same vector or element walk, chosen by the same
// condition, lane-strided in the same order) and applies each weight word to every row of the group, so a row's lane
// accumulator sees decode's products in decode's order; the same shuffle reduction and epilogue follow. The weight row is
// read once per group instead of once per row.
//
// Activations are A[M][K] row-major and outputs dst[M][N] row-major. Every float MAC is an explicit intrinsic (the FMA lint).
//
// Regenerate with:  ./build_ptx.sh gemv_bf16_rows

#define BF16_ROWS 16

__device__ __forceinline__ float bf16lo(unsigned int w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf16hi(unsigned int w) { return __uint_as_float(w & 0xffff0000u); }

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = __fadd_rn(v, __shfl_down_sync(0xffffffffu, v, off));
    return v;
}

// rows_epilogue reduces each row's lane accumulator and writes it as decode's epilogue does.
__device__ __forceinline__ void rows_epilogue(float* acc, int rows, int lane, int n, int N, int m0, const float* __restrict__ bias,
                                              float* __restrict__ dst, int accum) {
    #pragma unroll
    for (int r = 0; r < BF16_ROWS; r++) {
        float s = warp_sum(acc[r]);
        if (lane == 0 && r < rows) {
            float val = __fadd_rn(s, bias ? bias[n] : 0.f);
            long long o = (long long)(m0 + r)*N + n;
            dst[o] = accum ? __fadd_rn(dst[o], val) : val;
        }
    }
}

extern "C" {

// gemv_bf16f32_rows: dst[m,n] (+)= sum_k W[n,k] * A[m,k] + bias[n] over a bf16 W, for m in [0, M).
__global__ void gemv_bf16f32_rows(const unsigned short* __restrict__ W, const float* __restrict__ A, const float* __restrict__ bias,
                                  int N, int K, int M, float* __restrict__ dst, int accum) {
    int n = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    int lane = threadIdx.x & 31;
    if (n >= N) return;
    int m0 = blockIdx.y * BF16_ROWS;
    int rows = min(BF16_ROWS, M - m0);
    float acc[BF16_ROWS];
    #pragma unroll
    for (int r = 0; r < BF16_ROWS; r++) acc[r] = 0.f;
    const unsigned short* wr = W + (long long)n*K;
    const float* a0 = A + (long long)m0*K;
    bool vec = (K & 7) == 0 && (((unsigned long long)W | (unsigned long long)A) & 15ull) == 0;
    if (vec) {
        const uint4* w8 = reinterpret_cast<const uint4*>(wr);
        int K8 = K >> 3;
        for (int i = lane; i < K8; i += 32) {
            uint4 w = w8[i];
            float w0 = bf16lo(w.x), w1 = bf16hi(w.x), w2 = bf16lo(w.y), w3 = bf16hi(w.y);
            float w4 = bf16lo(w.z), w5 = bf16hi(w.z), w6 = bf16lo(w.w), w7 = bf16hi(w.w);
            #pragma unroll
            for (int r = 0; r < BF16_ROWS; r++) {
                if (r < rows) {
                    const float4* a4 = reinterpret_cast<const float4*>(a0 + (long long)r*K);
                    float4 lo = a4[2*i], hi = a4[2*i + 1];
                    float c = acc[r];
                    c = __fmaf_rn(w0, lo.x, c);
                    c = __fmaf_rn(w1, lo.y, c);
                    c = __fmaf_rn(w2, lo.z, c);
                    c = __fmaf_rn(w3, lo.w, c);
                    c = __fmaf_rn(w4, hi.x, c);
                    c = __fmaf_rn(w5, hi.y, c);
                    c = __fmaf_rn(w6, hi.z, c);
                    c = __fmaf_rn(w7, hi.w, c);
                    acc[r] = c;
                }
            }
        }
    } else {
        for (int k = lane; k < K; k += 32) {
            float w = bf16lo((unsigned int)wr[k]);
            #pragma unroll
            for (int r = 0; r < BF16_ROWS; r++) {
                if (r < rows) acc[r] = __fmaf_rn(w, a0[(long long)r*K + k], acc[r]);
            }
        }
    }
    rows_epilogue(acc, rows, lane, n, N, m0, bias, dst, accum);
}

// gemv_f32f32_rows: gemv_bf16f32_rows over an f32 W, gemv_f32f32's walk.
__global__ void gemv_f32f32_rows(const float* __restrict__ W, const float* __restrict__ A, const float* __restrict__ bias, int N, int K,
                                 int M, float* __restrict__ dst, int accum) {
    int n = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    int lane = threadIdx.x & 31;
    if (n >= N) return;
    int m0 = blockIdx.y * BF16_ROWS;
    int rows = min(BF16_ROWS, M - m0);
    float acc[BF16_ROWS];
    #pragma unroll
    for (int r = 0; r < BF16_ROWS; r++) acc[r] = 0.f;
    const float* wr = W + (long long)n*K;
    const float* a0 = A + (long long)m0*K;
    bool vec = (K & 3) == 0 && (((unsigned long long)W | (unsigned long long)A) & 15ull) == 0;
    if (vec) {
        const float4* w4 = reinterpret_cast<const float4*>(wr);
        int K4 = K >> 2;
        for (int i = lane; i < K4; i += 32) {
            float4 w = w4[i];
            #pragma unroll
            for (int r = 0; r < BF16_ROWS; r++) {
                if (r < rows) {
                    float4 x = reinterpret_cast<const float4*>(a0 + (long long)r*K)[i];
                    float c = acc[r];
                    c = __fmaf_rn(w.x, x.x, c);
                    c = __fmaf_rn(w.y, x.y, c);
                    c = __fmaf_rn(w.z, x.z, c);
                    c = __fmaf_rn(w.w, x.w, c);
                    acc[r] = c;
                }
            }
        }
    } else {
        for (int k = lane; k < K; k += 32) {
            float w = wr[k];
            #pragma unroll
            for (int r = 0; r < BF16_ROWS; r++) {
                if (r < rows) acc[r] = __fmaf_rn(w, a0[(long long)r*K + k], acc[r]);
            }
        }
    }
    rows_epilogue(acc, rows, lane, n, N, m0, bias, dst, accum);
}

} // extern "C"
