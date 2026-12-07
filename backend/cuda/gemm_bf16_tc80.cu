// gemm_bf16_tc80.cu — the batched prefill's fast W16A32 projection on sm_80+ tensor cores: dst[M][N] (+)= A[M][K] · W[N][K]ᵀ
// + bias, W bf16, A f32. Each activation is rounded to bf16 (nearest-even) for the MMA and every product accumulates in f32
// (mma.sync m16n8k16 bf16 -> f32), so a row's result differs from the exact rows kernel (gemv_bf16_rows.cu) by the activation
// rounding and the summation order; it does not depend on the other rows of the pass or on M.
//
// A 128-thread block computes a 64x64 tile of dst; each of its four warps a 32x32 quarter (two m16 by four n8 MMA tiles). The
// K loop stages a 64x32 slice of A (rounded to bf16) and of W in shared memory per step, zero-filled past M, N and K, so every
// shape is served. Built at compute_80; the resident loads it only where the device runs it and keeps the exact kernel
// otherwise.
//
// Regenerate with:  ./build_ptx.sh gemm_bf16_tc80

#define TB_M 64
#define TB_N 64
#define TB_K 32
#define TB_LD 40 // TB_K plus 8 halves of padding: rows stay 4-byte aligned and the fragment loads spread over the banks

// bf16_rne is f's bf16 bits, rounded to nearest-even (a NaN keeps a NaN's exponent and stays a NaN or an infinity).
__device__ __forceinline__ unsigned short bf16_rne(float f) {
    unsigned int u = __float_as_uint(f);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (unsigned short)(u >> 16);
}

__device__ __forceinline__ void mma_bf16(float* c, const unsigned int* a, const unsigned int* b) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

extern "C" {

// gemm_bf16f32_tc80: dst[m,n] (+)= sum_k W[n,k] * A[m,k] + bias[n] (bias may be null). Grid: x = ceil(N/64), y = ceil(M/64).
__global__ void __launch_bounds__(128) gemm_bf16f32_tc80(const unsigned short* __restrict__ W, const float* __restrict__ A,
                                                         const float* __restrict__ bias, int N, int K, int M, float* __restrict__ dst,
                                                         int accum) {
    __shared__ __align__(16) unsigned short As[TB_M * TB_LD];
    __shared__ __align__(16) unsigned short Ws[TB_N * TB_LD];
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    int m0 = blockIdx.y * TB_M, n0 = blockIdx.x * TB_N;
    int wm = (warp >> 1) * 32, wn = (warp & 1) * 32;
    float c[2][4][4];
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++)
            #pragma unroll
            for (int e = 0; e < 4; e++) c[i][j][e] = 0.f;
    for (int k0 = 0; k0 < K; k0 += TB_K) {
        // Stage the slice: thread tid takes columns tid&31 of rows tid>>5, +4, +8, ... (a warp reads 32 consecutive k of one row).
        int cc = tid & 31, kk = k0 + cc;
        for (int r = tid >> 5; r < TB_M; r += 4) {
            int m = m0 + r, n = n0 + r;
            float av = (m < M && kk < K) ? A[(long long)m*K + kk] : 0.f;
            As[r*TB_LD + cc] = bf16_rne(av);
            Ws[r*TB_LD + cc] = (n < N && kk < K) ? W[(long long)n*K + kk] : (unsigned short)0;
        }
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < TB_K; ks += 16) {
            unsigned int a[2][4], b[4][2];
            #pragma unroll
            for (int i = 0; i < 2; i++) {
                int row = wm + i*16 + g;
                a[i][0] = *reinterpret_cast<const unsigned int*>(&As[row*TB_LD + ks + 2*t]);
                a[i][1] = *reinterpret_cast<const unsigned int*>(&As[(row + 8)*TB_LD + ks + 2*t]);
                a[i][2] = *reinterpret_cast<const unsigned int*>(&As[row*TB_LD + ks + 2*t + 8]);
                a[i][3] = *reinterpret_cast<const unsigned int*>(&As[(row + 8)*TB_LD + ks + 2*t + 8]);
            }
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                int col = wn + j*8 + g;
                b[j][0] = *reinterpret_cast<const unsigned int*>(&Ws[col*TB_LD + ks + 2*t]);
                b[j][1] = *reinterpret_cast<const unsigned int*>(&Ws[col*TB_LD + ks + 2*t + 8]);
            }
            #pragma unroll
            for (int i = 0; i < 2; i++)
                #pragma unroll
                for (int j = 0; j < 4; j++) mma_bf16(c[i][j], a[i], b[j]);
        }
        __syncthreads();
    }
    // c[i][j]: rows wm+16i+g (e 0,1) and +8 (e 2,3), columns wn+8j+2t and +1.
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            #pragma unroll
            for (int e = 0; e < 4; e++) {
                int m = m0 + wm + i*16 + g + (e >> 1)*8;
                int n = n0 + wn + j*8 + 2*t + (e & 1);
                if (m < M && n < N) {
                    float val = __fadd_rn(c[i][j][e], bias ? bias[n] : 0.f);
                    long long o = (long long)m*N + n;
                    dst[o] = accum ? __fadd_rn(dst[o], val) : val;
                }
            }
        }
    }
}

} // extern "C"
