// gemv_bf16.cu — 16-bit and f32 weight GEMVs over f32 activations (W16A32), for a decode that keeps a bf16 checkpoint's
// weights as stored and does not round its activations to int8.
//
// Layout: W is [N][K] row-major, bf16 bit patterns for gemv_bf16f32 and f32 for gemv_f32f32; a is f32 [K]. One warp per
// output row, eight rows a 256-thread block. When every row starts 16-byte aligned (K a multiple of 8 for bf16, of 4 for f32)
// and both base pointers are 16-byte aligned, a lane reads 16-byte vectors, lane-strided; otherwise every lane reads single
// elements, lane-strided, so any N and K are served. A bf16 widens to f32 exactly: its bits are the f32's high half.
//
// Every float MAC is an explicit intrinsic (the FMA lint), and the order is fixed: a lane's products as one FMA chain in k
// order over the elements it reads, then the warp's shuffle reduction into lane 0.
//
// Regenerate with:  ./build_ptx.sh gemv_bf16

__device__ __forceinline__ float bf16lo(unsigned int w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf16hi(unsigned int w) { return __uint_as_float(w & 0xffff0000u); }

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = __fadd_rn(v, __shfl_down_sync(0xffffffffu, v, off));
    return v;
}

// bf16f32_row is one warp's dot product of bf16 row wr (K elements) with a; the full sum is in lane 0.
__device__ __forceinline__ float bf16f32_row(const unsigned short* __restrict__ wr, const float* __restrict__ a, int K, bool vec,
                                             int lane) {
    float acc = 0.f;
    if (vec) {
        const uint4* w8 = reinterpret_cast<const uint4*>(wr);
        const float4* a4 = reinterpret_cast<const float4*>(a);
        int K8 = K >> 3;
        for (int i = lane; i < K8; i += 32) {
            uint4 w = w8[i];
            float4 lo = a4[2 * i], hi = a4[2 * i + 1];
            acc = __fmaf_rn(bf16lo(w.x), lo.x, acc);
            acc = __fmaf_rn(bf16hi(w.x), lo.y, acc);
            acc = __fmaf_rn(bf16lo(w.y), lo.z, acc);
            acc = __fmaf_rn(bf16hi(w.y), lo.w, acc);
            acc = __fmaf_rn(bf16lo(w.z), hi.x, acc);
            acc = __fmaf_rn(bf16hi(w.z), hi.y, acc);
            acc = __fmaf_rn(bf16lo(w.w), hi.z, acc);
            acc = __fmaf_rn(bf16hi(w.w), hi.w, acc);
        }
    } else {
        for (int k = lane; k < K; k += 32) acc = __fmaf_rn(bf16lo((unsigned int)wr[k]), a[k], acc);
    }
    return warp_sum(acc);
}

// f32f32_row is bf16f32_row for an f32 row.
__device__ __forceinline__ float f32f32_row(const float* __restrict__ wr, const float* __restrict__ a, int K, bool vec, int lane) {
    float acc = 0.f;
    if (vec) {
        const float4* w4 = reinterpret_cast<const float4*>(wr);
        const float4* a4 = reinterpret_cast<const float4*>(a);
        int K4 = K >> 2;
        for (int i = lane; i < K4; i += 32) {
            float4 w = w4[i], x = a4[i];
            acc = __fmaf_rn(w.x, x.x, acc);
            acc = __fmaf_rn(w.y, x.y, acc);
            acc = __fmaf_rn(w.z, x.z, acc);
            acc = __fmaf_rn(w.w, x.w, acc);
        }
    } else {
        for (int k = lane; k < K; k += 32) acc = __fmaf_rn(wr[k], a[k], acc);
    }
    return warp_sum(acc);
}

extern "C" {

// gemv_bf16f32: dst[n] = sum_k W[n,k] * a[k] + bias[n] (bias may be null) over a bf16 W; accum adds into dst. gemv_w4f32's
// arguments with K in elements and no scales.
__global__ void gemv_bf16f32(const unsigned short* __restrict__ W, const float* __restrict__ a, const float* __restrict__ bias,
                             int N, int K, float* __restrict__ dst, int accum) {
    int n = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    int lane = threadIdx.x & 31;
    if (n >= N) return;
    bool vec = (K & 7) == 0 && (((unsigned long long)W | (unsigned long long)a) & 15ull) == 0;
    float acc = bf16f32_row(W + (long long)n * K, a, K, vec, lane);
    if (lane == 0) {
        float val = __fadd_rn(acc, bias ? bias[n] : 0.f);
        dst[n] = accum ? __fadd_rn(dst[n], val) : val;
    }
}

// gemv_f32f32: gemv_bf16f32 over an f32 W.
__global__ void gemv_f32f32(const float* __restrict__ W, const float* __restrict__ a, const float* __restrict__ bias, int N, int K,
                            float* __restrict__ dst, int accum) {
    int n = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    int lane = threadIdx.x & 31;
    if (n >= N) return;
    bool vec = (K & 3) == 0 && (((unsigned long long)W | (unsigned long long)a) & 15ull) == 0;
    float acc = f32f32_row(W + (long long)n * K, a, K, vec, lane);
    if (lane == 0) {
        float val = __fadd_rn(acc, bias ? bias[n] : 0.f);
        dst[n] = accum ? __fadd_rn(dst[n], val) : val;
    }
}

} // extern "C"
