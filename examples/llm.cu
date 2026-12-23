// Standalone FP32 inference kernels. Launch with a 1D grid and block.
// Each output has separate storage. For RoPE, n counts pairs and the caller
// supplies the sine and cosine of each pair's position and frequency.
#ifdef __CUDACC__
#include <cuda_runtime.h>
#else
#include <cmath>
#define __global__
#define __device__
#define __forceinline__ inline
struct Dim { unsigned x; };
static Dim blockIdx, threadIdx, blockDim, gridDim;
#endif

__device__ __forceinline__ float sigmoid_value(float x) {
    // The negative exponent avoids overflow for large negative inputs.
    float t = expf(-fabsf(x));
    return (x < 0.f ? t : 1.f) / (1.f + t);
}

extern "C" __global__ void silu_product(const float* gate, const float* up, float* out, long long n) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = (gate[i] * sigmoid_value(gate[i])) * up[i];
}

// Two independent rows of the same tile per thread, with coalesced accesses.
// Use ceil(n / (2 * threads)) blocks instead of ceil(n / threads).
extern "C" __global__ void silu_product_pair(const float* gate, const float* up, float* out, long long n) {
    const long long i = (long long)blockIdx.x * (2 * blockDim.x) + threadIdx.x;
    const long long j = i + blockDim.x;
    if (i >= n) return;
    const float a = gate[i], b = j < n ? gate[j] : 0.f;
    const float x = up[i], y = j < n ? up[j] : 0.f;
    out[i] = (a * sigmoid_value(a)) * x;
    if (j < n) out[j] = (b * sigmoid_value(b)) * y;
}

extern "C" __global__ void rope_pairs(const float* x, const float* cosine, const float* sine,
                                       float* out, long long n) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float a = x[2*i], b = x[2*i+1];
    out[2*i]   = fmaf(a, cosine[i], -b*sine[i]);
    out[2*i+1] = fmaf(b, cosine[i],  a*sine[i]);
}

// One over sqrt(mean(x^2)+epsilon) per row is supplied by the previous reduction.
// Output the normalized values and add the skip connection in one pass.
extern "C" __global__ void rms_affine_skip(const float* x, const float* inv_rms, const float* scale,
                                            const float* skip, float* out, int width) {
    const long long base = (long long)blockIdx.x * width;
    for (long long i = threadIdx.x; i < width; i += blockDim.x) {
        const long long j = base+i;
        out[j] = fmaf(x[j] * inv_rms[blockIdx.x], scale[i], skip[j]);
    }
}

// One block per token. Input is [tokens, k, width], weights are [tokens, k].
// Accumulate in expert order to make rounding deterministic.
extern "C" __global__ void moe_weighted_sum(const float* experts, const float* weights,
                                             float* out, int width, int k) {
    const long long first = (long long)blockIdx.x * k;
    for (long long col = threadIdx.x; col < width; col += blockDim.x) {
        float total = 0.f;
        for (int j = 0; j < k; ++j)
            total = fmaf(experts[(first+j)*width+col], weights[first+j], total);
        out[(long long)blockIdx.x*width+col] = total;
    }
}
