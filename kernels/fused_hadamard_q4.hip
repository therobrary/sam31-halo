#include "halo_sam.h"
#include <cmath>

namespace {

__device__ __forceinline__ void wht64_wave32(float& v0, float& v1) {
    float a = v0 + v1;
    float b = v0 - v1;
    v0 = a;
    v1 = b;

    #pragma unroll
    for (int delta = 1; delta <= 16; delta <<= 1) {
        float o0 = __shfl_xor(v0, delta, 32);
        float o1 = __shfl_xor(v1, delta, 32);
        bool upper = (threadIdx.x & delta) != 0;
        v0 = upper ? (o0 - v0) : (v0 + o0);
        v1 = upper ? (o1 - v1) : (v1 + o1);
    }
    v0 *= 0.125f;
    v1 *= 0.125f;
}

__device__ __forceinline__ float wave32_max(float v) {
    #pragma unroll
    for (int delta = 16; delta >= 1; delta >>= 1) {
        v = fmaxf(v, __shfl_xor(v, delta, 32));
    }
    return v;
}

__device__ __forceinline__ float wave32_sum(float v) {
    #pragma unroll
    for (int delta = 16; delta >= 1; delta >>= 1) {
        v += __shfl_xor(v, delta, 32);
    }
    return v;
}

__device__ __forceinline__ float gelu_exact(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
}

__device__ __forceinline__ uint8_t quant_pack_pair(float v0, float v1, float inv_scale) {
    int q0 = static_cast<int>(rintf(v0 * inv_scale));
    int q1 = static_cast<int>(rintf(v1 * inv_scale));
    q0 = max(-8, min(7, q0));
    q1 = max(-8, min(7, q1));
    return static_cast<uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
}

// One block per row (256 threads = 8 wave32s)
__global__ void fused_layernorm_wht64_q4_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ gamma,
    const __half* __restrict__ beta,
    uint8_t* __restrict__ q_out,
    __half* __restrict__ scales_out,
    int M, int K, float eps) {
    int row = blockIdx.x;
    if (row >= M) return;

    const __half* x_row = x + static_cast<size_t>(row) * K;
    uint8_t* q_row = q_out + static_cast<size_t>(row) * (K >> 1);
    __half* s_row = scales_out + static_cast<size_t>(row) * (K >> 6);

    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp_id = tid >> 5;
    constexpr int NUM_WARPS = 8;

    // Pass 1: vectorized sum & sum-of-squares over K (K is divisible by 64 -> K/2 half2s)
    const half2* x_h2 = reinterpret_cast<const half2*>(x_row);
    int k2 = K >> 1;
    float sum = 0.0f;
    float sum_sq = 0.0f;
    for (int i = tid; i < k2; i += blockDim.x) {
        float2 f = __half22float2(x_h2[i]);
        sum += f.x + f.y;
        sum_sq += f.x * f.x + f.y * f.y;
    }

    sum = wave32_sum(sum);
    sum_sq = wave32_sum(sum_sq);

    __shared__ float s_sum[NUM_WARPS];
    __shared__ float s_sq[NUM_WARPS];
    if (lane == 0) {
        s_sum[warp_id] = sum;
        s_sq[warp_id] = sum_sq;
    }
    __syncthreads();

    __shared__ float s_mean;
    __shared__ float s_inv_std;
    if (tid == 0) {
        float tot_sum = 0.0f;
        float tot_sq = 0.0f;
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) {
            tot_sum += s_sum[w];
            tot_sq += s_sq[w];
        }
        float mean = tot_sum / static_cast<float>(K);
        float var = fmaxf(0.0f, tot_sq / static_cast<float>(K) - mean * mean);
        s_mean = mean;
        s_inv_std = rsqrtf(var + eps);
    }
    __syncthreads();

    float mean = s_mean;
    float inv_std = s_inv_std;
    const half2* g_h2 = reinterpret_cast<const half2*>(gamma);
    const half2* b_h2 = reinterpret_cast<const half2*>(beta);

    int num_groups = K >> 6;
    for (int g = warp_id; g < num_groups; g += NUM_WARPS) {
        int idx2 = (g << 5) + lane;  // pair index in row
        float2 xf = __half22float2(x_h2[idx2]);
        float2 gf = __half22float2(g_h2[idx2]);
        float2 bf = __half22float2(b_h2[idx2]);

        float v0 = ((xf.x - mean) * inv_std) * gf.x + bf.x;
        float v1 = ((xf.y - mean) * inv_std) * gf.y + bf.y;

        wht64_wave32(v0, v1);

        float amax = wave32_max(fmaxf(fabsf(v0), fabsf(v1)));
        float scale = fmaxf(amax, 1e-8f) / 7.0f;
        float inv_scale = 1.0f / scale;

        q_row[idx2] = quant_pack_pair(v0, v1, inv_scale);
        if (lane == 0) {
            s_row[g] = __float2half(scale);
        }
    }
}

template <bool APPLY_GELU>
__global__ void fused_wht64_q4_kernel(
    const __half* __restrict__ x,
    uint8_t* __restrict__ q_out,
    __half* __restrict__ scales_out,
    int M, int K) {
    int num_groups = K >> 6;
    int warp_global = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    int g = warp_global;
    int row = blockIdx.y;
    if (row >= M || g >= num_groups) return;

    int lane = threadIdx.x & 31;
    int idx2 = (g << 5) + lane;
    const half2* x_h2 = reinterpret_cast<const half2*>(x + static_cast<size_t>(row) * K);
    uint8_t* q_row = q_out + static_cast<size_t>(row) * (K >> 1);
    __half* s_row = scales_out + static_cast<size_t>(row) * num_groups;

    float2 xf = __half22float2(x_h2[idx2]);
    float v0 = APPLY_GELU ? gelu_exact(xf.x) : xf.x;
    float v1 = APPLY_GELU ? gelu_exact(xf.y) : xf.y;

    wht64_wave32(v0, v1);

    float amax = wave32_max(fmaxf(fabsf(v0), fabsf(v1)));
    float scale = fmaxf(amax, 1e-8f) / 7.0f;
    float inv_scale = 1.0f / scale;

    q_row[idx2] = quant_pack_pair(v0, v1, inv_scale);
    if (lane == 0) {
        s_row[g] = __float2half(scale);
    }
}

__global__ void layernorm_fp16_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ gamma,
    const __half* __restrict__ beta,
    __half* __restrict__ y_out,
    int M, int K, float eps) {
    int row = blockIdx.x;
    if (row >= M) return;

    const half2* x_h2 = reinterpret_cast<const half2*>(x + static_cast<size_t>(row) * K);
    const half2* g_h2 = reinterpret_cast<const half2*>(gamma);
    const half2* b_h2 = reinterpret_cast<const half2*>(beta);
    half2* y_h2 = reinterpret_cast<half2*>(y_out + static_cast<size_t>(row) * K);

    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp_id = tid >> 5;
    constexpr int NUM_WARPS = 8;
    int k2 = K >> 1;

    float sum = 0.0f;
    float sum_sq = 0.0f;
    for (int i = tid; i < k2; i += blockDim.x) {
        float2 f = __half22float2(x_h2[i]);
        sum += f.x + f.y;
        sum_sq += f.x * f.x + f.y * f.y;
    }
    sum = wave32_sum(sum);
    sum_sq = wave32_sum(sum_sq);

    __shared__ float s_sum[NUM_WARPS];
    __shared__ float s_sq[NUM_WARPS];
    if (lane == 0) {
        s_sum[warp_id] = sum;
        s_sq[warp_id] = sum_sq;
    }
    __syncthreads();

    __shared__ float s_mean;
    __shared__ float s_inv_std;
    if (tid == 0) {
        float tot_sum = 0.0f, tot_sq = 0.0f;
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) {
            tot_sum += s_sum[w];
            tot_sq += s_sq[w];
        }
        float mean = tot_sum / static_cast<float>(K);
        float var = fmaxf(0.0f, tot_sq / static_cast<float>(K) - mean * mean);
        s_mean = mean;
        s_inv_std = rsqrtf(var + eps);
    }
    __syncthreads();

    float mean = s_mean;
    float inv_std = s_inv_std;
    for (int i = tid; i < k2; i += blockDim.x) {
        float2 xf = __half22float2(x_h2[i]);
        float2 gf = __half22float2(g_h2[i]);
        float2 bf = __half22float2(b_h2[i]);
        float2 out;
        out.x = ((xf.x - mean) * inv_std) * gf.x + bf.x;
        out.y = ((xf.y - mean) * inv_std) * gf.y + bf.y;
        y_h2[i] = __float22half2_rn(out);
    }
}

__global__ void gelu_fp16_kernel(const __half* __restrict__ x, __half* __restrict__ y_out, int N2) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N2) return;
    const half2* x2 = reinterpret_cast<const half2*>(x);
    half2* y2 = reinterpret_cast<half2*>(y_out);
    float2 f = __half22float2(x2[idx]);
    f.x = gelu_exact(f.x);
    f.y = gelu_exact(f.y);
    y2[idx] = __float22half2_rn(f);
}

}  // namespace

extern "C" {

void halo_fused_layernorm_wht64_q4(
    const __half* x, const __half* gamma, const __half* beta,
    uint8_t* q_out, __half* scales_out, int M, int K, float eps, hipStream_t stream) {
    hipLaunchKernelGGL(
        fused_layernorm_wht64_q4_kernel,
        dim3(M), dim3(256), 0, stream,
        x, gamma, beta, q_out, scales_out, M, K, eps);
}

void halo_fused_gelu_wht64_q4(
    const __half* x, uint8_t* q_out, __half* scales_out,
    int M, int K, hipStream_t stream) {
    int num_groups = K >> 6;
    constexpr int WARPS_PER_BLK = 8;
    int gx = (num_groups + WARPS_PER_BLK - 1) / WARPS_PER_BLK;
    hipLaunchKernelGGL(
        fused_wht64_q4_kernel<true>,
        dim3(gx, M), dim3(WARPS_PER_BLK * 32), 0, stream,
        x, q_out, scales_out, M, K);
}

void halo_fused_wht64_q4(
    const __half* x, uint8_t* q_out, __half* scales_out,
    int M, int K, hipStream_t stream) {
    int num_groups = K >> 6;
    constexpr int WARPS_PER_BLK = 8;
    int gx = (num_groups + WARPS_PER_BLK - 1) / WARPS_PER_BLK;
    hipLaunchKernelGGL(
        fused_wht64_q4_kernel<false>,
        dim3(gx, M), dim3(WARPS_PER_BLK * 32), 0, stream,
        x, q_out, scales_out, M, K);
}

void halo_layernorm_fp16(
    const __half* x, const __half* gamma, const __half* beta,
    __half* y_out, int M, int K, float eps, hipStream_t stream) {
    hipLaunchKernelGGL(
        layernorm_fp16_kernel,
        dim3(M), dim3(256), 0, stream,
        x, gamma, beta, y_out, M, K, eps);
}

void halo_gelu_fp16(const __half* x, __half* y_out, int N, hipStream_t stream) {
    int n2 = N >> 1;
    int blk = 256;
    int grd = (n2 + blk - 1) / blk;
    hipLaunchKernelGGL(gelu_fp16_kernel, dim3(grd), dim3(blk), 0, stream, x, y_out, n2);
}

}  // extern "C"
