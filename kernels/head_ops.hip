#include "halo_sam.h"
#include "safetensors_io.h"
#include <algorithm>
#include <cmath>

using f16x16 = _Float16 __attribute__((ext_vector_type(16)));
using f32x8 = float __attribute__((ext_vector_type(8)));

namespace {

constexpr int MHA_BR = 32;
constexpr int MHA_BC = 32;

constexpr int WMHA_BR = 64;
constexpr int WMHA_BC = 64;
constexpr int WMHA_LDS_PAD_VT = WMHA_BC + 4;  // 68

__device__ __forceinline__ float half_wave_max(float v) {
    #pragma unroll
    for (int d = 8; d >= 1; d >>= 1) {
        v = fmaxf(v, __shfl_xor(v, d, 32));
    }
    return v;
}

__device__ __forceinline__ float half_wave_sum(float v) {
    #pragma unroll
    for (int d = 8; d >= 1; d >>= 1) {
        v += __shfl_xor(v, d, 32);
    }
    return v;
}

// Path A: RDNA 3.5 WMMA f16_w32 FlashAttention-2 for D_HEAD in {32, 64}, Sq >= 64, Sk >= 64
template <int D_HEAD, bool HAS_SEP_RPB>
__global__ __launch_bounds__(128)
void mha_wmma_f16_kernel(
    const __half* __restrict__ Q,
    const __half* __restrict__ K,
    const __half* __restrict__ V,
    __half* __restrict__ Out,
    int Sq, int Sk, int H, float scale, int causal,
    const uint8_t* __restrict__ key_pad_mask,
    const float* __restrict__ attn_bias_f32,
    const __half* __restrict__ rpb_y,
    const __half* __restrict__ rpb_x,
    int rpb_q_offset, int grid_h, int grid_w) {
    constexpr int D_TILES = D_HEAD / 16;
    constexpr int LDS_PAD_K = D_HEAD + 4;
    constexpr int D_U4 = D_HEAD / 8;
    constexpr float LOG2E = 1.4426950408889634f;
    const float scale_log2 = scale * LOG2E;

    const int q_blk = blockIdx.x;
    const int head = blockIdx.y;
    const int E = H * D_HEAD;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int lane_m16 = lane & 15;
    const int half_id = lane >> 4;

    const int q_row_init = q_blk * WMHA_BR + warp_id * 16 + lane_m16;
    f16x16 q_frag[D_TILES];
    if (q_row_init < Sq) {
        const uint4* q_u4 = reinterpret_cast<const uint4*>(
            Q + static_cast<size_t>(q_row_init) * E + head * D_HEAD);
        #pragma unroll
        for (int c = 0; c < D_TILES; ++c) {
            uint4 u0 = q_u4[2 * c + 0];
            uint4 u1 = q_u4[2 * c + 1];
            const _Float16* h0 = reinterpret_cast<const _Float16*>(&u0);
            const _Float16* h1 = reinterpret_cast<const _Float16*>(&u1);
            #pragma unroll
            for (int d = 0; d < 8; ++d) {
                q_frag[c][d] = h0[d];
                q_frag[c][8 + d] = h1[d];
            }
        }
    } else {
        #pragma unroll
        for (int c = 0; c < D_TILES; ++c)
            #pragma unroll
            for (int d = 0; d < 16; ++d)
                q_frag[c][d] = static_cast<_Float16>(0.0f);
    }

    __shared__ _Float16 lds_K[WMHA_BC][LDS_PAD_K];
    __shared__ _Float16 lds_VT[D_HEAD][WMHA_LDS_PAD_VT];
    __shared__ _Float16 lds_P[4][16 * WMHA_LDS_PAD_VT];
    __shared__ uint8_t lds_pad[WMHA_BC];

    f32x8 o_acc[D_TILES];
    #pragma unroll
    for (int d = 0; d < D_TILES; ++d)
        o_acc[d] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    float m_row[8];
    float l_row[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        m_row[r] = -1e30f;
        l_row[r] = 0.0f;
    }

    const size_t bias_head_off = static_cast<size_t>(head) * Sq * Sk;
    const int num_kv_blocks = (Sk + WMHA_BC - 1) / WMHA_BC;

    for (int kv_blk = 0; kv_blk < num_kv_blocks; ++kv_blk) {
        const int kv_local = tid >> 1;  // 0..63
        const int half_row = tid & 1;   // 0 or 1
        const int k_global = kv_blk * WMHA_BC + kv_local;
        constexpr int U4_PER_HALF = D_U4 / 2;

        if (k_global < Sk) {
            const uint4* k_u4 = reinterpret_cast<const uint4*>(
                K + static_cast<size_t>(k_global) * E + head * D_HEAD);
            const uint4* v_u4 = reinterpret_cast<const uint4*>(
                V + static_cast<size_t>(k_global) * E + head * D_HEAD);
            #pragma unroll
            for (int t = 0; t < U4_PER_HALF; ++t) {
                int u4_idx = half_row * U4_PER_HALF + t;
                uint4 ku = k_u4[u4_idx];
                uint4 vu = v_u4[u4_idx];
                uint2* k_lds_u2 = reinterpret_cast<uint2*>(&lds_K[kv_local][u4_idx * 8]);
                k_lds_u2[0] = uint2{ku.x, ku.y};
                k_lds_u2[1] = uint2{ku.z, ku.w};
                const _Float16* vh = reinterpret_cast<const _Float16*>(&vu);
                #pragma unroll
                for (int d = 0; d < 8; ++d) {
                    lds_VT[u4_idx * 8 + d][kv_local] = vh[d];
                }
            }
            if (half_row == 0) {
                lds_pad[kv_local] = (key_pad_mask != nullptr) ? key_pad_mask[k_global] : 0;
            }
        } else {
            #pragma unroll
            for (int t = 0; t < U4_PER_HALF; ++t) {
                int u4_idx = half_row * U4_PER_HALF + t;
                uint2* k_lds_u2 = reinterpret_cast<uint2*>(&lds_K[kv_local][u4_idx * 8]);
                k_lds_u2[0] = uint2{0u, 0u};
                k_lds_u2[1] = uint2{0u, 0u};
                #pragma unroll
                for (int d = 0; d < 8; ++d) {
                    lds_VT[u4_idx * 8 + d][kv_local] = static_cast<_Float16>(0.0f);
                }
            }
            if (half_row == 0) {
                lds_pad[kv_local] = 1;
            }
        }
        __syncthreads();

        f32x8 s_acc[4];
        #pragma unroll
        for (int n_t = 0; n_t < 4; ++n_t)
            s_acc[n_t] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        #pragma unroll
        for (int n_t = 0; n_t < 4; ++n_t) {
            int k_row = n_t * 16 + lane_m16;
            #pragma unroll
            for (int c = 0; c < D_TILES; ++c) {
                f16x16 k_frag = *reinterpret_cast<const f16x16*>(&lds_K[k_row][c * 16]);
                s_acc[n_t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q_frag[c], k_frag, s_acc[n_t]);
            }
        }

        #pragma unroll
        for (int n_t = 0; n_t < 4; ++n_t) {
            int col_local = n_t * 16 + lane_m16;
            int col_global = kv_blk * WMHA_BC + col_local;
            bool col_base_ok = (col_global < Sk) && (lds_pad[col_local] == 0);
            int ky = HAS_SEP_RPB ? (col_global / grid_w) : 0;
            int kx = HAS_SEP_RPB ? (col_global % grid_w) : 0;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                int row_global = q_blk * WMHA_BR + warp_id * 16 + half_id + r * 2;
                bool ok = col_base_ok && (!causal || col_global <= row_global);
                if (ok && row_global < Sq) {
                    float s = s_acc[n_t][r] * scale_log2;
                    if (HAS_SEP_RPB) {
                        if (row_global >= rpb_q_offset) {
                            int q_rpb = row_global - rpb_q_offset;
                            float bias = __half2float(rpb_y[(q_rpb * grid_h + ky) * H + head])
                                       + __half2float(rpb_x[(q_rpb * grid_w + kx) * H + head]);
                            s += bias * LOG2E;
                        }
                    } else if (attn_bias_f32 != nullptr) {
                        s += attn_bias_f32[bias_head_off + static_cast<size_t>(row_global) * Sk + col_global] * LOG2E;
                    }
                    s_acc[n_t][r] = s;
                } else {
                    s_acc[n_t][r] = -1e30f;
                }
            }
        }

        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float m_loc = fmaxf(fmaxf(s_acc[0][r], s_acc[1][r]), fmaxf(s_acc[2][r], s_acc[3][r]));
            float m_blk = half_wave_max(m_loc);
            float m_new = fmaxf(m_row[r], m_blk);
            float alpha = exp2f(m_row[r] - m_new);

            #pragma unroll
            for (int d = 0; d < D_TILES; ++d) {
                o_acc[d][r] *= alpha;
            }

            float p0 = exp2f(s_acc[0][r] - m_new);
            float p1 = exp2f(s_acc[1][r] - m_new);
            float p2 = exp2f(s_acc[2][r] - m_new);
            float p3 = exp2f(s_acc[3][r] - m_new);

            l_row[r] = l_row[r] * alpha + half_wave_sum(p0 + p1 + p2 + p3);
            m_row[r] = m_new;

            int p_row = half_id + r * 2;
            lds_P[warp_id][p_row * WMHA_LDS_PAD_VT + 0 * 16 + lane_m16] = static_cast<_Float16>(p0);
            lds_P[warp_id][p_row * WMHA_LDS_PAD_VT + 1 * 16 + lane_m16] = static_cast<_Float16>(p1);
            lds_P[warp_id][p_row * WMHA_LDS_PAD_VT + 2 * 16 + lane_m16] = static_cast<_Float16>(p2);
            lds_P[warp_id][p_row * WMHA_LDS_PAD_VT + 3 * 16 + lane_m16] = static_cast<_Float16>(p3);
        }
        asm volatile("" ::: "memory");

        #pragma unroll
        for (int c_kv = 0; c_kv < 4; ++c_kv) {
            f16x16 p_frag = *reinterpret_cast<const f16x16*>(&lds_P[warp_id][lane_m16 * WMHA_LDS_PAD_VT + c_kv * 16]);
            #pragma unroll
            for (int d_t = 0; d_t < D_TILES; ++d_t) {
                int v_col = d_t * 16 + lane_m16;
                f16x16 v_frag = *reinterpret_cast<const f16x16*>(&lds_VT[v_col][c_kv * 16]);
                o_acc[d_t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p_frag, v_frag, o_acc[d_t]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        int q_row = q_blk * WMHA_BR + warp_id * 16 + half_id + r * 2;
        if (q_row >= Sq) continue;
        float inv_l = (l_row[r] > 0.0f) ? (1.0f / l_row[r]) : 0.0f;
        __half* out_ptr = Out + static_cast<size_t>(q_row) * E + head * D_HEAD;
        #pragma unroll
        for (int d_t = 0; d_t < D_TILES; ++d_t) {
            out_ptr[d_t * 16 + lane_m16] = __float2half(o_acc[d_t][r] * inv_l);
        }
    }
}

// Path B: Split-K cooperative reduction for small Sq (Sq <= 32, Sk >= 64)
template <int MAX_D>
__global__ __launch_bounds__(256)
void mha_small_q_kernel(
    const __half* __restrict__ Q,
    const __half* __restrict__ K,
    const __half* __restrict__ V,
    __half* __restrict__ Out,
    int Sq, int Sk, int H, int D, float scale, int causal,
    const uint8_t* __restrict__ key_pad_mask,
    const float* __restrict__ attn_bias_f32) {
    const int q_row = blockIdx.x;
    const int head = blockIdx.y;
    const int tid = threadIdx.x;
    const int E = H * D;

    __shared__ float s_q[MAX_D];
    if (tid < D) {
        s_q[tid] = __half2float(Q[static_cast<size_t>(q_row) * E + head * D + tid]);
    }
    __syncthreads();

    float m_loc = -1e30f;
    float l_loc = 0.0f;
    float acc_loc[MAX_D];
    #pragma unroll
    for (int d = 0; d < MAX_D; ++d) acc_loc[d] = 0.0f;

    const size_t bias_row_off = (static_cast<size_t>(head) * Sq + q_row) * Sk;
    for (int kr = tid; kr < Sk; kr += 256) {
        if (key_pad_mask != nullptr && key_pad_mask[kr] != 0) continue;
        if (causal && kr > q_row) continue;

        const __half* k_ptr = K + static_cast<size_t>(kr) * E + head * D;
        const __half* v_ptr = V + static_cast<size_t>(kr) * E + head * D;
        float dot = 0.0f;
        for (int d = 0; d < D; ++d) {
            dot += s_q[d] * __half2float(k_ptr[d]);
        }
        float s = dot * scale;
        if (attn_bias_f32 != nullptr) {
            s += attn_bias_f32[bias_row_off + kr];
        }
        float m_new = fmaxf(m_loc, s);
        float alpha = (l_loc > 0.0f) ? expf(m_loc - m_new) : 0.0f;
        float p = expf(s - m_new);
        for (int d = 0; d < D; ++d) {
            acc_loc[d] = acc_loc[d] * alpha + p * __half2float(v_ptr[d]);
        }
        l_loc = l_loc * alpha + p;
        m_loc = m_new;
    }

    __shared__ float s_m[256];
    __shared__ float s_l[256];
    s_m[tid] = (l_loc > 0.0f) ? m_loc : -1e30f;
    __syncthreads();

    for (int stride = 128; stride >= 1; stride >>= 1) {
        if (tid < stride) s_m[tid] = fmaxf(s_m[tid], s_m[tid + stride]);
        __syncthreads();
    }
    float m_max = s_m[0];
    float factor = (l_loc > 0.0f) ? expf(m_loc - m_max) : 0.0f;
    s_l[tid] = l_loc * factor;
    __syncthreads();

    for (int stride = 128; stride >= 1; stride >>= 1) {
        if (tid < stride) s_l[tid] += s_l[tid + stride];
        __syncthreads();
    }
    float l_sum = s_l[0];
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;

    __half* out_ptr = Out + static_cast<size_t>(q_row) * E + head * D;
    for (int d = 0; d < D; ++d) {
        s_l[tid] = acc_loc[d] * factor;
        __syncthreads();
        for (int stride = 128; stride >= 1; stride >>= 1) {
            if (tid < stride) s_l[tid] += s_l[tid + stride];
            __syncthreads();
        }
        if (tid == 0) {
            out_ptr[d] = __float2half(s_l[0] * inv_l);
        }
        __syncthreads();
    }
}

// Path C: Low-register templated scalar fallback for small Sq/Sk shapes
template <int MAX_D>
__global__ __launch_bounds__(MHA_BR)
void mha_scalar_f16_kernel(
    const __half* __restrict__ Q,
    const __half* __restrict__ K,
    const __half* __restrict__ V,
    __half* __restrict__ Out,
    int Sq, int Sk, int H, int D, float scale, int causal,
    const uint8_t* __restrict__ key_pad_mask,
    const float* __restrict__ attn_bias_f32) {
    const int q_blk = blockIdx.x;
    const int head = blockIdx.y;
    const int tid = threadIdx.x;
    const int q_row = q_blk * MHA_BR + tid;
    const bool q_valid = (q_row < Sq);
    const int E = H * D;

    float q_reg[MAX_D];
    float acc[MAX_D];
    if (q_valid) {
        const __half* q_ptr = Q + static_cast<size_t>(q_row) * E + head * D;
        for (int d = 0; d < D; ++d) {
            q_reg[d] = __half2float(q_ptr[d]);
            acc[d] = 0.0f;
        }
    } else {
        for (int d = 0; d < D; ++d) {
            q_reg[d] = 0.0f;
            acc[d] = 0.0f;
        }
    }

    float m_i = -1e30f;
    float l_i = 0.0f;

    __shared__ _Float16 lds_K[MHA_BC][MAX_D + 4];
    __shared__ _Float16 lds_V[MHA_BC][MAX_D + 4];
    __shared__ uint8_t lds_pad[MHA_BC];

    const size_t bias_head_off = static_cast<size_t>(head) * Sq * Sk;

    for (int kv0 = 0; kv0 < Sk; kv0 += MHA_BC) {
        int kc = tid;
        int k_row = kv0 + kc;
        if (k_row < Sk) {
            const __half* k_ptr = K + static_cast<size_t>(k_row) * E + head * D;
            const __half* v_ptr = V + static_cast<size_t>(k_row) * E + head * D;
            for (int d = 0; d < D; ++d) {
                lds_K[kc][d] = static_cast<_Float16>(k_ptr[d]);
                lds_V[kc][d] = static_cast<_Float16>(v_ptr[d]);
            }
            lds_pad[kc] = (key_pad_mask != nullptr) ? key_pad_mask[k_row] : 0;
        } else {
            for (int d = 0; d < D; ++d) {
                lds_K[kc][d] = static_cast<_Float16>(0.0f);
                lds_V[kc][d] = static_cast<_Float16>(0.0f);
            }
            lds_pad[kc] = 1;
        }
        __syncthreads();

        if (q_valid) {
            int n_kc = min(MHA_BC, Sk - kv0);
            for (int j = 0; j < n_kc; ++j) {
                int kr = kv0 + j;
                if (lds_pad[j] != 0) continue;
                if (causal && kr > q_row) continue;

                float dot = 0.0f;
                for (int d = 0; d < D; ++d) {
                    dot += q_reg[d] * static_cast<float>(lds_K[j][d]);
                }
                float s = dot * scale;
                if (attn_bias_f32 != nullptr) {
                    s += attn_bias_f32[bias_head_off + static_cast<size_t>(q_row) * Sk + kr];
                }

                float m_new = fmaxf(m_i, s);
                float alpha = expf(m_i - m_new);
                float p = expf(s - m_new);
                for (int d = 0; d < D; ++d) {
                    acc[d] = acc[d] * alpha + p * static_cast<float>(lds_V[j][d]);
                }
                l_i = l_i * alpha + p;
                m_i = m_new;
            }
        }
        __syncthreads();
    }

    if (q_valid) {
        __half* out_ptr = Out + static_cast<size_t>(q_row) * E + head * D;
        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        for (int d = 0; d < D; ++d) {
            out_ptr[d] = __float2half(acc[d] * inv_l);
        }
    }
}

__global__ void conv2d_2x2_s2_f16_kernel(
    const float* __restrict__ x_f32,
    const __half* __restrict__ x_f16,
    const __half* __restrict__ w_oihw,
    const __half* __restrict__ bias,
    __half* __restrict__ y_chw,
    int C_in, int C_out, int H_in, int W_in) {
    int H_out = H_in >> 1;
    int W_out = W_in >> 1;
    int HW_out = H_out * W_out;
    int HW_in = H_in * W_in;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= C_out * HW_out) return;

    int co = idx / HW_out;
    int rem = idx % HW_out;
    int oy = rem / W_out;
    int ox = rem % W_out;
    int iy0 = oy << 1;
    int ix0 = ox << 1;

    float acc = (bias != nullptr) ? __half2float(bias[co]) : 0.0f;
    for (int ci = 0; ci < C_in; ++ci) {
        const __half* w_c = w_oihw + (static_cast<size_t>(co) * C_in + ci) * 4;
        size_t base_in = static_cast<size_t>(ci) * HW_in;
        auto read_x = [&](int y, int x) -> float {
            size_t off = base_in + static_cast<size_t>(y) * W_in + x;
            return (x_f32 != nullptr) ? x_f32[off] : __half2float(x_f16[off]);
        };
        acc += read_x(iy0,     ix0)     * __half2float(w_c[0]);
        acc += read_x(iy0,     ix0 + 1) * __half2float(w_c[1]);
        acc += read_x(iy0 + 1, ix0)     * __half2float(w_c[2]);
        acc += read_x(iy0 + 1, ix0 + 1) * __half2float(w_c[3]);
    }
    y_chw[idx] = __float2half(acc);
}

__global__ void groupnorm_relu_f16_kernel(
    const __half* __restrict__ x_chw,
    const __half* __restrict__ gamma,
    const __half* __restrict__ beta,
    __half* __restrict__ y_chw,
    int C, int HW, int num_groups, float eps, int apply_relu) {
    int g = blockIdx.x;
    if (g >= num_groups) return;
    int ch_per_grp = C / num_groups;
    int c0 = g * ch_per_grp;
    size_t grp_elems = static_cast<size_t>(ch_per_grp) * HW;
    const __half* x_grp = x_chw + static_cast<size_t>(c0) * HW;

    float sum = 0.0f, sum_sq = 0.0f;
    for (size_t i = threadIdx.x; i < grp_elems; i += blockDim.x) {
        float v = __half2float(x_grp[i]);
        sum += v;
        sum_sq += v * v;
    }

    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    int num_warps = blockDim.x >> 5;
    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
        sum += __shfl_xor(sum, d, 32);
        sum_sq += __shfl_xor(sum_sq, d, 32);
    }

    __shared__ float s_sum[32];
    __shared__ float s_sq[32];
    if (lane == 0) {
        s_sum[warp_id] = sum;
        s_sq[warp_id] = sum_sq;
    }
    __syncthreads();

    __shared__ float s_mean, s_inv_std;
    if (threadIdx.x == 0) {
        float ts = 0.0f, tsq = 0.0f;
        for (int w = 0; w < num_warps; ++w) {
            ts += s_sum[w];
            tsq += s_sq[w];
        }
        float mean = ts / static_cast<float>(grp_elems);
        float var = fmaxf(0.0f, tsq / static_cast<float>(grp_elems) - mean * mean);
        s_mean = mean;
        s_inv_std = rsqrtf(var + eps);
    }
    __syncthreads();

    float mean = s_mean;
    float inv_std = s_inv_std;
    __half* y_grp = y_chw + static_cast<size_t>(c0) * HW;
    for (size_t i = threadIdx.x; i < grp_elems; i += blockDim.x) {
        int c = c0 + static_cast<int>(i / HW);
        float v = (__half2float(x_grp[i]) - mean) * inv_std;
        v = v * __half2float(gamma[c]) + __half2float(beta[c]);
        if (apply_relu) v = fmaxf(0.0f, v);
        y_grp[i] = __float2half(v);
    }
}

__global__ void nearest_upsample2x_add_f16_kernel(
    const __half* __restrict__ low_chw,
    const __half* __restrict__ skip_chw,
    __half* __restrict__ out_chw,
    int C, int H_low, int W_low) {
    int H_hi = H_low * 2;
    int W_hi = W_low * 2;
    int HW_hi = H_hi * W_hi;
    int HW_low = H_low * W_low;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<size_t>(C) * HW_hi) return;

    int c = static_cast<int>(idx / HW_hi);
    int rem = static_cast<int>(idx % HW_hi);
    int oy = rem / W_hi;
    int ox = rem % W_hi;
    float lo = __half2float(low_chw[static_cast<size_t>(c) * HW_low + (oy >> 1) * W_low + (ox >> 1)]);
    float sk = __half2float(skip_chw[idx]);
    out_chw[idx] = __float2half(lo + sk);
}

__global__ void transpose_chw_to_hwc_f16_kernel(
    const __half* __restrict__ src_chw, __half* __restrict__ dst_hwc, int C, int HW) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<size_t>(C) * HW) return;
    int hw = static_cast<int>(idx / C);
    int c = static_cast<int>(idx % C);
    dst_hwc[idx] = src_chw[static_cast<size_t>(c) * HW + hw];
}

__global__ void add_f16_kernel(
    const __half* __restrict__ a, const __half* __restrict__ b, __half* __restrict__ c, size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    c[idx] = __float2half(__half2float(a[idx]) + __half2float(b[idx]));
}

__global__ void broadcast_add_chw_f16_kernel(
    const __half* __restrict__ x_chw, const __half* __restrict__ vec_c,
    __half* __restrict__ y_chw, int C, int HW) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<size_t>(C) * HW) return;
    int c = static_cast<int>(idx / HW);
    y_chw[idx] = __float2half(__half2float(x_chw[idx]) + __half2float(vec_c[c]));
}

__global__ void relu_f16_kernel(const __half* __restrict__ x, __half* __restrict__ y, size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    y[idx] = __float2half(fmaxf(0.0f, __half2float(x[idx])));
}

__global__ void sin_pos_enc_2d_f16_kernel(int H, int W, int C, __half* __restrict__ out_chw) {
    int HW = H * W;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<size_t>(C) * HW) return;

    int c = static_cast<int>(idx / HW);
    int rem = static_cast<int>(idx % HW);
    int y = rem / W;
    int x = rem % W;

    int half_c = C >> 1;  // 128
    bool is_x = (c >= half_c);
    int i = is_x ? (c - half_c) : c;
    float coord = is_x
        ? (static_cast<float>(x + 1) / (static_cast<float>(W) + 1e-6f))
        : (static_cast<float>(y + 1) / (static_cast<float>(H) + 1e-6f));
    float angle_scale = 2.0f * 3.14159265358979323846f;
    float dim_t = powf(10000.0f, static_cast<float>(2 * (i >> 1)) / static_cast<float>(half_c));
    float arg = (coord * angle_scale) / dim_t;
    float v = ((i & 1) == 0) ? sinf(arg) : cosf(arg);
    out_chw[idx] = __float2half(v);
}

__global__ void mask_dot_chw_f32_kernel(
    const __half* __restrict__ q_emb,
    const __half* __restrict__ pix_chw,
    float* __restrict__ out_f32,
    int Q, int C, int HW) {
    int sp = blockIdx.x * blockDim.x + threadIdx.x;
    int q = blockIdx.y;
    if (sp >= HW || q >= Q) return;
    const __half* qp = q_emb + static_cast<size_t>(q) * C;
    float acc = 0.0f;
    for (int c = 0; c < C; ++c) {
        acc += __half2float(qp[c]) * __half2float(pix_chw[static_cast<size_t>(c) * HW + sp]);
    }
    out_f32[static_cast<size_t>(q) * HW + sp] = acc;
}

__global__ void bilinear_resize_f32_kernel(
    const float* __restrict__ src, int src_w, int src_h,
    float* __restrict__ dst, int dst_w, int dst_h) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(dst_w) * dst_h;
    if (idx >= total) return;
    int dx = static_cast<int>(idx % dst_w);
    int dy = static_cast<int>(idx / dst_w);

    float sy = (dy + 0.5f) * (static_cast<float>(src_h) / dst_h) - 0.5f;
    float sx = (dx + 0.5f) * (static_cast<float>(src_w) / dst_w) - 0.5f;
    sy = fminf(fmaxf(sy, 0.0f), static_cast<float>(src_h - 1));
    sx = fminf(fmaxf(sx, 0.0f), static_cast<float>(src_w - 1));

    int y0 = static_cast<int>(floorf(sy));
    int x0 = static_cast<int>(floorf(sx));
    int y1 = min(y0 + 1, src_h - 1);
    int x1 = min(x0 + 1, src_w - 1);
    float wy = sy - y0;
    float wx = sx - x0;

    float v00 = src[static_cast<size_t>(y0) * src_w + x0];
    float v01 = src[static_cast<size_t>(y0) * src_w + x1];
    float v10 = src[static_cast<size_t>(y1) * src_w + x0];
    float v11 = src[static_cast<size_t>(y1) * src_w + x1];
    dst[idx] = (1.0f - wy) * ((1.0f - wx) * v00 + wx * v01) + wy * ((1.0f - wx) * v10 + wx * v11);
}

__global__ void threshold_f32_to_u8_kernel(
    const float* __restrict__ src, uint8_t* __restrict__ dst, int n, float threshold) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    dst[idx] = (src[idx] > threshold) ? 1 : 0;
}

}  // namespace

extern "C" {

void* halo_dev_malloc(size_t bytes) {
    void* ptr = nullptr;
    HALO_HIP_CHECK(hipMalloc(&ptr, std::max<size_t>(bytes, 16)));
    return ptr;
}

void halo_dev_free(void* ptr) {
    if (ptr) (void)hipFree(ptr);
}

void halo_memcpy_h2d(void* dst_dev, const void* src_host, size_t bytes, hipStream_t stream) {
    if (bytes > 0) HALO_HIP_CHECK(hipMemcpyAsync(dst_dev, src_host, bytes, hipMemcpyHostToDevice, stream));
}

void halo_memcpy_d2h(void* dst_host, const void* src_dev, size_t bytes, hipStream_t stream) {
    if (bytes > 0) HALO_HIP_CHECK(hipMemcpyAsync(dst_host, src_dev, bytes, hipMemcpyDeviceToHost, stream));
}

void halo_memcpy_d2d(void* dst_dev, const void* src_dev, size_t bytes, hipStream_t stream) {
    if (bytes > 0) HALO_HIP_CHECK(hipMemcpyAsync(dst_dev, src_dev, bytes, hipMemcpyDeviceToDevice, stream));
}

void halo_stream_sync(hipStream_t stream) {
    HALO_HIP_CHECK(hipStreamSynchronize(stream));
}

void halo_mha_f16(
    const __half* Q, const __half* K, const __half* V, __half* Out,
    int Sq, int Sk, int H, int D, float scale, int causal,
    const uint8_t* key_pad_mask, const float* attn_bias_f32, hipStream_t stream) {
    if (Sq <= 0 || Sk <= 0) return;

    // Path A: WMMA f16_w32 FlashAttention-2
    if (Sq >= 64 && Sk >= 64 && D == 32) {
        dim3 grid((Sq + WMHA_BR - 1) / WMHA_BR, H);
        hipLaunchKernelGGL((mha_wmma_f16_kernel<32, false>), grid, dim3(128), 0, stream,
                           Q, K, V, Out, Sq, Sk, H, scale, causal, key_pad_mask, attn_bias_f32,
                           nullptr, nullptr, 0, 0, 0);
        return;
    }
    if (Sq >= 64 && Sk >= 64 && D == 64) {
        dim3 grid((Sq + WMHA_BR - 1) / WMHA_BR, H);
        hipLaunchKernelGGL((mha_wmma_f16_kernel<64, false>), grid, dim3(128), 0, stream,
                           Q, K, V, Out, Sq, Sk, H, scale, causal, key_pad_mask, attn_bias_f32,
                           nullptr, nullptr, 0, 0, 0);
        return;
    }

    // Path B: Split-K cooperative reduction for small Sq and large Sk
    if (Sq <= 32 && Sk >= 64) {
        dim3 grid(Sq, H);
        if (D <= 16) {
            hipLaunchKernelGGL((mha_small_q_kernel<16>), grid, dim3(256), 0, stream,
                               Q, K, V, Out, Sq, Sk, H, D, scale, causal, key_pad_mask, attn_bias_f32);
        } else if (D <= 32) {
            hipLaunchKernelGGL((mha_small_q_kernel<32>), grid, dim3(256), 0, stream,
                               Q, K, V, Out, Sq, Sk, H, D, scale, causal, key_pad_mask, attn_bias_f32);
        } else {
            hipLaunchKernelGGL((mha_small_q_kernel<64>), grid, dim3(256), 0, stream,
                               Q, K, V, Out, Sq, Sk, H, D, scale, causal, key_pad_mask, attn_bias_f32);
        }
        return;
    }

    // Path C: Low-register templated scalar fallback
    dim3 grid((Sq + MHA_BR - 1) / MHA_BR, H);
    dim3 block(MHA_BR);
    if (D <= 16) {
        hipLaunchKernelGGL((mha_scalar_f16_kernel<16>), grid, block, 0, stream,
                           Q, K, V, Out, Sq, Sk, H, D, scale, causal, key_pad_mask, attn_bias_f32);
    } else if (D <= 32) {
        hipLaunchKernelGGL((mha_scalar_f16_kernel<32>), grid, block, 0, stream,
                           Q, K, V, Out, Sq, Sk, H, D, scale, causal, key_pad_mask, attn_bias_f32);
    } else {
        hipLaunchKernelGGL((mha_scalar_f16_kernel<64>), grid, block, 0, stream,
                           Q, K, V, Out, Sq, Sk, H, D, scale, causal, key_pad_mask, attn_bias_f32);
    }
}

void halo_conv2d_2x2_s2_f16(
    const float* x_f32_opt, const __half* x_f16_opt,
    const __half* w_oihw, const __half* b, __half* y_chw,
    int C_in, int C_out, int H_in, int W_in, hipStream_t stream) {
    int total = C_out * (H_in >> 1) * (W_in >> 1);
    hipLaunchKernelGGL(
        conv2d_2x2_s2_f16_kernel, dim3((total + 255) / 256), dim3(256), 0, stream,
        x_f32_opt, x_f16_opt, w_oihw, b, y_chw, C_in, C_out, H_in, W_in);
}

void halo_groupnorm_relu_f16(
    const __half* x_chw, const __half* gamma, const __half* beta, __half* y_chw,
    int C, int HW, int num_groups, float eps, int apply_relu, hipStream_t stream) {
    hipLaunchKernelGGL(
        groupnorm_relu_f16_kernel, dim3(num_groups), dim3(512), 0, stream,
        x_chw, gamma, beta, y_chw, C, HW, num_groups, eps, apply_relu);
}

void halo_nearest_upsample2x_add_f16(
    const __half* low_chw, const __half* skip_chw, __half* out_chw,
    int C, int H_low, int W_low, hipStream_t stream) {
    size_t total = static_cast<size_t>(C) * (H_low * 2) * (W_low * 2);
    hipLaunchKernelGGL(
        nearest_upsample2x_add_f16_kernel, dim3(static_cast<unsigned>((total + 255) / 256)), dim3(256), 0, stream,
        low_chw, skip_chw, out_chw, C, H_low, W_low);
}

void halo_transpose_chw_to_hwc_f16(
    const __half* src_chw, __half* dst_hwc, int C, int HW, hipStream_t stream) {
    size_t total = static_cast<size_t>(C) * HW;
    hipLaunchKernelGGL(
        transpose_chw_to_hwc_f16_kernel, dim3(static_cast<unsigned>((total + 255) / 256)), dim3(256), 0, stream,
        src_chw, dst_hwc, C, HW);
}

void halo_add_f16(const __half* a, const __half* b, __half* c, size_t n, hipStream_t stream) {
    hipLaunchKernelGGL(
        add_f16_kernel, dim3(static_cast<unsigned>((n + 255) / 256)), dim3(256), 0, stream,
        a, b, c, n);
}

void halo_broadcast_add_chw_f16(
    const __half* x_chw, const __half* vec_c, __half* y_chw, int C, int HW, hipStream_t stream) {
    size_t total = static_cast<size_t>(C) * HW;
    hipLaunchKernelGGL(
        broadcast_add_chw_f16_kernel, dim3(static_cast<unsigned>((total + 255) / 256)), dim3(256), 0, stream,
        x_chw, vec_c, y_chw, C, HW);
}

void halo_relu_f16(const __half* x, __half* y, size_t n, hipStream_t stream) {
    hipLaunchKernelGGL(
        relu_f16_kernel, dim3(static_cast<unsigned>((n + 255) / 256)), dim3(256), 0, stream,
        x, y, n);
}

void halo_sin_pos_enc_2d_f16(int H, int W, int C, __half* out_chw, hipStream_t stream) {
    size_t total = static_cast<size_t>(C) * H * W;
    hipLaunchKernelGGL(
        sin_pos_enc_2d_f16_kernel, dim3(static_cast<unsigned>((total + 255) / 256)), dim3(256), 0, stream,
        H, W, C, out_chw);
}

void halo_mask_dot_chw_f32(
    const __half* q_emb, const __half* pix_chw, float* out_f32,
    int Q, int C, int HW, hipStream_t stream) {
    if (Q <= 0) return;
    dim3 grid((HW + 255) / 256, Q);
    hipLaunchKernelGGL(mask_dot_chw_f32_kernel, grid, dim3(256), 0, stream, q_emb, pix_chw, out_f32, Q, C, HW);
}

void halo_bilinear_resize_f32(
    const float* src, int src_w, int src_h, float* dst, int dst_w, int dst_h, hipStream_t stream) {
    size_t total = static_cast<size_t>(dst_w) * dst_h;
    hipLaunchKernelGGL(
        bilinear_resize_f32_kernel, dim3(static_cast<unsigned>((total + 255) / 256)), dim3(256), 0, stream,
        src, src_w, src_h, dst, dst_w, dst_h);
}

void halo_threshold_f32_to_u8(
    const float* src, uint8_t* dst, int n, float threshold, hipStream_t stream) {
    hipLaunchKernelGGL(
        threshold_f32_to_u8_kernel, dim3((n + 255) / 256), dim3(256), 0, stream,
        src, dst, n, threshold);
}

void halo_mha_f16_sep_rpb(
    const __half* Q, const __half* K, const __half* V, __half* Out,
    int Sq, int Sk, int H, int D, float scale,
    const __half* rpb_y, const __half* rpb_x,
    int rpb_q_offset, int grid_h, int grid_w, hipStream_t stream) {
    if (Sq >= 64 && Sk >= 64 && D == 32) {
        dim3 grid((Sq + WMHA_BR - 1) / WMHA_BR, H);
        hipLaunchKernelGGL((mha_wmma_f16_kernel<32, true>), grid, dim3(128), 0, stream,
                           Q, K, V, Out, Sq, Sk, H, scale, 0, nullptr, nullptr,
                           rpb_y, rpb_x, rpb_q_offset, grid_h, grid_w);
    } else if (Sq >= 64 && Sk >= 64 && D == 64) {
        dim3 grid((Sq + WMHA_BR - 1) / WMHA_BR, H);
        hipLaunchKernelGGL((mha_wmma_f16_kernel<64, true>), grid, dim3(128), 0, stream,
                           Q, K, V, Out, Sq, Sk, H, scale, 0, nullptr, nullptr,
                           rpb_y, rpb_x, rpb_q_offset, grid_h, grid_w);
    }
}

}  // extern "C"
