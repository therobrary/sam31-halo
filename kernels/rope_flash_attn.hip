#include "halo_sam.h"
#include <cmath>

using f16x16 = _Float16 __attribute__((ext_vector_type(16)));
using f32x8 = float __attribute__((ext_vector_type(8)));

namespace {

constexpr int HEAD_DIM = 64;
constexpr int BR = 64;   // 4 warps x 16 rows
constexpr int BC = 64;   // 4 x 16 cols
constexpr int LDS_PAD = 68;  // 64 halfs + 4 halfs padding (8B aligned, zero bank conflicts)

__device__ __forceinline__ int map_token_index(int win_idx, int local_tok, int W, int window_size) {
    if (window_size <= 0) {
        return local_tok;
    }
    int n_win_x = W / window_size;
    int wy = win_idx / n_win_x;
    int wx = win_idx % n_win_x;
    int ly = local_tok / window_size;
    int lx = local_tok % window_size;
    return (wy * window_size + ly) * W + (wx * window_size + lx);
}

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

__global__ void apply_rope_qk_inplace_kernel(
    __half* __restrict__ qkv,
    const float* __restrict__ freqs_cis,
    int H, int W, int num_heads, int window_size) {
    const int tid = threadIdx.x;
    const int warp_in_blk = tid >> 5;
    const int pair = tid & 31;
    const int seq_idx = blockIdx.x * 8 + warp_in_blk;
    const int seq_len = (window_size > 0) ? (window_size * window_size) : (H * W);
    if (seq_idx >= seq_len) return;

    const int head = blockIdx.y;
    const int win_idx = blockIdx.z;
    const int E = num_heads * HEAD_DIM;
    const int stride_qkv = 3 * E;
    const int tok = map_token_index(win_idx, seq_idx, W, window_size);

    const float2 fc = reinterpret_cast<const float2*>(
        freqs_cis + static_cast<size_t>(seq_idx) * 32 * 2)[pair];

    half2* q_h2 = reinterpret_cast<half2*>(qkv + static_cast<size_t>(tok) * stride_qkv + head * HEAD_DIM);
    half2* k_h2 = reinterpret_cast<half2*>(qkv + static_cast<size_t>(tok) * stride_qkv + E + head * HEAD_DIM);

    float2 qv = __half22float2(q_h2[pair]);
    q_h2[pair] = __float22half2_rn(float2{qv.x * fc.x - qv.y * fc.y, qv.x * fc.y + qv.y * fc.x});

    float2 kv = __half22float2(k_h2[pair]);
    k_h2[pair] = __float22half2_rn(float2{kv.x * fc.x - kv.y * fc.y, kv.x * fc.y + kv.y * fc.x});
}

template <bool PRE_ROPED, bool FUSE_WHT64_Q4>
__global__ __launch_bounds__(128)
void rope_flash_attn_kernel(
    const __half* __restrict__ qkv,
    const float* __restrict__ freqs_cis,
    __half* __restrict__ out,
    uint8_t* __restrict__ qa_out,
    __half* __restrict__ sa_out,
    int H, int W, int num_heads, int window_size) {
    // grid.x = q_block (0..S/64-1), grid.y = head (0..num_heads-1), grid.z = win_idx
    const int q_blk = blockIdx.x;
    const int head = blockIdx.y;
    const int win_idx = blockIdx.z;

    const int seq_len = (window_size > 0) ? (window_size * window_size) : (H * W);
    const int E = num_heads * HEAD_DIM;  // 1024
    const int stride_qkv = 3 * E;        // 3072

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;  // 0..3
    const int lane = tid & 31;
    const int lane_m16 = lane & 15;
    const int half_id = lane >> 4;  // 0 or 1

    const int q_row_local = warp_id * 16 + lane_m16;
    const int q_seq_idx = q_blk * BR + q_row_local;
    const bool q_valid = (q_seq_idx < seq_len);
    const int q_tok = q_valid ? map_token_index(win_idx, q_seq_idx, W, window_size) : 0;

    // Load Q [16, 64] into registers (and apply 2D RoPE on the fly if !PRE_ROPED)
    f16x16 q_frag[4];
    if (q_valid) {
        if constexpr (PRE_ROPED) {
            const uint4* q_u4 = reinterpret_cast<const uint4*>(
                qkv + static_cast<size_t>(q_tok) * stride_qkv + head * HEAD_DIM);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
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
            const __half* q_ptr = qkv + static_cast<size_t>(q_tok) * stride_qkv + head * HEAD_DIM;
            const float2* f_ptr = reinterpret_cast<const float2*>(freqs_cis + static_cast<size_t>(q_seq_idx) * 32 * 2);
            const half2* q_h2 = reinterpret_cast<const half2*>(q_ptr);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                #pragma unroll
                for (int p = 0; p < 8; ++p) {
                    int pair_idx = c * 8 + p;
                    float2 qv = __half22float2(q_h2[pair_idx]);
                    float2 fc = f_ptr[pair_idx];
                    q_frag[c][2 * p]     = static_cast<_Float16>(qv.x * fc.x - qv.y * fc.y);
                    q_frag[c][2 * p + 1] = static_cast<_Float16>(qv.x * fc.y + qv.y * fc.x);
                }
            }
        }
    } else {
        #pragma unroll
        for (int c = 0; c < 4; ++c)
            #pragma unroll
            for (int d = 0; d < 16; ++d)
                q_frag[c][d] = static_cast<_Float16>(0.0f);
    }

    __shared__ _Float16 lds_K[BC][LDS_PAD];
    __shared__ _Float16 lds_VT[HEAD_DIM][LDS_PAD];
    __shared__ _Float16 lds_P[4][16 * LDS_PAD];

    f32x8 o_acc[4];
    #pragma unroll
    for (int d = 0; d < 4; ++d)
        o_acc[d] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    float m_row[8];
    float l_row[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        m_row[r] = -1e30f;
        l_row[r] = 0.0f;
    }

    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float SCALE_LOG2 = 0.125f * LOG2E;  // (1 / sqrt(64)) * log2(e)
    const int num_kv_blocks = (seq_len + BC - 1) / BC;

    for (int kv_blk = 0; kv_blk < num_kv_blocks; ++kv_blk) {
        const int kv_local = tid >> 1;      // 0..63
        const int half_row = tid & 1;       // 0 or 1
        const int kv_seq_idx = kv_blk * BC + kv_local;
        const bool kv_valid = (kv_seq_idx < seq_len);

        if (kv_valid) {
            const int kv_tok = map_token_index(win_idx, kv_seq_idx, W, window_size);
            if constexpr (PRE_ROPED) {
                const uint4* k_u4 = reinterpret_cast<const uint4*>(
                    qkv + static_cast<size_t>(kv_tok) * stride_qkv + E + head * HEAD_DIM);
                const uint4* v_u4 = reinterpret_cast<const uint4*>(
                    qkv + static_cast<size_t>(kv_tok) * stride_qkv + 2 * E + head * HEAD_DIM);
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    int u4_idx = half_row * 4 + t;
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
            } else {
                const half2* k_h2 = reinterpret_cast<const half2*>(
                    qkv + static_cast<size_t>(kv_tok) * stride_qkv + E + head * HEAD_DIM);
                const half2* v_h2 = reinterpret_cast<const half2*>(
                    qkv + static_cast<size_t>(kv_tok) * stride_qkv + 2 * E + head * HEAD_DIM);
                const float2* f_ptr = reinterpret_cast<const float2*>(
                    freqs_cis + static_cast<size_t>(kv_seq_idx) * 32 * 2);

                #pragma unroll
                for (int p = 0; p < 16; ++p) {
                    int pair_idx = half_row * 16 + p;
                    float2 kv = __half22float2(k_h2[pair_idx]);
                    float2 fc = f_ptr[pair_idx];
                    lds_K[kv_local][2 * pair_idx]     = static_cast<_Float16>(kv.x * fc.x - kv.y * fc.y);
                    lds_K[kv_local][2 * pair_idx + 1] = static_cast<_Float16>(kv.x * fc.y + kv.y * fc.x);

                    half2 vv = v_h2[pair_idx];
                    lds_VT[2 * pair_idx][kv_local]     = static_cast<_Float16>(vv.x);
                    lds_VT[2 * pair_idx + 1][kv_local] = static_cast<_Float16>(vv.y);
                }
            }
        } else {
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                int u4_idx = half_row * 4 + t;
                uint2* k_lds_u2 = reinterpret_cast<uint2*>(&lds_K[kv_local][u4_idx * 8]);
                k_lds_u2[0] = uint2{0u, 0u};
                k_lds_u2[1] = uint2{0u, 0u};
                #pragma unroll
                for (int d = 0; d < 8; ++d) {
                    lds_VT[u4_idx * 8 + d][kv_local] = static_cast<_Float16>(0.0f);
                }
            }
        }
        __syncthreads();

        // 1. S = Q @ K^T -> 4 tiles of [16, 16] per warp
        f32x8 s_acc[4];
        #pragma unroll
        for (int n_t = 0; n_t < 4; ++n_t)
            s_acc[n_t] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        #pragma unroll
        for (int n_t = 0; n_t < 4; ++n_t) {
            int k_row = n_t * 16 + lane_m16;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                f16x16 k_frag = *reinterpret_cast<const f16x16*>(&lds_K[k_row][c * 16]);
                s_acc[n_t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q_frag[c], k_frag, s_acc[n_t]);
            }
        }

        // Mask out-of-bounds KV columns & scale (in log2 domain)
        #pragma unroll
        for (int n_t = 0; n_t < 4; ++n_t) {
            int col_global = kv_blk * BC + n_t * 16 + lane_m16;
            bool col_ok = (col_global < seq_len);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                s_acc[n_t][r] = col_ok ? (s_acc[n_t][r] * SCALE_LOG2) : -1e30f;
            }
        }

        // 2. Online softmax per row r=0..7 across half-wave lanes 0..15 / 16..31
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float m_loc = fmaxf(fmaxf(s_acc[0][r], s_acc[1][r]), fmaxf(s_acc[2][r], s_acc[3][r]));
            float m_blk = half_wave_max(m_loc);
            float m_new = fmaxf(m_row[r], m_blk);
            float alpha = exp2f(m_row[r] - m_new);

            #pragma unroll
            for (int d = 0; d < 4; ++d) {
                o_acc[d][r] *= alpha;
            }

            float p0 = exp2f(s_acc[0][r] - m_new);
            float p1 = exp2f(s_acc[1][r] - m_new);
            float p2 = exp2f(s_acc[2][r] - m_new);
            float p3 = exp2f(s_acc[3][r] - m_new);

            l_row[r] = l_row[r] * alpha + half_wave_sum(p0 + p1 + p2 + p3);
            m_row[r] = m_new;

            int p_row = half_id + r * 2;
            lds_P[warp_id][p_row * LDS_PAD + 0 * 16 + lane_m16] = static_cast<_Float16>(p0);
            lds_P[warp_id][p_row * LDS_PAD + 1 * 16 + lane_m16] = static_cast<_Float16>(p1);
            lds_P[warp_id][p_row * LDS_PAD + 2 * 16 + lane_m16] = static_cast<_Float16>(p2);
            lds_P[warp_id][p_row * LDS_PAD + 3 * 16 + lane_m16] = static_cast<_Float16>(p3);
        }
        asm volatile("" ::: "memory");

        // 3. O += P @ V -> 4 tiles of [16, 16] along D=64
        #pragma unroll
        for (int c_kv = 0; c_kv < 4; ++c_kv) {
            f16x16 p_frag = *reinterpret_cast<const f16x16*>(&lds_P[warp_id][lane_m16 * LDS_PAD + c_kv * 16]);
            #pragma unroll
            for (int d_t = 0; d_t < 4; ++d_t) {
                int v_col = d_t * 16 + lane_m16;
                f16x16 v_frag = *reinterpret_cast<const f16x16*>(&lds_VT[v_col][c_kv * 16]);
                o_acc[d_t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p_frag, v_frag, o_acc[d_t]);
            }
        }
        __syncthreads();
    }

    // Write normalized output (or fused WHT64 + INT4 quant into qa_out / sa_out)
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        int seq_r = q_blk * BR + warp_id * 16 + half_id + r * 2;
        bool r_valid = (seq_r < seq_len);
        float inv_l = (r_valid && l_row[r] > 0.0f) ? (1.0f / l_row[r]) : 0.0f;

        if constexpr (FUSE_WHT64_Q4) {
            float v0 = __half2float(__float2half(o_acc[0][r] * inv_l));
            float v1 = __half2float(__float2half(o_acc[1][r] * inv_l));
            float v2 = __half2float(__float2half(o_acc[2][r] * inv_l));
            float v3 = __half2float(__float2half(o_acc[3][r] * inv_l));

            float a0 = v0 + v1;
            float a1 = v0 - v1;
            float a2 = v2 + v3;
            float a3 = v2 - v3;
            v0 = a0 + a2;
            v2 = a0 - a2;
            v1 = a1 + a3;
            v3 = a1 - a3;

            #pragma unroll
            for (int delta = 1; delta <= 8; delta <<= 1) {
                bool upper = (lane_m16 & delta) != 0;
                float o0 = __shfl_xor(v0, delta, 32);
                float o1 = __shfl_xor(v1, delta, 32);
                float o2 = __shfl_xor(v2, delta, 32);
                float o3 = __shfl_xor(v3, delta, 32);
                v0 = upper ? (o0 - v0) : (v0 + o0);
                v1 = upper ? (o1 - v1) : (v1 + o1);
                v2 = upper ? (o2 - v2) : (v2 + o2);
                v3 = upper ? (o3 - v3) : (v3 + o3);
            }
            v0 *= 0.125f;
            v1 *= 0.125f;
            v2 *= 0.125f;
            v3 *= 0.125f;

            float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            #pragma unroll
            for (int delta = 8; delta >= 1; delta >>= 1) {
                amax = fmaxf(amax, __shfl_xor(amax, delta, 32));
            }
            float scale = fmaxf(amax, 1e-8f) / 7.0f;
            float inv_scale = 1.0f / scale;

            int q0 = max(-8, min(7, static_cast<int>(rintf(v0 * inv_scale))));
            int q1 = max(-8, min(7, static_cast<int>(rintf(v1 * inv_scale))));
            int q2 = max(-8, min(7, static_cast<int>(rintf(v2 * inv_scale))));
            int q3 = max(-8, min(7, static_cast<int>(rintf(v3 * inv_scale))));

            int p0 = __shfl_xor(q0, 1, 32);
            int p1 = __shfl_xor(q1, 1, 32);
            int p2 = __shfl_xor(q2, 1, 32);
            int p3 = __shfl_xor(q3, 1, 32);

            if (r_valid && (lane_m16 & 1) == 0) {
                int tok_r = map_token_index(win_idx, seq_r, W, window_size);
                int pair_col = lane_m16 >> 1;
                uint8_t* q_grp = qa_out + static_cast<size_t>(tok_r) * (E >> 1) + head * 32;
                q_grp[0 * 8 + pair_col] = static_cast<uint8_t>((q0 & 0x0F) | ((p0 & 0x0F) << 4));
                q_grp[1 * 8 + pair_col] = static_cast<uint8_t>((q1 & 0x0F) | ((p1 & 0x0F) << 4));
                q_grp[2 * 8 + pair_col] = static_cast<uint8_t>((q2 & 0x0F) | ((p2 & 0x0F) << 4));
                q_grp[3 * 8 + pair_col] = static_cast<uint8_t>((q3 & 0x0F) | ((p3 & 0x0F) << 4));
                if (lane_m16 == 0) {
                    sa_out[static_cast<size_t>(tok_r) * (E >> 6) + head] = __float2half(scale);
                }
            }
        } else if (r_valid) {
            int tok_r = map_token_index(win_idx, seq_r, W, window_size);
            __half* out_ptr = out + static_cast<size_t>(tok_r) * E + head * HEAD_DIM;
            #pragma unroll
            for (int d_t = 0; d_t < 4; ++d_t) {
                out_ptr[d_t * 16 + lane_m16] = __float2half(o_acc[d_t][r] * inv_l);
            }
        }
    }
}

}  // namespace

extern "C" {

void halo_rope_flash_attn_f16(
    const __half* qkv, const float* freqs_cis, __half* out,
    int H, int W, int num_heads, int head_dim, int window_size, hipStream_t stream) {
    (void)head_dim;
    int seq_len = (window_size > 0) ? (window_size * window_size) : (H * W);
    int num_win = (window_size > 0) ? ((H / window_size) * (W / window_size)) : 1;
    dim3 grid((seq_len + BR - 1) / BR, num_heads, num_win);
    hipLaunchKernelGGL(
        (rope_flash_attn_kernel<false, false>),
        grid, dim3(128), 0, stream,
        qkv, freqs_cis, out, nullptr, nullptr, H, W, num_heads, window_size);
}

void halo_apply_rope_qk_inplace_f16(
    __half* qkv, const float* freqs_cis,
    int H, int W, int num_heads, int head_dim, int window_size, hipStream_t stream) {
    (void)head_dim;
    int seq_len = (window_size > 0) ? (window_size * window_size) : (H * W);
    int num_win = (window_size > 0) ? ((H / window_size) * (W / window_size)) : 1;
    dim3 grid((seq_len + 7) / 8, num_heads, num_win);
    hipLaunchKernelGGL(
        apply_rope_qk_inplace_kernel,
        grid, dim3(256), 0, stream,
        qkv, freqs_cis, H, W, num_heads, window_size);
}

void halo_flash_attn_preroped_f16(
    const __half* qkv_roped, __half* out,
    int H, int W, int num_heads, int head_dim, int window_size, hipStream_t stream) {
    (void)head_dim;
    int seq_len = (window_size > 0) ? (window_size * window_size) : (H * W);
    int num_win = (window_size > 0) ? ((H / window_size) * (W / window_size)) : 1;
    dim3 grid((seq_len + BR - 1) / BR, num_heads, num_win);
    hipLaunchKernelGGL(
        (rope_flash_attn_kernel<true, false>),
        grid, dim3(128), 0, stream,
        qkv_roped, nullptr, out, nullptr, nullptr, H, W, num_heads, window_size);
}

void halo_flash_attn_preroped_wht64_q4_f16(
    const __half* qkv_roped, uint8_t* qa_out, __half* sa_out,
    int H, int W, int num_heads, int head_dim, int window_size, hipStream_t stream) {
    (void)head_dim;
    int seq_len = (window_size > 0) ? (window_size * window_size) : (H * W);
    int num_win = (window_size > 0) ? ((H / window_size) * (W / window_size)) : 1;
    dim3 grid((seq_len + BR - 1) / BR, num_heads, num_win);
    hipLaunchKernelGGL(
        (rope_flash_attn_kernel<true, true>),
        grid, dim3(128), 0, stream,
        qkv_roped, nullptr, nullptr, qa_out, sa_out, H, W, num_heads, window_size);
}

}  // extern "C"
