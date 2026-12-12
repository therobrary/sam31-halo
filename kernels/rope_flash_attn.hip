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

__global__ __launch_bounds__(128)
void rope_flash_attn_kernel(
    const __half* __restrict__ qkv,
    const float* __restrict__ freqs_cis,
    __half* __restrict__ out,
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

    // Load Q [16, 64] into registers and apply 2D RoPE on the fly
    f16x16 q_frag[4];
    if (q_valid) {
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

    const float scale = 0.125f;  // 1 / sqrt(64)
    const int num_kv_blocks = (seq_len + BC - 1) / BC;

    for (int kv_blk = 0; kv_blk < num_kv_blocks; ++kv_blk) {
        // Cooperatively load K [BC, 64] (with RoPE) and V^T [64, BC] into LDS
        // 128 threads -> 2 threads per KV row (each handles 16 pairs = 32 halfs)
        const int kv_local = tid >> 1;      // 0..63
        const int half_row = tid & 1;       // 0 or 1 (0..31 or 32..63)
        const int kv_seq_idx = kv_blk * BC + kv_local;
        const bool kv_valid = (kv_seq_idx < seq_len);

        if (kv_valid) {
            const int kv_tok = map_token_index(win_idx, kv_seq_idx, W, window_size);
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
        } else {
            #pragma unroll
            for (int p = 0; p < 16; ++p) {
                int pair_idx = half_row * 16 + p;
                lds_K[kv_local][2 * pair_idx] = static_cast<_Float16>(0.0f);
                lds_K[kv_local][2 * pair_idx + 1] = static_cast<_Float16>(0.0f);
                lds_VT[2 * pair_idx][kv_local] = static_cast<_Float16>(0.0f);
                lds_VT[2 * pair_idx + 1][kv_local] = static_cast<_Float16>(0.0f);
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

        // Mask out-of-bounds KV columns & scale
        #pragma unroll
        for (int n_t = 0; n_t < 4; ++n_t) {
            int col_global = kv_blk * BC + n_t * 16 + lane_m16;
            bool col_ok = (col_global < seq_len);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                s_acc[n_t][r] = col_ok ? (s_acc[n_t][r] * scale) : -1e30f;
            }
        }

        // 2. Online softmax per row r=0..7 across half-wave lanes 0..15 / 16..31
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float m_loc = fmaxf(fmaxf(s_acc[0][r], s_acc[1][r]), fmaxf(s_acc[2][r], s_acc[3][r]));
            float m_blk = half_wave_max(m_loc);
            float m_new = fmaxf(m_row[r], m_blk);
            float alpha = expf(m_row[r] - m_new);

            #pragma unroll
            for (int d = 0; d < 4; ++d) {
                o_acc[d][r] *= alpha;
            }

            float p0 = expf(s_acc[0][r] - m_new);
            float p1 = expf(s_acc[1][r] - m_new);
            float p2 = expf(s_acc[2][r] - m_new);
            float p3 = expf(s_acc[3][r] - m_new);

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

    // Write normalized output [H*W, num_heads * 64]
    // Output element o_acc[d_t][r] corresponds to row (q_blk*64 + warp_id*16 + half_id + r*2), col (d_t*16 + lane_m16)
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        int seq_r = q_blk * BR + warp_id * 16 + half_id + r * 2;
        if (seq_r >= seq_len) continue;
        int tok_r = map_token_index(win_idx, seq_r, W, window_size);
        float inv_l = 1.0f / l_row[r];
        __half* out_ptr = out + static_cast<size_t>(tok_r) * E + head * HEAD_DIM;
        #pragma unroll
        for (int d_t = 0; d_t < 4; ++d_t) {
            out_ptr[d_t * 16 + lane_m16] = __float2half(o_acc[d_t][r] * inv_l);
        }
    }
}

}  // namespace

extern "C" {

void halo_rope_flash_attn_f16(
    const __half* qkv, const float* freqs_cis, __half* out,
    int H, int W, int num_heads, int head_dim, int window_size, hipStream_t stream) {
    (void)head_dim;  // fixed 64 for SAM 3.1 ViT-H/14
    int seq_len = (window_size > 0) ? (window_size * window_size) : (H * W);
    int num_win = (window_size > 0) ? ((H / window_size) * (W / window_size)) : 1;
    dim3 grid((seq_len + BR - 1) / BR, num_heads, num_win);
    hipLaunchKernelGGL(
        rope_flash_attn_kernel,
        grid, dim3(128), 0, stream,
        qkv, freqs_cis, out, H, W, num_heads, window_size);
}

}  // extern "C"
