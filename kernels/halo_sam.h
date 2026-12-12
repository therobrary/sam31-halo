#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct HaloSamVisionEngine HaloSamVisionEngine;

// --- Kernel 1: Fused LayerNorm/GELU + WHT64 + INT4 Quantization ---
void halo_fused_layernorm_wht64_q4(
    const __half* x,       // [M, K]
    const __half* gamma,   // [K]
    const __half* beta,    // [K]
    uint8_t* q_out,        // [M, K/2]
    __half* scales_out,    // [M, K/64]
    int M, int K, float eps, hipStream_t stream);

void halo_fused_gelu_wht64_q4(
    const __half* x,       // [M, K]
    uint8_t* q_out,        // [M, K/2]
    __half* scales_out,    // [M, K/64]
    int M, int K, hipStream_t stream);

void halo_fused_wht64_q4(
    const __half* x,       // [M, K]
    uint8_t* q_out,        // [M, K/2]
    __half* scales_out,    // [M, K/64]
    int M, int K, hipStream_t stream);

void halo_layernorm_fp16(
    const __half* x,       // [M, K]
    const __half* gamma,   // [K]
    const __half* beta,    // [K]
    __half* y_out,         // [M, K]
    int M, int K, float eps, hipStream_t stream);

void halo_gelu_fp16(
    const __half* x,       // [N]
    __half* y_out,         // [N]
    int N, hipStream_t stream);

// --- Kernel 2: W4A4 Per-Group ConvRot GEMM (v_wmma_i32_16x16x16_iu4_w32) ---
// Pre-swizzle row-major packed uint8 [N, K/2] -> tile-packed [N/16, K/64, 16, 32] uint8
void halo_swizzle_w4_weights(
    const uint8_t* qweight_rm,  // [N, K/2]
    uint8_t* qweight_swizzled,  // [N * K / 2]
    int N, int K, hipStream_t stream);

// Y[M, N] = sum_g (QA[M, g, 64] @ QW_swiz[N, g, 64]^T) * (SA[M, g] * SW[N, g]) + bias[N] + residual[M, N]
void halo_w4a4_convrot_gemm_f16(
    const uint8_t* qa_rm,       // [M, K/2] row-major packed int4
    const __half* sa,           // [M, K/64]
    const uint8_t* qw_swizzled, // swizzled [N, K/2]
    const __half* sw,           // [N, K/64]
    const __half* bias,         // [N] or nullptr
    const __half* residual,     // [M, N] or nullptr
    __half* y_out,              // [M, N]
    int M, int N, int K, hipStream_t stream);

// FP16 GEMM wrapper via hipBLASLt with optional bias & residual add
void halo_fp16_gemm_init(void);
void halo_fp16_gemm_shutdown(void);
void halo_fp16_gemm_bias_res(
    const __half* A,            // [M, K] row-major
    const __half* B_T,          // [N, K] row-major (weight)
    const __half* bias,         // [N] or nullptr
    const __half* residual,     // [M, N] or nullptr
    __half* C,                  // [M, N] row-major
    int M, int N, int K, hipStream_t stream);

// --- Kernel 3: Fused 2D-RoPE + Window/Global FlashAttention-2 ---
void halo_rope_flash_attn_f16(
    const __half* qkv,          // [H*W, 3*E] = [5184, 3072]
    const float* freqs_cis,     // [seq_len, D/2, 2] real/imag (window: 576, global: 5184)
    __half* out,                // [H*W, E] = [5184, 1024]
    int H, int W, int num_heads, int head_dim, int window_size, hipStream_t stream);

// --- Kernel 4: Vision Ops (Resize/Crop, PatchEmbed, FPN, Guided Filter) ---
void halo_crop_resize_norm_rgb_u8(
    const uint8_t* src_rgb, int src_w, int src_h,
    int crop_x0, int crop_y0, int crop_x1, int crop_y1,
    __half* dst_chw, int dst_w, int dst_h, hipStream_t stream);

void halo_im2col_patch14_f16(
    const __half* src_chw, int H, int W,
    __half* col_out, hipStream_t stream);  // [5184, 588]

void halo_add_tiled_pos_embed_f16(
    __half* x,                  // [H*W, C]
    const __half* pos_embed,    // [1, 1+24*24, C] or [577, C]
    int H, int W, int C, int pretrain_grid, int has_cls_token, hipStream_t stream);

void halo_transpose_hwc_to_chw_f16(
    const __half* src_hwc, __half* dst_chw, int HW, int C, hipStream_t stream);

void halo_dconv_2x2_prepack_w_f16(
    const __half* w_src, __half* w_re, int C_in, int C_out, hipStream_t stream);

void halo_dconv_2x2_gelu_ws_f16(
    const __half* x_chw, const __half* w_re, const __half* b,
    __half* y_chw, __half* gemm_ws,
    int C_in, int H_in, int W_in, int C_out, int apply_gelu, hipStream_t stream);

void halo_dconv_2x2_gelu_f16(
    const __half* x_chw, const __half* w, const __half* b,
    __half* y_chw, int C_in, int H_in, int W_in, int C_out, int apply_gelu, hipStream_t stream);

void halo_layernorm2d_f16(
    const __half* x_chw, const __half* gamma, const __half* beta,
    __half* y_chw, int C, int H, int W, float eps, hipStream_t stream);

void halo_conv2d_1x1_chw_f16(
    const __half* x_chw, const __half* w_oi, const __half* b,
    __half* y_chw, int C_in, int C_out, int H, int W, hipStream_t stream);

void halo_conv2d_3x3_chw_f16(
    const __half* x_chw, const __half* w_oihw, const __half* b,
    __half* y_chw, __half* col_workspace, int C_in, int C_out, int H, int W, hipStream_t stream);

void halo_fast_guided_filter_u8(
    const uint8_t* guide_rgb, const float* mask_logits,
    float* refined_logits, float* workspace,
    int W, int H, int radius, float eps, hipStream_t stream);

// --- End-to-End ViT-H/14 + Dual-FPN Vision Engine ---
typedef struct {
    __half* pcs_fpn[3];   // [256, 288, 288], [256, 144, 144], [256, 72, 72]
    __half* pvs_fpn[3];   // [256, 288, 288], [256, 144, 144], [256, 72, 72] (pre-conv_s0/s1)
} HaloVisionOutputs;

HaloSamVisionEngine* halo_vision_create(const char* vision_safetensors_path, int verbose);
void halo_vision_destroy(HaloSamVisionEngine* eng);
int halo_vision_is_hybrid(const HaloSamVisionEngine* eng);
int halo_vision_group_size(const HaloSamVisionEngine* eng);
int halo_vision_encode_rgb_u8(
    HaloSamVisionEngine* eng,
    const uint8_t* rgb_host_or_dev, int src_w, int src_h,
    int crop_x0, int crop_y0, int crop_x1, int crop_y1,
    int need_pcs, int need_pvs,
    HaloVisionOutputs* out,
    hipStream_t stream);

#ifdef __cplusplus
}
#endif
