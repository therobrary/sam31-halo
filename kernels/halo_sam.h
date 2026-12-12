#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct HaloSamVisionEngine HaloSamVisionEngine;
typedef struct HaloSamPvsEngine HaloSamPvsEngine;
typedef struct HaloPvsImageCache HaloPvsImageCache;
typedef struct HaloSamPcsEngine HaloSamPcsEngine;
typedef struct HaloGfCache HaloGfCache;

// --- Device Memory & Stream Helpers ---
void* halo_dev_malloc(size_t bytes);
void halo_dev_free(void* ptr);
void halo_memcpy_h2d(void* dst_dev, const void* src_host, size_t bytes, hipStream_t stream);
void halo_memcpy_d2h(void* dst_host, const void* src_dev, size_t bytes, hipStream_t stream);
void halo_memcpy_d2d(void* dst_dev, const void* src_dev, size_t bytes, hipStream_t stream);
void halo_stream_sync(hipStream_t stream);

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

void halo_w4a4_convrot_gemm_gelu_wht64_q4(
    const uint8_t* qa_rm,       // [M, K/2]
    const __half* sa,           // [M, K/64]
    const uint8_t* qw_swizzled, // [N, K/2]
    const __half* sw,           // [N, K/64]
    const __half* bias,         // [N] or nullptr
    uint8_t* qa_out,            // [M, N/2]
    __half* sa_out,             // [M, N/64]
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

void halo_apply_rope_qk_inplace_f16(
    __half* qkv,                // [H*W, 3*E] modified in place (Q and K)
    const float* freqs_cis,     // [seq_len, D/2, 2]
    int H, int W, int num_heads, int head_dim, int window_size, hipStream_t stream);

void halo_flash_attn_preroped_f16(
    const __half* qkv_roped,    // [H*W, 3*E]
    __half* out,                // [H*W, E]
    int H, int W, int num_heads, int head_dim, int window_size, hipStream_t stream);

void halo_flash_attn_preroped_wht64_q4_f16(
    const __half* qkv_roped,    // [H*W, 3*E]
    uint8_t* qa_out,            // [H*W, E/2]
    __half* sa_out,             // [H*W, E/64]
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

HaloGfCache* halo_gf_cache_create(void);
void halo_gf_cache_destroy(HaloGfCache* cache);
void halo_postprocess_mask_dev_crop(
    const float* mask_288_dev,
    HaloGfCache* gf_cache_opt,
    const uint8_t* rgb_dev,
    int orig_w, int orig_h,
    int use_guided_filter, int gf_radius, float gf_eps,
    float threshold,
    uint8_t* out_crop_u8_host,
    int* out_box_xyxy,  // [x0, y0, x1, y1], empty => all 0
    hipStream_t stream);
void halo_upsample_288_threshold_dev_crop(
    const float* mask_288_dev,
    int crop_w, int crop_h,
    float threshold,
    uint8_t* out_crop_u8_host,
    hipStream_t stream);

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

// --- Generic Head Ops (head_ops.hip) ---
void halo_mha_f16(
    const __half* Q, const __half* K, const __half* V, __half* Out,
    int Sq, int Sk, int H, int D, float scale, int causal,
    const uint8_t* key_pad_mask, const float* attn_bias_f32, hipStream_t stream);

void halo_mha_f16_sep_rpb(
    const __half* Q, const __half* K, const __half* V, __half* Out,
    int Sq, int Sk, int H, int D, float scale,
    const __half* rpb_y, const __half* rpb_x,
    int rpb_q_offset, int grid_h, int grid_w, hipStream_t stream);

void halo_conv2d_2x2_s2_f16(
    const float* x_f32_opt, const __half* x_f16_opt,
    const __half* w_oihw, const __half* b, __half* y_chw,
    int C_in, int C_out, int H_in, int W_in, hipStream_t stream);

void halo_groupnorm_relu_f16(
    const __half* x_chw, const __half* gamma, const __half* beta, __half* y_chw,
    int C, int HW, int num_groups, float eps, int apply_relu, hipStream_t stream);

void halo_nearest_upsample2x_add_f16(
    const __half* low_chw, const __half* skip_chw, __half* out_chw,
    int C, int H_low, int W_low, hipStream_t stream);

void halo_transpose_chw_to_hwc_f16(
    const __half* src_chw, __half* dst_hwc, int C, int HW, hipStream_t stream);

void halo_add_f16(const __half* a, const __half* b, __half* c, size_t n, hipStream_t stream);
void halo_broadcast_add_chw_f16(
    const __half* x_chw, const __half* vec_c, __half* y_chw, int C, int HW, hipStream_t stream);
void halo_relu_f16(const __half* x, __half* y, size_t n, hipStream_t stream);
void halo_sin_pos_enc_2d_f16(int H, int W, int C, __half* out_chw, hipStream_t stream);
void halo_mask_dot_chw_f32(
    const __half* q_emb, const __half* pix_chw, float* out_f32,
    int Q, int C, int HW, hipStream_t stream);
void halo_bilinear_resize_f32(
    const float* src, int src_w, int src_h, float* dst, int dst_w, int dst_h, hipStream_t stream);
void halo_threshold_f32_to_u8(
    const float* src, uint8_t* dst, int n, float threshold, hipStream_t stream);

// --- Native HIP PVS Clickable Segmentation Engine (pvs_engine.hip) ---
HaloSamPvsEngine* halo_pvs_create(const char* pvs_safetensors_path, int verbose);
void halo_pvs_destroy(HaloSamPvsEngine* eng);
HaloPvsImageCache* halo_pvs_cache_create(void);
void halo_pvs_cache_destroy(HaloPvsImageCache* cache);
int halo_pvs_prepare_image(
    HaloSamPvsEngine* eng, const HaloVisionOutputs* vis, HaloPvsImageCache* cache, hipStream_t stream);
int halo_pvs_decode(
    HaloSamPvsEngine* eng,
    const HaloPvsImageCache* cache,
    const float* points_xy_norm,
    const int* point_labels,
    int num_points,
    const float* box_xyxy_norm,
    const float* mask_in_288_host,
    int multimask_output,
    float* out_masks_288_host,
    float* out_iou_scores_host,
    int* out_num_masks,
    hipStream_t stream);
int halo_pvs_postprocess_mask(
    const float* mask_288_host,
    const uint8_t* rgb_dev,
    int orig_w, int orig_h,
    int use_guided_filter, int gf_radius, float gf_eps,
    float threshold,
    uint8_t* out_mask_u8_host,
    hipStream_t stream);
int halo_pvs_decode_dev(
    HaloSamPvsEngine* eng,
    const HaloPvsImageCache* cache,
    const float* points_xy_norm,
    const int* point_labels,
    int num_points,
    const float* box_xyxy_norm,
    const float* mask_in_288_host,
    int multimask_output,
    const float** out_masks_288_dev,
    int* out_chosen_indices_host,
    float* out_iou_scores_host,
    int* out_num_masks,
    hipStream_t stream);

// --- Native HIP PCS Text-Prompt Engine (pcs_engine.hip) ---
HaloSamPcsEngine* halo_pcs_create(const char* pcs_safetensors_path, int verbose);
void halo_pcs_destroy(HaloSamPcsEngine* eng);
int halo_pcs_encode_text(
    HaloSamPcsEngine* eng,
    const int32_t* token_ids_32,
    __half* out_text_32x256_dev,
    uint8_t* out_pad_mask_32_dev,
    hipStream_t stream);
int halo_pcs_decode(
    HaloSamPcsEngine* eng,
    const HaloVisionOutputs* vis,
    const __half* text_32x256_dev,
    const uint8_t* pad_mask_32_dev,
    float score_threshold,
    int max_dets,
    float* out_boxes_xyxy_norm_host,
    float* out_scores_host,
    float* out_masks_288_host,
    int* out_num_dets,
    hipStream_t stream);
int halo_pcs_decode_dev(
    HaloSamPcsEngine* eng,
    const HaloVisionOutputs* vis,
    const __half* text_32x256_dev,
    const uint8_t* pad_mask_32_dev,
    float score_threshold,
    int max_dets,
    float* out_boxes_xyxy_norm_host,
    float* out_scores_host,
    const float** out_masks_288_dev,
    int* out_num_dets,
    hipStream_t stream);

#ifdef __cplusplus
}
#endif
