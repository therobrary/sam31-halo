#include "halo_sam.h"
#include "safetensors_io.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#define HIP_CHECK HALO_HIP_CHECK

namespace {

struct TwAttnWeights {
    int in_dim = 256, inner_dim = 256, kv_dim = 256;
    __half *q_w = nullptr, *q_b = nullptr;
    __half *k_w = nullptr, *k_b = nullptr;
    __half *v_w = nullptr, *v_b = nullptr;
    __half *o_w = nullptr, *o_b = nullptr;
};

struct TwBlockWeights {
    TwAttnWeights self_attn;
    TwAttnWeights cross_t2i;
    TwAttnWeights cross_i2t;
    __half *norm1_w = nullptr, *norm1_b = nullptr;
    __half *norm2_w = nullptr, *norm2_b = nullptr;
    __half *norm3_w = nullptr, *norm3_b = nullptr;
    __half *norm4_w = nullptr, *norm4_b = nullptr;
    __half *mlp_w1 = nullptr, *mlp_b1 = nullptr;
    __half *mlp_w2 = nullptr, *mlp_b2 = nullptr;
};

struct Mlp3Weights {
    __half *w0 = nullptr, *b0 = nullptr;
    __half *w1 = nullptr, *b1 = nullptr;
    __half *w2 = nullptr, *b2 = nullptr;
};

static TwAttnWeights load_tw_attn(
    std::vector<void*>& owned, const HaloStFile& st, const std::string& pfx,
    int q_in, int kv_in, int inner) {
    TwAttnWeights a;
    a.in_dim = q_in;
    a.kv_dim = kv_in;
    a.inner_dim = inner;
    a.q_w = st.upload<__half>(owned, pfx + ".q_proj.weight");
    a.q_b = st.upload<__half>(owned, pfx + ".q_proj.bias");
    a.k_w = st.upload<__half>(owned, pfx + ".k_proj.weight");
    a.k_b = st.upload<__half>(owned, pfx + ".k_proj.bias");
    a.v_w = st.upload<__half>(owned, pfx + ".v_proj.weight");
    a.v_b = st.upload<__half>(owned, pfx + ".v_proj.bias");
    a.o_w = st.upload<__half>(owned, pfx + ".out_proj.weight");
    a.o_b = st.upload<__half>(owned, pfx + ".out_proj.bias");
    return a;
}

static Mlp3Weights load_mlp3(std::vector<void*>& owned, const HaloStFile& st, const std::string& pfx) {
    Mlp3Weights m;
    m.w0 = st.upload<__half>(owned, pfx + ".layers.0.weight");
    m.b0 = st.upload<__half>(owned, pfx + ".layers.0.bias");
    m.w1 = st.upload<__half>(owned, pfx + ".layers.1.weight");
    m.b1 = st.upload<__half>(owned, pfx + ".layers.1.bias");
    m.w2 = st.upload<__half>(owned, pfx + ".layers.2.weight");
    m.b2 = st.upload<__half>(owned, pfx + ".layers.2.bias");
    return m;
}

static __half* load_prepack_dconv(
    std::vector<void*>& owned, const HaloStFile& st, const std::string& w_key, int c_in, int c_out) {
    size_t cnt = static_cast<size_t>(c_in) * c_out * 4;
    __half* d_raw = nullptr;
    HIP_CHECK(hipMalloc(&d_raw, cnt * sizeof(__half)));
    HIP_CHECK(hipMemcpy(d_raw, st.data_base + st.meta.at(w_key).off0, cnt * sizeof(__half), hipMemcpyHostToDevice));
    __half* d_re = nullptr;
    HIP_CHECK(hipMalloc(&d_re, cnt * sizeof(__half)));
    halo_dconv_2x2_prepack_w_f16(d_raw, d_re, c_in, c_out, 0);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipFree(d_raw));
    owned.push_back(d_re);
    return d_re;
}

__global__ void broadcast_vec_hwc_kernel(const __half* __restrict__ vec, __half* __restrict__ out, int HW, int C) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= HW * C) return;
    out[idx] = vec[idx % C];
}

__global__ void build_pvs_dense_pe_kernel(const __half* __restrict__ gauss_2x128, __half* __restrict__ pe_chw) {
    int HW = 72 * 72;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= HW) return;
    int y = idx / 72;
    int x = idx % 72;
    float nx = 2.0f * ((x + 0.5f) / 72.0f) - 1.0f;
    float ny = 2.0f * ((y + 0.5f) / 72.0f) - 1.0f;
    const float two_pi = 6.28318530717958647692f;
    for (int j = 0; j < 128; ++j) {
        float gx = __half2float(gauss_2x128[j]);
        float gy = __half2float(gauss_2x128[128 + j]);
        float val = (nx * gx + ny * gy) * two_pi;
        pe_chw[static_cast<size_t>(j) * HW + idx] = __float2half(sinf(val));
        pe_chw[static_cast<size_t>(128 + j) * HW + idx] = __float2half(cosf(val));
    }
}

__global__ void copy_toks_kernel(const __half* __restrict__ src, __half* __restrict__ dst, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) dst[idx] = src[idx];
}

__global__ void pvs_stability_0_kernel(const float* __restrict__ m0, int* __restrict__ out_counts) {
    __shared__ int s_i[256], s_u[256];
    int tid = threadIdx.x;
    int li = 0, lu = 0;
    constexpr int PIX = 288 * 288;
    for (int p = tid; p < PIX; p += 256) {
        float v = m0[p];
        if (v > 0.05f) ++li;
        if (v > -0.05f) ++lu;
    }
    s_i[tid] = li;
    s_u[tid] = lu;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            s_i[tid] += s_i[tid + s];
            s_u[tid] += s_u[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_counts[0] = s_i[0];
        out_counts[1] = s_u[0];
    }
}

// Persistent lazy buffer for zero-malloc postprocessing
struct PostprocWorkspace {
    std::mutex mu;
    float* mask_288_dev = nullptr;
    float* mask_full_dev = nullptr;
    float* gf_out_dev = nullptr;
    float* gf_ws_dev = nullptr;
    uint8_t* mask_u8_dev = nullptr;
    size_t max_pixels = 0;

    void ensure(size_t pixels) {
        if (!mask_288_dev) {
            HIP_CHECK(hipMalloc(&mask_288_dev, 288ULL * 288 * sizeof(float)));
        }
        if (pixels > max_pixels) {
            if (mask_full_dev) (void)hipFree(mask_full_dev);
            if (gf_out_dev) (void)hipFree(gf_out_dev);
            if (gf_ws_dev) (void)hipFree(gf_ws_dev);
            if (mask_u8_dev) (void)hipFree(mask_u8_dev);
            HIP_CHECK(hipMalloc(&mask_full_dev, pixels * sizeof(float)));
            HIP_CHECK(hipMalloc(&gf_out_dev, pixels * sizeof(float)));
            HIP_CHECK(hipMalloc(&gf_ws_dev, 10ULL * pixels * sizeof(float)));
            HIP_CHECK(hipMalloc(&mask_u8_dev, pixels));
            max_pixels = pixels;
        }
    }
};

static PostprocWorkspace g_pp;

}  // namespace

struct HaloPvsImageCache {
    __half* embed_chw = nullptr;  // [256, 72, 72]
    __half* s0_chw = nullptr;     // [32, 288, 288]
    __half* s1_chw = nullptr;     // [64, 144, 144]
    int valid = 0;
};

struct HaloSamPvsEngine {
    std::vector<void*> owned;

    __half* no_mem_embed = nullptr;    // [256]
    __half* conv_s0_w = nullptr;       // [32, 256]
    __half* conv_s0_b = nullptr;       // [32]
    __half* conv_s1_w = nullptr;       // [64, 256]
    __half* conv_s1_b = nullptr;       // [64]

    std::vector<__half> gauss_host;    // [256]
    std::vector<__half> pt_embed_host[4];
    std::vector<__half> not_pt_host;
    __half* gauss_dev = nullptr;
    __half* no_mask_embed = nullptr;   // [256]
    __half* md_w0 = nullptr; __half* md_b0 = nullptr;
    __half* md_n1_w = nullptr; __half* md_n1_b = nullptr;
    __half* md_w3 = nullptr; __half* md_b3 = nullptr;
    __half* md_n4_w = nullptr; __half* md_n4_b = nullptr;
    __half* md_w6 = nullptr; __half* md_b6 = nullptr;

    __half* out_tokens_6 = nullptr;    // [6, 256]: obj_score(1), iou(1), mask(4)
    TwBlockWeights tw_layers[2];
    TwAttnWeights final_t2i;
    __half *norm_final_w = nullptr, *norm_final_b = nullptr;

    __half *up0_w_re = nullptr, *up0_b = nullptr;
    __half *up1_w = nullptr, *up1_b = nullptr;
    __half *up3_w_re = nullptr, *up3_b = nullptr;

    Mlp3Weights hyper_mlps[4];
    Mlp3Weights iou_head;

    // Precomputed [5184, 256] PE & static scratch workspace
    __half* dense_pe_chw = nullptr;    // [256, 72, 72]
    __half* dense_pe_hwc = nullptr;    // [5184, 256]
    __half* src_chw = nullptr;         // [256, 72, 72]
    __half* keys_hwc = nullptr;        // [5184, 256]
    __half* keys_pe_tmp = nullptr;     // [5184, 256]
    __half* queries_pe = nullptr;      // [64, 256]
    __half* queries_a = nullptr;       // [64, 256]
    __half* queries_b = nullptr;       // [64, 256]
    __half* q_tok = nullptr;           // [64, 256]
    __half* k_tok = nullptr;           // [64, 256]
    __half* v_tok = nullptr;           // [64, 256]
    __half* attn_tok = nullptr;        // [64, 256]
    __half* q_img = nullptr;           // [5184, 256]
    __half* k_img = nullptr;           // [5184, 256]
    __half* v_img = nullptr;           // [5184, 256]
    __half* attn_img = nullptr;        // [5184, 256]
    __half* mlp_hid = nullptr;         // [64, 2048]
    __half* up_tmp0 = nullptr;         // [64, 144, 144]
    __half* up_tmp1 = nullptr;         // [32, 288, 288]
    __half* dconv_ws = nullptr;        // [4*64, 144*144]
    __half* md_tmp0 = nullptr;         // [4, 144, 144]
    __half* md_tmp1 = nullptr;         // [16, 72, 72]
    __half* md_tmp2 = nullptr;         // [256, 72, 72]
    float* mask_in_dev = nullptr;      // [288, 288]
    __half* hyper_embs = nullptr;      // [4, 32]
    __half* iou_hid = nullptr;         // [256]
    __half* iou_hid2 = nullptr;        // [256]
    __half* iou_out = nullptr;         // [4]
    float* masks_out_dev = nullptr;    // [4, 288, 288]
    int* stab_counts_dev = nullptr;    // [2]

    ~HaloSamPvsEngine() {
        for (void* p : owned) (void)hipFree(p);
        owned.clear();
    }
};

namespace {

static void run_tw_attn(
    const TwAttnWeights& aw,
    const __half* q_in, const __half* k_in, const __half* v_in,
    __half* q_proj_buf, __half* k_proj_buf, __half* v_proj_buf, __half* attn_buf,
    __half* residual_opt, __half* out_buf,
    int Sq, int Sk, int num_heads, hipStream_t stream) {
    int D = aw.inner_dim / num_heads;
    halo_fp16_gemm_bias_res(q_in, aw.q_w, aw.q_b, nullptr, q_proj_buf, Sq, aw.inner_dim, aw.in_dim, stream);
    halo_fp16_gemm_bias_res(k_in, aw.k_w, aw.k_b, nullptr, k_proj_buf, Sk, aw.inner_dim, aw.kv_dim, stream);
    halo_fp16_gemm_bias_res(v_in, aw.v_w, aw.v_b, nullptr, v_proj_buf, Sk, aw.inner_dim, aw.kv_dim, stream);
    halo_mha_f16(q_proj_buf, k_proj_buf, v_proj_buf, attn_buf, Sq, Sk, num_heads, D,
                 1.0f / sqrtf(static_cast<float>(D)), 0, nullptr, nullptr, stream);
    halo_fp16_gemm_bias_res(attn_buf, aw.o_w, aw.o_b, residual_opt, out_buf, Sq, aw.in_dim, aw.inner_dim, stream);
}

static void run_mlp3_relu(
    const Mlp3Weights& m, const __half* x, __half* hid_a, __half* hid_b, __half* out,
    int M, int out_dim, hipStream_t stream) {
    halo_fp16_gemm_bias_res(x, m.w0, m.b0, nullptr, hid_a, M, 256, 256, stream);
    halo_relu_f16(hid_a, hid_a, static_cast<size_t>(M) * 256, stream);
    halo_fp16_gemm_bias_res(hid_a, m.w1, m.b1, nullptr, hid_b, M, 256, 256, stream);
    halo_relu_f16(hid_b, hid_b, static_cast<size_t>(M) * 256, stream);
    halo_fp16_gemm_bias_res(hid_b, m.w2, m.b2, nullptr, out, M, out_dim, 256, stream);
}

static void append_token_embed(
    const HaloSamPvsEngine* eng, float px_norm, float py_norm, int label, std::vector<__half>& dst) {
    size_t off = dst.size();
    dst.resize(off + 256);
    if (label == -1) {
        std::memcpy(dst.data() + off, eng->not_pt_host.data(), 256 * sizeof(__half));
        return;
    }
    float px = (px_norm * 1008.0f + 0.5f) / 1008.0f;
    float py = (py_norm * 1008.0f + 0.5f) / 1008.0f;
    float nx = 2.0f * px - 1.0f;
    float ny = 2.0f * py - 1.0f;
    const float two_pi = 6.28318530717958647692f;
    const __half* lbl_vec = eng->pt_embed_host[label].data();
    for (int j = 0; j < 128; ++j) {
        float gx = __half2float(eng->gauss_host[j]);
        float gy = __half2float(eng->gauss_host[128 + j]);
        float val = (nx * gx + ny * gy) * two_pi;
        dst[off + j]       = __float2half(sinf(val) + __half2float(lbl_vec[j]));
        dst[off + 128 + j] = __float2half(cosf(val) + __half2float(lbl_vec[128 + j]));
    }
}

}  // namespace

extern "C" {

HaloSamPvsEngine* halo_pvs_create(const char* pvs_safetensors_path, int verbose) {
    halo_fp16_gemm_init();
    HaloStFile st;
    if (!st.open_file(pvs_safetensors_path)) return nullptr;

    auto* eng = new HaloSamPvsEngine();
    auto alloc_gpu = [&](size_t bytes) -> void* {
        void* p = nullptr;
        HIP_CHECK(hipMalloc(&p, bytes));
        eng->owned.push_back(p);
        return p;
    };

    eng->no_mem_embed = st.upload<__half>(eng->owned, "no_mem_embed");
    eng->conv_s0_w = st.upload<__half>(eng->owned, "sam_mask_decoder.conv_s0.weight");
    eng->conv_s0_b = st.upload<__half>(eng->owned, "sam_mask_decoder.conv_s0.bias");
    eng->conv_s1_w = st.upload<__half>(eng->owned, "sam_mask_decoder.conv_s1.weight");
    eng->conv_s1_b = st.upload<__half>(eng->owned, "sam_mask_decoder.conv_s1.bias");

    eng->gauss_host.resize(256);
    st.copy_host("sam_prompt_encoder.pe_layer.positional_encoding_gaussian_matrix",
                 eng->gauss_host.data(), 256 * sizeof(__half));
    eng->gauss_dev = st.upload<__half>(eng->owned, "sam_prompt_encoder.pe_layer.positional_encoding_gaussian_matrix");
    for (int i = 0; i < 4; ++i) {
        eng->pt_embed_host[i].resize(256);
        st.copy_host("sam_prompt_encoder.point_embeddings." + std::to_string(i) + ".weight",
                     eng->pt_embed_host[i].data(), 256 * sizeof(__half));
    }
    eng->not_pt_host.resize(256);
    st.copy_host("sam_prompt_encoder.not_a_point_embed.weight", eng->not_pt_host.data(), 256 * sizeof(__half));

    eng->no_mask_embed = st.upload<__half>(eng->owned, "sam_prompt_encoder.no_mask_embed.weight");
    eng->md_w0 = st.upload<__half>(eng->owned, "sam_prompt_encoder.mask_downscaling.0.weight");
    eng->md_b0 = st.upload<__half>(eng->owned, "sam_prompt_encoder.mask_downscaling.0.bias");
    eng->md_n1_w = st.upload<__half>(eng->owned, "sam_prompt_encoder.mask_downscaling.1.weight");
    eng->md_n1_b = st.upload<__half>(eng->owned, "sam_prompt_encoder.mask_downscaling.1.bias");
    eng->md_w3 = st.upload<__half>(eng->owned, "sam_prompt_encoder.mask_downscaling.3.weight");
    eng->md_b3 = st.upload<__half>(eng->owned, "sam_prompt_encoder.mask_downscaling.3.bias");
    eng->md_n4_w = st.upload<__half>(eng->owned, "sam_prompt_encoder.mask_downscaling.4.weight");
    eng->md_n4_b = st.upload<__half>(eng->owned, "sam_prompt_encoder.mask_downscaling.4.bias");
    eng->md_w6 = st.upload<__half>(eng->owned, "sam_prompt_encoder.mask_downscaling.6.weight");
    eng->md_b6 = st.upload<__half>(eng->owned, "sam_prompt_encoder.mask_downscaling.6.bias");

    // Concatenate fixed output tokens: obj_score_token(1), iou_token(1), mask_tokens(4)
    eng->out_tokens_6 = static_cast<__half*>(alloc_gpu(6 * 256 * sizeof(__half)));
    HIP_CHECK(hipMemcpy(eng->out_tokens_6,
                        st.data_base + st.meta.at("sam_mask_decoder.obj_score_token.weight").off0,
                        256 * sizeof(__half), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(eng->out_tokens_6 + 256,
                        st.data_base + st.meta.at("sam_mask_decoder.iou_token.weight").off0,
                        256 * sizeof(__half), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(eng->out_tokens_6 + 2 * 256,
                        st.data_base + st.meta.at("sam_mask_decoder.mask_tokens.weight").off0,
                        4 * 256 * sizeof(__half), hipMemcpyHostToDevice));

    for (int l = 0; l < 2; ++l) {
        std::string pfx = "sam_mask_decoder.transformer.layers." + std::to_string(l);
        TwBlockWeights& b = eng->tw_layers[l];
        b.self_attn = load_tw_attn(eng->owned, st, pfx + ".self_attn", 256, 256, 256);
        b.cross_t2i = load_tw_attn(eng->owned, st, pfx + ".cross_attn_token_to_image", 256, 256, 128);
        b.cross_i2t = load_tw_attn(eng->owned, st, pfx + ".cross_attn_image_to_token", 256, 256, 128);
        b.norm1_w = st.upload<__half>(eng->owned, pfx + ".norm1.weight");
        b.norm1_b = st.upload<__half>(eng->owned, pfx + ".norm1.bias");
        b.norm2_w = st.upload<__half>(eng->owned, pfx + ".norm2.weight");
        b.norm2_b = st.upload<__half>(eng->owned, pfx + ".norm2.bias");
        b.norm3_w = st.upload<__half>(eng->owned, pfx + ".norm3.weight");
        b.norm3_b = st.upload<__half>(eng->owned, pfx + ".norm3.bias");
        b.norm4_w = st.upload<__half>(eng->owned, pfx + ".norm4.weight");
        b.norm4_b = st.upload<__half>(eng->owned, pfx + ".norm4.bias");
        b.mlp_w1 = st.upload<__half>(eng->owned, pfx + ".mlp.lin1.weight");
        b.mlp_b1 = st.upload<__half>(eng->owned, pfx + ".mlp.lin1.bias");
        b.mlp_w2 = st.upload<__half>(eng->owned, pfx + ".mlp.lin2.weight");
        b.mlp_b2 = st.upload<__half>(eng->owned, pfx + ".mlp.lin2.bias");
    }
    eng->final_t2i = load_tw_attn(eng->owned, st, "sam_mask_decoder.transformer.final_attn_token_to_image", 256, 256, 128);
    eng->norm_final_w = st.upload<__half>(eng->owned, "sam_mask_decoder.transformer.norm_final_attn.weight");
    eng->norm_final_b = st.upload<__half>(eng->owned, "sam_mask_decoder.transformer.norm_final_attn.bias");

    eng->up0_w_re = load_prepack_dconv(eng->owned, st, "sam_mask_decoder.output_upscaling.0.weight", 256, 64);
    eng->up0_b    = st.upload<__half>(eng->owned, "sam_mask_decoder.output_upscaling.0.bias");
    eng->up1_w    = st.upload<__half>(eng->owned, "sam_mask_decoder.output_upscaling.1.weight");
    eng->up1_b    = st.upload<__half>(eng->owned, "sam_mask_decoder.output_upscaling.1.bias");
    eng->up3_w_re = load_prepack_dconv(eng->owned, st, "sam_mask_decoder.output_upscaling.3.weight", 64, 32);
    eng->up3_b    = st.upload<__half>(eng->owned, "sam_mask_decoder.output_upscaling.3.bias");

    for (int i = 0; i < 4; ++i) {
        eng->hyper_mlps[i] = load_mlp3(eng->owned, st, "sam_mask_decoder.output_hypernetworks_mlps." + std::to_string(i));
    }
    eng->iou_head = load_mlp3(eng->owned, st, "sam_mask_decoder.iou_prediction_head");

    // Precompute dense PE and allocate workspace
    eng->dense_pe_chw = static_cast<__half*>(alloc_gpu(256ULL * 72 * 72 * sizeof(__half)));
    eng->dense_pe_hwc = static_cast<__half*>(alloc_gpu(5184ULL * 256 * sizeof(__half)));
    hipLaunchKernelGGL(build_pvs_dense_pe_kernel, dim3((5184 + 255) / 256), dim3(256), 0, 0,
                       eng->gauss_dev, eng->dense_pe_chw);
    halo_transpose_chw_to_hwc_f16(eng->dense_pe_chw, eng->dense_pe_hwc, 256, 5184, 0);
    HIP_CHECK(hipDeviceSynchronize());

    eng->src_chw      = static_cast<__half*>(alloc_gpu(256ULL * 72 * 72 * sizeof(__half)));
    eng->keys_hwc     = static_cast<__half*>(alloc_gpu(5184ULL * 256 * sizeof(__half)));
    eng->keys_pe_tmp  = static_cast<__half*>(alloc_gpu(5184ULL * 256 * sizeof(__half)));
    eng->queries_pe   = static_cast<__half*>(alloc_gpu(64ULL * 256 * sizeof(__half)));
    eng->queries_a    = static_cast<__half*>(alloc_gpu(64ULL * 256 * sizeof(__half)));
    eng->queries_b    = static_cast<__half*>(alloc_gpu(64ULL * 256 * sizeof(__half)));
    eng->q_tok        = static_cast<__half*>(alloc_gpu(64ULL * 256 * sizeof(__half)));
    eng->k_tok        = static_cast<__half*>(alloc_gpu(64ULL * 256 * sizeof(__half)));
    eng->v_tok        = static_cast<__half*>(alloc_gpu(64ULL * 256 * sizeof(__half)));
    eng->attn_tok     = static_cast<__half*>(alloc_gpu(64ULL * 256 * sizeof(__half)));
    eng->q_img        = static_cast<__half*>(alloc_gpu(5184ULL * 256 * sizeof(__half)));
    eng->k_img        = static_cast<__half*>(alloc_gpu(5184ULL * 256 * sizeof(__half)));
    eng->v_img        = static_cast<__half*>(alloc_gpu(5184ULL * 256 * sizeof(__half)));
    eng->attn_img     = static_cast<__half*>(alloc_gpu(5184ULL * 256 * sizeof(__half)));
    eng->mlp_hid      = static_cast<__half*>(alloc_gpu(64ULL * 2048 * sizeof(__half)));
    eng->up_tmp0      = static_cast<__half*>(alloc_gpu(64ULL * 144 * 144 * sizeof(__half)));
    eng->up_tmp1      = static_cast<__half*>(alloc_gpu(32ULL * 288 * 288 * sizeof(__half)));
    eng->dconv_ws     = static_cast<__half*>(alloc_gpu(4ULL * 64 * 144 * 144 * sizeof(__half)));
    eng->md_tmp0      = static_cast<__half*>(alloc_gpu(4ULL * 144 * 144 * sizeof(__half)));
    eng->md_tmp1      = static_cast<__half*>(alloc_gpu(16ULL * 72 * 72 * sizeof(__half)));
    eng->md_tmp2      = static_cast<__half*>(alloc_gpu(256ULL * 72 * 72 * sizeof(__half)));
    eng->mask_in_dev  = static_cast<float*>(alloc_gpu(288ULL * 288 * sizeof(float)));
    eng->hyper_embs   = static_cast<__half*>(alloc_gpu(4ULL * 32 * sizeof(__half)));
    eng->iou_hid      = static_cast<__half*>(alloc_gpu(256 * sizeof(__half)));
    eng->iou_hid2     = static_cast<__half*>(alloc_gpu(256 * sizeof(__half)));
    eng->iou_out      = static_cast<__half*>(alloc_gpu(4 * sizeof(__half)));
    eng->masks_out_dev = static_cast<float*>(alloc_gpu(4ULL * 288 * 288 * sizeof(float)));
    eng->stab_counts_dev = static_cast<int*>(alloc_gpu(2 * sizeof(int)));

    if (verbose) {
        printf("HaloSamPvsEngine loaded %s\n", pvs_safetensors_path);
    }
    return eng;
}

void halo_pvs_destroy(HaloSamPvsEngine* eng) {
    delete eng;
}

HaloPvsImageCache* halo_pvs_cache_create(void) {
    auto* c = new HaloPvsImageCache();
    HIP_CHECK(hipMalloc(&c->embed_chw, 256ULL * 72 * 72 * sizeof(__half)));
    HIP_CHECK(hipMalloc(&c->s0_chw,    32ULL * 288 * 288 * sizeof(__half)));
    HIP_CHECK(hipMalloc(&c->s1_chw,    64ULL * 144 * 144 * sizeof(__half)));
    return c;
}

void halo_pvs_cache_destroy(HaloPvsImageCache* cache) {
    if (!cache) return;
    if (cache->embed_chw) (void)hipFree(cache->embed_chw);
    if (cache->s0_chw) (void)hipFree(cache->s0_chw);
    if (cache->s1_chw) (void)hipFree(cache->s1_chw);
    delete cache;
}

int halo_pvs_prepare_image(
    HaloSamPvsEngine* eng, const HaloVisionOutputs* vis, HaloPvsImageCache* cache, hipStream_t stream) {
    if (!eng || !vis || !cache) return -1;
    halo_conv2d_1x1_chw_f16(vis->pvs_fpn[0], eng->conv_s0_w, eng->conv_s0_b,
                            cache->s0_chw, 256, 32, 288, 288, stream);
    halo_conv2d_1x1_chw_f16(vis->pvs_fpn[1], eng->conv_s1_w, eng->conv_s1_b,
                            cache->s1_chw, 256, 64, 144, 144, stream);
    halo_broadcast_add_chw_f16(vis->pvs_fpn[2], eng->no_mem_embed, cache->embed_chw,
                               256, 72 * 72, stream);
    cache->valid = 1;
    return 0;
}

}  // extern "C"

static int pvs_decode_internal(
    HaloSamPvsEngine* eng,
    const HaloPvsImageCache* cache,
    const float* points_xy_norm,
    const int* point_labels,
    int num_points,
    const float* box_xyxy_norm,
    const float* mask_in_288_host,
    int multimask_output,
    float* out_masks_288_host_opt,
    const float** out_masks_288_dev_opt,
    int* out_chosen_indices_host_opt,
    float* out_iou_scores_host,
    int* out_num_masks,
    hipStream_t stream) {
    if (!eng || !cache || !cache->valid) return -1;

    // 1. PromptEncoder: [obj_score(1), iou(1), mask(4)] + box(2) + points(N) + pad(1)
    std::vector<__half> sp_host;
    if (box_xyxy_norm != nullptr) {
        append_token_embed(eng, box_xyxy_norm[0], box_xyxy_norm[1], 2, sp_host);
        append_token_embed(eng, box_xyxy_norm[2], box_xyxy_norm[3], 3, sp_host);
    }
    for (int i = 0; i < num_points; ++i) {
        append_token_embed(eng, points_xy_norm[2 * i], points_xy_norm[2 * i + 1], point_labels[i], sp_host);
    }
    append_token_embed(eng, 0.0f, 0.0f, -1, sp_host);

    int n_sparse = static_cast<int>(sp_host.size() / 256);
    int n_tok = 6 + n_sparse;
    if (n_tok > 64) {
        fprintf(stderr, "halo_pvs_decode: too many prompt tokens (%d > 64)\n", n_tok);
        return -1;
    }

    hipLaunchKernelGGL(copy_toks_kernel, dim3((6 * 256 + 255) / 256), dim3(256), 0, stream,
                       eng->out_tokens_6, eng->queries_pe, 6 * 256);
    HIP_CHECK(hipMemcpyAsync(eng->queries_pe + 6 * 256, sp_host.data(),
                             sp_host.size() * sizeof(__half), hipMemcpyHostToDevice, stream));
    HIP_CHECK(hipMemcpyAsync(eng->queries_a, eng->queries_pe,
                             static_cast<size_t>(n_tok) * 256 * sizeof(__half), hipMemcpyDeviceToDevice, stream));

    // Dense prompt: mask_downscaling or no_mask_embed
    if (mask_in_288_host != nullptr) {
        HIP_CHECK(hipMemcpyAsync(eng->mask_in_dev, mask_in_288_host,
                                 288ULL * 288 * sizeof(float), hipMemcpyHostToDevice, stream));
        halo_conv2d_2x2_s2_f16(eng->mask_in_dev, nullptr, eng->md_w0, eng->md_b0,
                               eng->md_tmp0, 1, 4, 288, 288, stream);
        halo_layernorm2d_f16(eng->md_tmp0, eng->md_n1_w, eng->md_n1_b,
                             eng->md_tmp0, 4, 144, 144, 1e-6f, stream);
        halo_gelu_fp16(eng->md_tmp0, eng->md_tmp0, 4 * 144 * 144, stream);
        halo_conv2d_2x2_s2_f16(nullptr, eng->md_tmp0, eng->md_w3, eng->md_b3,
                               eng->md_tmp1, 4, 16, 144, 144, stream);
        halo_layernorm2d_f16(eng->md_tmp1, eng->md_n4_w, eng->md_n4_b,
                             eng->md_tmp1, 16, 72, 72, 1e-6f, stream);
        halo_gelu_fp16(eng->md_tmp1, eng->md_tmp1, 16 * 72 * 72, stream);
        halo_conv2d_1x1_chw_f16(eng->md_tmp1, eng->md_w6, eng->md_b6,
                                eng->md_tmp2, 16, 256, 72, 72, stream);
        halo_add_f16(cache->embed_chw, eng->md_tmp2, eng->src_chw, 256ULL * 72 * 72, stream);
    } else {
        halo_broadcast_add_chw_f16(cache->embed_chw, eng->no_mask_embed, eng->src_chw,
                                   256, 72 * 72, stream);
    }

    halo_transpose_chw_to_hwc_f16(eng->src_chw, eng->keys_hwc, 256, 5184, stream);

    // 2. TwoWayTransformer (2 layers + final token-to-image attn)
    for (int l = 0; l < 2; ++l) {
        const TwBlockWeights& b = eng->tw_layers[l];
        if (l == 0) {
            // skip_first_layer_pe: queries = self_attn(queries)
            run_tw_attn(b.self_attn, eng->queries_a, eng->queries_a, eng->queries_a,
                        eng->q_tok, eng->k_tok, eng->v_tok, eng->attn_tok,
                        nullptr, eng->queries_b, n_tok, n_tok, 8, stream);
        } else {
            halo_add_f16(eng->queries_a, eng->queries_pe, eng->queries_b, n_tok * 256, stream);
            run_tw_attn(b.self_attn, eng->queries_b, eng->queries_b, eng->queries_a,
                        eng->q_tok, eng->k_tok, eng->v_tok, eng->attn_tok,
                        eng->queries_a, eng->queries_b, n_tok, n_tok, 8, stream);
        }
        halo_layernorm_fp16(eng->queries_b, b.norm1_w, b.norm1_b, eng->queries_a, n_tok, 256, 1e-5f, stream);

        // cross_attn_token_to_image
        halo_add_f16(eng->queries_a, eng->queries_pe, eng->queries_b, n_tok * 256, stream);
        halo_add_f16(eng->keys_hwc, eng->dense_pe_hwc, eng->keys_pe_tmp, 5184ULL * 256, stream);
        run_tw_attn(b.cross_t2i, eng->queries_b, eng->keys_pe_tmp, eng->keys_hwc,
                    eng->q_tok, eng->k_img, eng->v_img, eng->attn_tok,
                    eng->queries_a, eng->queries_b, n_tok, 5184, 8, stream);
        halo_layernorm_fp16(eng->queries_b, b.norm2_w, b.norm2_b, eng->queries_a, n_tok, 256, 1e-5f, stream);

        // MLP (ReLU) + norm3
        halo_fp16_gemm_bias_res(eng->queries_a, b.mlp_w1, b.mlp_b1, nullptr, eng->mlp_hid, n_tok, 2048, 256, stream);
        halo_relu_f16(eng->mlp_hid, eng->mlp_hid, static_cast<size_t>(n_tok) * 2048, stream);
        halo_fp16_gemm_bias_res(eng->mlp_hid, b.mlp_w2, b.mlp_b2, eng->queries_a, eng->queries_b, n_tok, 256, 2048, stream);
        halo_layernorm_fp16(eng->queries_b, b.norm3_w, b.norm3_b, eng->queries_a, n_tok, 256, 1e-5f, stream);

        // cross_attn_image_to_token
        halo_add_f16(eng->queries_a, eng->queries_pe, eng->queries_b, n_tok * 256, stream);
        halo_add_f16(eng->keys_hwc, eng->dense_pe_hwc, eng->keys_pe_tmp, 5184ULL * 256, stream);
        run_tw_attn(b.cross_i2t, eng->keys_pe_tmp, eng->queries_b, eng->queries_a,
                    eng->q_img, eng->k_tok, eng->v_tok, eng->attn_img,
                    eng->keys_hwc, eng->keys_pe_tmp, 5184, n_tok, 8, stream);
        halo_layernorm_fp16(eng->keys_pe_tmp, b.norm4_w, b.norm4_b, eng->keys_hwc, 5184, 256, 1e-5f, stream);
    }

    // final_attn_token_to_image + norm_final_attn
    halo_add_f16(eng->queries_a, eng->queries_pe, eng->queries_b, n_tok * 256, stream);
    halo_add_f16(eng->keys_hwc, eng->dense_pe_hwc, eng->keys_pe_tmp, 5184ULL * 256, stream);
    run_tw_attn(eng->final_t2i, eng->queries_b, eng->keys_pe_tmp, eng->keys_hwc,
                eng->q_tok, eng->k_img, eng->v_img, eng->attn_tok,
                eng->queries_a, eng->queries_b, n_tok, 5184, 8, stream);
    halo_layernorm_fp16(eng->queries_b, eng->norm_final_w, eng->norm_final_b,
                        eng->queries_a, n_tok, 256, 1e-5f, stream);

    // 3. output_upscaling with high_res_features (s0, s1)
    halo_transpose_hwc_to_chw_f16(eng->keys_hwc, eng->src_chw, 5184, 256, stream);
    halo_dconv_2x2_gelu_ws_f16(eng->src_chw, eng->up0_w_re, eng->up0_b,
                               eng->up_tmp0, eng->dconv_ws, 256, 72, 72, 64, 0, stream);
    halo_add_f16(eng->up_tmp0, cache->s1_chw, eng->up_tmp0, 64ULL * 144 * 144, stream);
    halo_layernorm2d_f16(eng->up_tmp0, eng->up1_w, eng->up1_b, eng->up_tmp0, 64, 144, 144, 1e-6f, stream);
    halo_gelu_fp16(eng->up_tmp0, eng->up_tmp0, 64ULL * 144 * 144, stream);

    halo_dconv_2x2_gelu_ws_f16(eng->up_tmp0, eng->up3_w_re, eng->up3_b,
                               eng->up_tmp1, eng->dconv_ws, 64, 144, 144, 32, 0, stream);
    halo_add_f16(eng->up_tmp1, cache->s0_chw, eng->up_tmp1, 32ULL * 288 * 288, stream);
    halo_gelu_fp16(eng->up_tmp1, eng->up_tmp1, 32ULL * 288 * 288, stream);

    // 4. Hypernetworks (tokens 2..5) & IoU prediction head (token 1)
    for (int i = 0; i < 4; ++i) {
        run_mlp3_relu(eng->hyper_mlps[i], eng->queries_a + (2 + i) * 256,
                      eng->iou_hid, eng->iou_hid2, eng->hyper_embs + i * 32, 1, 32, stream);
    }
    halo_mask_dot_chw_f32(eng->hyper_embs, eng->up_tmp1, eng->masks_out_dev, 4, 32, 288 * 288, stream);
    run_mlp3_relu(eng->iou_head, eng->queries_a + 1 * 256, eng->iou_hid, eng->iou_hid2, eng->iou_out, 1, 4, stream);

    __half h_iou[4];
    HIP_CHECK(hipMemcpyAsync(h_iou, eng->iou_out, 4 * sizeof(__half), hipMemcpyDeviceToHost, stream));

    const size_t pix = 288ULL * 288;
    if (out_masks_288_host_opt == nullptr && out_masks_288_dev_opt != nullptr) {
        int stab_iu[2] = {1, 1};
        if (!multimask_output) {
            hipLaunchKernelGGL(pvs_stability_0_kernel, dim3(1), dim3(256), 0, stream,
                               eng->masks_out_dev, eng->stab_counts_dev);
            HIP_CHECK(hipMemcpyAsync(stab_iu, eng->stab_counts_dev, 2 * sizeof(int), hipMemcpyDeviceToHost, stream));
        }
        HIP_CHECK(hipStreamSynchronize(stream));
        float iou_pred[4];
        for (int i = 0; i < 4; ++i) {
            iou_pred[i] = 1.0f / (1.0f + expf(-__half2float(h_iou[i])));
        }
        *out_masks_288_dev_opt = eng->masks_out_dev;
        if (multimask_output) {
            *out_num_masks = 3;
            for (int i = 0; i < 3; ++i) {
                out_iou_scores_host[i] = iou_pred[1 + i];
                if (out_chosen_indices_host_opt) out_chosen_indices_host_opt[i] = 1 + i;
            }
        } else {
            float stab0 = (stab_iu[1] > 0) ? (static_cast<float>(stab_iu[0]) / static_cast<float>(stab_iu[1])) : 1.0f;
            int chosen = 0;
            if (stab0 < 0.98f) {
                chosen = 1;
                for (int i = 2; i <= 3; ++i) {
                    if (iou_pred[i] > iou_pred[chosen]) chosen = i;
                }
            }
            *out_num_masks = 1;
            out_iou_scores_host[0] = iou_pred[chosen];
            if (out_chosen_indices_host_opt) out_chosen_indices_host_opt[0] = chosen;
        }
        return 0;
    }

    std::vector<float> all_masks(4ULL * 288 * 288);
    HIP_CHECK(hipMemcpyAsync(all_masks.data(), eng->masks_out_dev,
                             all_masks.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
    HIP_CHECK(hipStreamSynchronize(stream));

    float iou_pred[4];
    for (int i = 0; i < 4; ++i) {
        float x = __half2float(h_iou[i]);
        iou_pred[i] = 1.0f / (1.0f + expf(-x));
    }

    if (multimask_output) {
        *out_num_masks = 3;
        for (int i = 0; i < 3; ++i) {
            out_iou_scores_host[i] = iou_pred[1 + i];
            if (out_chosen_indices_host_opt) out_chosen_indices_host_opt[i] = 1 + i;
            std::memcpy(out_masks_288_host_opt + static_cast<size_t>(i) * pix,
                        all_masks.data() + static_cast<size_t>(1 + i) * pix,
                        pix * sizeof(float));
        }
    } else {
        // dynamic_multimask_via_stability (delta=0.05, thresh=0.98)
        size_t area_i = 0, area_u = 0;
        const float* m0 = all_masks.data();
        for (size_t p = 0; p < pix; ++p) {
            if (m0[p] > 0.05f) ++area_i;
            if (m0[p] > -0.05f) ++area_u;
        }
        float stab0 = (area_u > 0) ? (static_cast<float>(area_i) / static_cast<float>(area_u)) : 1.0f;
        int chosen = 0;
        if (stab0 < 0.98f) {
            chosen = 1;
            for (int i = 2; i <= 3; ++i) {
                if (iou_pred[i] > iou_pred[chosen]) chosen = i;
            }
        }
        *out_num_masks = 1;
        out_iou_scores_host[0] = iou_pred[chosen];
        if (out_chosen_indices_host_opt) out_chosen_indices_host_opt[0] = chosen;
        std::memcpy(out_masks_288_host_opt,
                    all_masks.data() + static_cast<size_t>(chosen) * pix,
                    pix * sizeof(float));
    }
    return 0;
}

extern "C" {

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
    hipStream_t stream) {
    return pvs_decode_internal(
        eng, cache, points_xy_norm, point_labels, num_points, box_xyxy_norm, mask_in_288_host,
        multimask_output, out_masks_288_host, nullptr, nullptr, out_iou_scores_host, out_num_masks, stream);
}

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
    hipStream_t stream) {
    return pvs_decode_internal(
        eng, cache, points_xy_norm, point_labels, num_points, box_xyxy_norm, mask_in_288_host,
        multimask_output, nullptr, out_masks_288_dev, out_chosen_indices_host, out_iou_scores_host, out_num_masks, stream);
}

int halo_pvs_postprocess_mask(
    const float* mask_288_host,
    const uint8_t* rgb_dev,
    int orig_w, int orig_h,
    int use_guided_filter, int gf_radius, float gf_eps,
    float threshold,
    uint8_t* out_mask_u8_host,
    hipStream_t stream) {
    if (!mask_288_host || !out_mask_u8_host || orig_w <= 0 || orig_h <= 0) return -1;
    std::lock_guard<std::mutex> lock(g_pp.mu);
    size_t pixels = static_cast<size_t>(orig_w) * orig_h;
    g_pp.ensure(pixels);

    HIP_CHECK(hipMemcpyAsync(g_pp.mask_288_dev, mask_288_host,
                             288ULL * 288 * sizeof(float), hipMemcpyHostToDevice, stream));
    halo_bilinear_resize_f32(g_pp.mask_288_dev, 288, 288, g_pp.mask_full_dev, orig_w, orig_h, stream);

    const float* final_logits = g_pp.mask_full_dev;
    if (use_guided_filter && rgb_dev != nullptr) {
        halo_fast_guided_filter_u8(rgb_dev, g_pp.mask_full_dev, g_pp.gf_out_dev,
                                   g_pp.gf_ws_dev, orig_w, orig_h, gf_radius, gf_eps, stream);
        final_logits = g_pp.gf_out_dev;
    }
    halo_threshold_f32_to_u8(final_logits, g_pp.mask_u8_dev, static_cast<int>(pixels), threshold, stream);
    HIP_CHECK(hipMemcpyAsync(out_mask_u8_host, g_pp.mask_u8_dev, pixels, hipMemcpyDeviceToHost, stream));
    HIP_CHECK(hipStreamSynchronize(stream));
    return 0;
}

}  // extern "C"
