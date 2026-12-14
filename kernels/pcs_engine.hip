#include "halo_sam.h"
#include "safetensors_io.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#define HIP_CHECK HALO_HIP_CHECK

namespace {

struct PackedMhaWeights {
    __half *in_w = nullptr, *in_b = nullptr;    // [3*D, D], [3*D]
    __half *out_w = nullptr, *out_b = nullptr;  // [D, D], [D]
};

struct ClipBlockWeights {
    PackedMhaWeights attn;
    __half *ln1_w = nullptr, *ln1_b = nullptr;
    __half *ln2_w = nullptr, *ln2_b = nullptr;
    __half *fc_w = nullptr, *fc_b = nullptr;     // [4096, 1024]
    __half *proj_w = nullptr, *proj_b = nullptr; // [1024, 4096]
};

struct EncLayerWeights {
    PackedMhaWeights self_attn;
    PackedMhaWeights cross_attn;
    __half *norm1_w = nullptr, *norm1_b = nullptr;
    __half *norm2_w = nullptr, *norm2_b = nullptr;
    __half *norm3_w = nullptr, *norm3_b = nullptr;
    __half *lin1_w = nullptr, *lin1_b = nullptr; // [2048, 256]
    __half *lin2_w = nullptr, *lin2_b = nullptr; // [256, 2048]
};

struct DecLayerWeights {
    PackedMhaWeights self_attn;
    PackedMhaWeights ca_text;
    PackedMhaWeights cross_attn;
    __half *norm1_w = nullptr, *norm1_b = nullptr;
    __half *catext_norm_w = nullptr, *catext_norm_b = nullptr;
    __half *norm2_w = nullptr, *norm2_b = nullptr;
    __half *norm3_w = nullptr, *norm3_b = nullptr;
    __half *lin1_w = nullptr, *lin1_b = nullptr; // [2048, 256]
    __half *lin2_w = nullptr, *lin2_b = nullptr; // [256, 2048]
};

static PackedMhaWeights load_packed_mha(
    std::vector<void*>& owned, const HaloStFile& st, const std::string& pfx) {
    PackedMhaWeights m;
    m.in_w  = st.upload<__half>(owned, pfx + ".in_proj_weight");
    m.in_b  = st.upload<__half>(owned, pfx + ".in_proj_bias");
    m.out_w = st.upload<__half>(owned, pfx + ".out_proj.weight");
    m.out_b = st.upload<__half>(owned, pfx + ".out_proj.bias");
    return m;
}

__global__ void clip_add_pos_embed_kernel(
    __half* __restrict__ clip_x,
    const __half* __restrict__ pos_embed,
    int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    clip_x[idx] = __float2half(__half2float(clip_x[idx]) + __half2float(pos_embed[idx]));
}

__global__ void split_qkv_packed_kernel(
    const __half* __restrict__ qkv, __half* __restrict__ q, __half* __restrict__ k, __half* __restrict__ v,
    int S, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= S * D) return;
    int s = idx / D;
    int d = idx % D;
    const __half* row = qkv + static_cast<size_t>(s) * (3 * D);
    q[idx] = row[d];
    k[idx] = row[D + d];
    v[idx] = row[2 * D + d];
}

__global__ void concat_prompt_cls_kernel(
    const __half* __restrict__ text_32, const uint8_t* __restrict__ text_mask_32,
    const __half* __restrict__ cls_1,
    __half* __restrict__ prompt_33, uint8_t* __restrict__ prompt_mask_33) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 33 * 256) {
        prompt_33[idx] = (idx < 32 * 256) ? text_32[idx] : cls_1[idx - 32 * 256];
    }
    if (idx < 33) {
        prompt_mask_33[idx] = (idx < 32) ? text_mask_32[idx] : 0;
    }
}

// query_sine_embed[q, 0..511] from reference_boxes[q, 4] (cx, cy, w, h)
__global__ void gen_sine_embed_4d_kernel(
    const float* __restrict__ boxes_cxcywh, __half* __restrict__ out, int Q, int d_model) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_dim = 2 * d_model;  // 512
    if (idx >= Q * total_dim) return;

    int q = idx / total_dim;
    int d = idx % total_dim;
    int num_feats = d_model >> 1;  // 128
    int part = d / num_feats;      // 0:y, 1:x, 2:w, 3:h
    int i = d % num_feats;

    const float* b = boxes_cxcywh + q * 4;
    float coord = (part == 0) ? b[1] : (part == 1) ? b[0] : (part == 2) ? b[2] : b[3];
    const float two_pi = 6.28318530717958647692f;
    float dim_t = powf(10000.0f, static_cast<float>(2 * (i >> 1)) / static_cast<float>(num_feats));
    float arg = (coord * two_pi) / dim_t;
    float v = ((i & 1) == 0) ? sinf(arg) : cosf(arg);
    out[idx] = __float2half(v);
}

// Compute deltas_y [200*72, 2] and deltas_x [200*72, 2] with log scaling
__global__ void build_rpb_deltas_kernel(
    const float* __restrict__ boxes_cxcywh,
    __half* __restrict__ dy_out, __half* __restrict__ dx_out,
    int Q, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const float inv_log2_8 = 1.0f / 3.0f;
    if (idx < Q * H) {
        int q = idx / H;
        int y = idx % H;
        float cy = boxes_cxcywh[q * 4 + 1];
        float bh = boxes_cxcywh[q * 4 + 3];
        float y0 = cy - 0.5f * bh;
        float y1 = cy + 0.5f * bh;
        float ch = static_cast<float>(y) / static_cast<float>(H);
        float d0 = (ch - y0) * 8.0f;
        float d1 = (ch - y1) * 8.0f;
        dy_out[idx * 2]     = __float2half(copysignf(log2f(fabsf(d0) + 1.0f), d0) * inv_log2_8);
        dy_out[idx * 2 + 1] = __float2half(copysignf(log2f(fabsf(d1) + 1.0f), d1) * inv_log2_8);
    }
    if (idx < Q * W) {
        int q = idx / W;
        int x = idx % W;
        float cx = boxes_cxcywh[q * 4 + 0];
        float bw = boxes_cxcywh[q * 4 + 2];
        float x0 = cx - 0.5f * bw;
        float x1 = cx + 0.5f * bw;
        float cw = static_cast<float>(x) / static_cast<float>(W);
        float d0 = (cw - x0) * 8.0f;
        float d1 = (cw - x1) * 8.0f;
        dx_out[idx * 2]     = __float2half(copysignf(log2f(fabsf(d0) + 1.0f), d0) * inv_log2_8);
        dx_out[idx * 2 + 1] = __float2half(copysignf(log2f(fabsf(d1) + 1.0f), d1) * inv_log2_8);
    }
}

__global__ void prepend_presence_kernel(
    const __half* __restrict__ pres_tok, const __half* __restrict__ output_200,
    const __half* __restrict__ qpos_200,
    __half* __restrict__ tgt_201, __half* __restrict__ qpos_201,
    int Q, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (1 + Q) * D) return;
    if (idx < D) {
        tgt_201[idx] = pres_tok[idx];
        qpos_201[idx] = __float2half(0.0f);
    } else {
        tgt_201[idx] = output_200[idx - D];
        qpos_201[idx] = qpos_200[idx - D];
    }
}

__global__ void mean_pool_valid_f16_kernel(
    const __half* __restrict__ prompt, const uint8_t* __restrict__ pad_mask,
    __half* __restrict__ pooled, int S, int D) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float sum = 0.0f;
    int cnt = 0;
    for (int s = 0; s < S; ++s) {
        if (pad_mask[s] == 0) {
            sum += __half2float(prompt[static_cast<size_t>(s) * D + d]);
            ++cnt;
        }
    }
    pooled[d] = __float2half(sum / static_cast<float>(max(cnt, 1)));
}

__global__ void update_ref_boxes_kernel(
    float* __restrict__ ref_boxes, const __half* __restrict__ bbox_delta, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float p = fminf(fmaxf(ref_boxes[i], 1e-5f), 1.0f - 1e-5f);
    float inv_sig = logf(p / (1.0f - p));
    ref_boxes[i] = 1.0f / (1.0f + expf(-(inv_sig + __half2float(bbox_delta[i]))));
}

}  // namespace

struct HaloSamPcsEngine {
    HaloStFile st_pcs;
    const __half* tok_embed_mmap = nullptr;  // [49408, 1024] FP16 demand-paged via mmap
    int clip_vocab = 0;
    std::vector<void*> owned;

    // CLIP VETextEncoder (24 layers, d=1024)
    __half *pos_embed = nullptr;
    __half *ln_final_w = nullptr, *ln_final_b = nullptr;
    __half *resizer_w = nullptr, *resizer_b = nullptr;
    ClipBlockWeights clip_blocks[24];

    // SequenceGeometryEncoder (cls_embed + final_proj + norm + 3 encode layers + encode_norm)
    __half *cls_embed = nullptr;
    __half *geo_final_w = nullptr, *geo_final_b = nullptr;
    __half *geo_norm_w = nullptr, *geo_norm_b = nullptr;
    __half *geo_enc_norm_w = nullptr, *geo_enc_norm_b = nullptr;
    EncLayerWeights geo_encode[3];

    // TransformerEncoderFusion (6 layers)
    EncLayerWeights enc_layers[6];

    // TransformerDecoder (6 layers, 200 queries + presence_token)
    __half *query_embed = nullptr;     // [200, 256]
    std::vector<float> ref_points_init; // [200, 4] sigmoid(raw)
    __half *presence_token = nullptr;  // [1, 256]
    __half *pres_out_norm_w = nullptr, *pres_out_norm_b = nullptr;
    __half *pres_head_w[3] = {}, *pres_head_b[3] = {};
    __half *dec_norm_w = nullptr, *dec_norm_b = nullptr;
    __half *ref_head_w0 = nullptr, *ref_head_b0 = nullptr;
    __half *ref_head_w1 = nullptr, *ref_head_b1 = nullptr;
    __half *bbox_w[3] = {}, *bbox_b[3] = {};
    __half *rpb_x_w0 = nullptr, *rpb_x_b0 = nullptr, *rpb_x_w1 = nullptr, *rpb_x_b1 = nullptr;
    __half *rpb_y_w0 = nullptr, *rpb_y_b0 = nullptr, *rpb_y_w1 = nullptr, *rpb_y_b1 = nullptr;
    DecLayerWeights dec_layers[6];

    // DotProductScoring
    __half *dp_mlp_w0 = nullptr, *dp_mlp_b0 = nullptr;
    __half *dp_mlp_w1 = nullptr, *dp_mlp_b1 = nullptr;
    __half *dp_mlp_norm_w = nullptr, *dp_mlp_norm_b = nullptr;
    __half *dp_prompt_proj_w = nullptr, *dp_prompt_proj_b = nullptr;
    __half *dp_hs_proj_w = nullptr, *dp_hs_proj_b = nullptr;

    // UniversalSegmentationHead + PixelDecoder
    PackedMhaWeights seg_cross_prompt;
    __half *seg_cnorm_w = nullptr, *seg_cnorm_b = nullptr;
    __half *pix_conv_w[2] = {}, *pix_conv_b[2] = {};
    __half *pix_gn_w[2] = {}, *pix_gn_b[2] = {};
    __half *inst_seg_w = nullptr, *inst_seg_b = nullptr;
    __half *mask_emb_w[3] = {}, *mask_emb_b[3] = {};

    // Static workspaces
    int32_t* tok_ids_dev = nullptr;
    __half *clip_x = nullptr, *clip_tmp = nullptr, *clip_qkv = nullptr;
    __half *clip_q = nullptr, *clip_k = nullptr, *clip_v = nullptr, *clip_attn = nullptr, *clip_mlp = nullptr;

    __half *pos_enc_72_chw = nullptr, *pos_enc_72_hwc = nullptr;
    __half *prompt_33 = nullptr;
    uint8_t* prompt_mask_33 = nullptr;
    __half *cls_a = nullptr, *cls_b = nullptr;

    __half *img_mem = nullptr, *img_tmp = nullptr, *img_qkv = nullptr;
    __half *img_q = nullptr, *img_k = nullptr, *img_v = nullptr, *img_attn = nullptr, *img_mlp = nullptr;
    __half *k_prompt = nullptr, *v_prompt = nullptr;

    float* ref_boxes_dev = nullptr;
    __half *dec_out = nullptr, *dec_pres = nullptr;
    __half *dec_tgt = nullptr, *dec_qpos = nullptr, *dec_tmp = nullptr, *dec_sine = nullptr, *dec_ref_hid = nullptr;
    __half *dec_qkv = nullptr, *dec_q = nullptr, *dec_k = nullptr, *dec_v = nullptr, *dec_attn = nullptr, *dec_mlp = nullptr;
    __half *dec_out_norm = nullptr, *bbox_hid = nullptr, *bbox_hid2 = nullptr, *bbox_delta = nullptr;
    __half *rpb_in = nullptr, *rpb_hid = nullptr, *rpb_y = nullptr, *rpb_x = nullptr;

    __half *pres_hid = nullptr, *pres_hid2 = nullptr, *pres_logit_dev = nullptr;
    __half *dp_p0 = nullptr, *dp_p1 = nullptr, *dp_pooled = nullptr, *dp_pproj = nullptr, *dp_hs = nullptr, *dp_scores = nullptr;

    __half *seg_mem_chw = nullptr, *seg_tmp_a = nullptr, *seg_tmp_b = nullptr, *conv3_ws = nullptr;
    __half *kept_q = nullptr, *kept_emb = nullptr, *kept_emb2 = nullptr;
    float* masks_288_dev = nullptr;
    __half* clip_out_dev = nullptr;

    hipStream_t cap_stream = nullptr;
    hipGraphExec_t clip_graph_exec = nullptr;
    bool clip_graph_tried = false;
    int clip_calls = 0;

    ~HaloSamPcsEngine() {
        if (clip_graph_exec) (void)hipGraphExecDestroy(clip_graph_exec);
        if (cap_stream) (void)hipStreamDestroy(cap_stream);
        for (void* p : owned) (void)hipFree(p);
        owned.clear();
    }
};

namespace {

static void run_packed_mha(
    const PackedMhaWeights& m,
    const __half* q_in, const __half* k_in, const __half* v_in,
    __half* qkv_tmp, __half* q_buf, __half* k_buf, __half* v_buf, __half* attn_buf,
    __half* residual_opt, __half* out_buf,
    int Sq, int Sk, int H, int D_head, int causal,
    const uint8_t* key_pad_mask, const float* attn_bias_f32, hipStream_t stream) {
    int E = H * D_head;
    if (q_in == k_in && k_in == v_in && Sq == Sk) {
        halo_fp16_gemm_bias_res(q_in, m.in_w, m.in_b, nullptr, qkv_tmp, Sq, 3 * E, E, stream);
        int tot = Sq * E;
        hipLaunchKernelGGL(split_qkv_packed_kernel, dim3((tot + 255) / 256), dim3(256), 0, stream,
                           qkv_tmp, q_buf, k_buf, v_buf, Sq, E);
    } else {
        halo_fp16_gemm_bias_res(q_in, m.in_w,                  m.in_b,         nullptr, q_buf, Sq, E, E, stream);
        halo_fp16_gemm_bias_res(k_in, m.in_w + E * E,          m.in_b + E,     nullptr, k_buf, Sk, E, E, stream);
        halo_fp16_gemm_bias_res(v_in, m.in_w + 2 * E * E,      m.in_b + 2 * E, nullptr, v_buf, Sk, E, E, stream);
    }
    halo_mha_f16(q_buf, k_buf, v_buf, attn_buf, Sq, Sk, H, D_head,
                 1.0f / sqrtf(static_cast<float>(D_head)), causal, key_pad_mask, attn_bias_f32, stream);
    halo_fp16_gemm_bias_res(attn_buf, m.out_w, m.out_b, residual_opt, out_buf, Sq, E, E, stream);
}

static void run_clip_layers(HaloSamPcsEngine* eng, __half* out_dev, hipStream_t stream) {
    hipLaunchKernelGGL(clip_add_pos_embed_kernel, dim3((32 * 1024 + 255) / 256), dim3(256), 0, stream,
                       eng->clip_x, eng->pos_embed, 32 * 1024);

    for (int i = 0; i < 24; ++i) {
        const ClipBlockWeights& b = eng->clip_blocks[i];
        halo_layernorm_fp16(eng->clip_x, b.ln1_w, b.ln1_b, eng->clip_tmp, 32, 1024, 1e-5f, stream);
        run_packed_mha(b.attn, eng->clip_tmp, eng->clip_tmp, eng->clip_tmp,
                       eng->clip_qkv, eng->clip_q, eng->clip_k, eng->clip_v, eng->clip_attn,
                       eng->clip_x, eng->clip_tmp, 32, 32, 16, 64, 1, nullptr, nullptr, stream);
        HIP_CHECK(hipMemcpyAsync(eng->clip_x, eng->clip_tmp, 32 * 1024 * sizeof(__half), hipMemcpyDeviceToDevice, stream));

        halo_layernorm_fp16(eng->clip_x, b.ln2_w, b.ln2_b, eng->clip_tmp, 32, 1024, 1e-5f, stream);
        halo_fp16_gemm_bias_res(eng->clip_tmp, b.fc_w, b.fc_b, nullptr, eng->clip_mlp, 32, 4096, 1024, stream);
        halo_gelu_fp16(eng->clip_mlp, eng->clip_mlp, 32 * 4096, stream);
        halo_fp16_gemm_bias_res(eng->clip_mlp, b.proj_w, b.proj_b, eng->clip_x, eng->clip_tmp, 32, 1024, 4096, stream);
        HIP_CHECK(hipMemcpyAsync(eng->clip_x, eng->clip_tmp, 32 * 1024 * sizeof(__half), hipMemcpyDeviceToDevice, stream));
    }

    halo_layernorm_fp16(eng->clip_x, eng->ln_final_w, eng->ln_final_b, eng->clip_tmp, 32, 1024, 1e-5f, stream);
    halo_fp16_gemm_bias_res(eng->clip_tmp, eng->resizer_w, eng->resizer_b, nullptr,
                            out_dev, 32, 256, 1024, stream);
}

}  // namespace

extern "C" {

HaloSamPcsEngine* halo_pcs_create(const char* pcs_safetensors_path, int verbose) {
    halo_fp16_gemm_init();
    auto* eng = new HaloSamPcsEngine();
    if (!eng->st_pcs.open_file(pcs_safetensors_path)) { delete eng; return nullptr; }
    HaloStFile& st = eng->st_pcs;
    auto alloc_gpu = [&](size_t bytes) -> void* {
        void* p = nullptr;
        HIP_CHECK(hipMalloc(&p, bytes));
        eng->owned.push_back(p);
        return p;
    };

    // CLIP text encoder (demand-page token_embedding via mmap — saves ~96 MiB GPU GTT!)
    auto tok_it = st.meta.find("backbone.language_backbone.encoder.token_embedding.weight");
    if (tok_it == st.meta.end() || tok_it->second.shape.size() != 2 || tok_it->second.shape[1] != 1024) {
        delete eng;
        return nullptr;
    }
    eng->clip_vocab = static_cast<int>(tok_it->second.shape[0]);
    eng->tok_embed_mmap = reinterpret_cast<const __half*>(st.data_base + tok_it->second.off0);
    madvise(st.mapped, st.file_sz, MADV_RANDOM);
    eng->pos_embed  = st.upload<__half>(eng->owned, "backbone.language_backbone.encoder.positional_embedding");
    eng->ln_final_w = st.upload<__half>(eng->owned, "backbone.language_backbone.encoder.ln_final.weight");
    eng->ln_final_b = st.upload<__half>(eng->owned, "backbone.language_backbone.encoder.ln_final.bias");
    eng->resizer_w  = st.upload<__half>(eng->owned, "backbone.language_backbone.resizer.weight");
    eng->resizer_b  = st.upload<__half>(eng->owned, "backbone.language_backbone.resizer.bias");

    for (int i = 0; i < 24; ++i) {
        std::string pfx = "backbone.language_backbone.encoder.transformer.resblocks." + std::to_string(i);
        ClipBlockWeights& b = eng->clip_blocks[i];
        b.attn   = load_packed_mha(eng->owned, st, pfx + ".attn");
        b.ln1_w  = st.upload<__half>(eng->owned, pfx + ".ln_1.weight");
        b.ln1_b  = st.upload<__half>(eng->owned, pfx + ".ln_1.bias");
        b.ln2_w  = st.upload<__half>(eng->owned, pfx + ".ln_2.weight");
        b.ln2_b  = st.upload<__half>(eng->owned, pfx + ".ln_2.bias");
        b.fc_w   = st.upload<__half>(eng->owned, pfx + ".mlp.c_fc.weight");
        b.fc_b   = st.upload<__half>(eng->owned, pfx + ".mlp.c_fc.bias");
        b.proj_w = st.upload<__half>(eng->owned, pfx + ".mlp.c_proj.weight");
        b.proj_b = st.upload<__half>(eng->owned, pfx + ".mlp.c_proj.bias");
    }

    // SequenceGeometryEncoder
    eng->cls_embed      = st.upload<__half>(eng->owned, "geometry_encoder.cls_embed.weight");
    eng->geo_final_w    = st.upload<__half>(eng->owned, "geometry_encoder.final_proj.weight");
    eng->geo_final_b    = st.upload<__half>(eng->owned, "geometry_encoder.final_proj.bias");
    eng->geo_norm_w     = st.upload<__half>(eng->owned, "geometry_encoder.norm.weight");
    eng->geo_norm_b     = st.upload<__half>(eng->owned, "geometry_encoder.norm.bias");
    eng->geo_enc_norm_w = st.upload<__half>(eng->owned, "geometry_encoder.encode_norm.weight");
    eng->geo_enc_norm_b = st.upload<__half>(eng->owned, "geometry_encoder.encode_norm.bias");

    auto load_enc_layer = [&](EncLayerWeights& l, const std::string& pfx) {
        l.self_attn  = load_packed_mha(eng->owned, st, pfx + ".self_attn");
        l.cross_attn = load_packed_mha(eng->owned, st, pfx + ".cross_attn_image");
        l.norm1_w = st.upload<__half>(eng->owned, pfx + ".norm1.weight");
        l.norm1_b = st.upload<__half>(eng->owned, pfx + ".norm1.bias");
        l.norm2_w = st.upload<__half>(eng->owned, pfx + ".norm2.weight");
        l.norm2_b = st.upload<__half>(eng->owned, pfx + ".norm2.bias");
        l.norm3_w = st.upload<__half>(eng->owned, pfx + ".norm3.weight");
        l.norm3_b = st.upload<__half>(eng->owned, pfx + ".norm3.bias");
        l.lin1_w  = st.upload<__half>(eng->owned, pfx + ".linear1.weight");
        l.lin1_b  = st.upload<__half>(eng->owned, pfx + ".linear1.bias");
        l.lin2_w  = st.upload<__half>(eng->owned, pfx + ".linear2.weight");
        l.lin2_b  = st.upload<__half>(eng->owned, pfx + ".linear2.bias");
    };
    for (int i = 0; i < 3; ++i) {
        load_enc_layer(eng->geo_encode[i], "geometry_encoder.encode." + std::to_string(i));
    }
    for (int i = 0; i < 6; ++i) {
        load_enc_layer(eng->enc_layers[i], "transformer.encoder.layers." + std::to_string(i));
    }

    // TransformerDecoder
    eng->query_embed = st.upload<__half>(eng->owned, "transformer.decoder.query_embed.weight");
    std::vector<__half> raw_ref(200 * 4);
    st.copy_host("transformer.decoder.reference_points.weight", raw_ref.data(), 200 * 4 * sizeof(__half));
    eng->ref_points_init.resize(200 * 4);
    for (int i = 0; i < 200 * 4; ++i) {
        eng->ref_points_init[i] = 1.0f / (1.0f + expf(-__half2float(raw_ref[i])));
    }
    eng->presence_token  = st.upload<__half>(eng->owned, "transformer.decoder.presence_token.weight");
    eng->pres_out_norm_w = st.upload<__half>(eng->owned, "transformer.decoder.presence_token_out_norm.weight");
    eng->pres_out_norm_b = st.upload<__half>(eng->owned, "transformer.decoder.presence_token_out_norm.bias");
    for (int j = 0; j < 3; ++j) {
        eng->pres_head_w[j] = st.upload<__half>(eng->owned, "transformer.decoder.presence_token_head.layers." + std::to_string(j) + ".weight");
        eng->pres_head_b[j] = st.upload<__half>(eng->owned, "transformer.decoder.presence_token_head.layers." + std::to_string(j) + ".bias");
        eng->bbox_w[j]      = st.upload<__half>(eng->owned, "transformer.decoder.bbox_embed.layers." + std::to_string(j) + ".weight");
        eng->bbox_b[j]      = st.upload<__half>(eng->owned, "transformer.decoder.bbox_embed.layers." + std::to_string(j) + ".bias");
        eng->mask_emb_w[j]  = st.upload<__half>(eng->owned, "segmentation_head.mask_predictor.mask_embed.layers." + std::to_string(j) + ".weight");
        eng->mask_emb_b[j]  = st.upload<__half>(eng->owned, "segmentation_head.mask_predictor.mask_embed.layers." + std::to_string(j) + ".bias");
    }
    eng->dec_norm_w  = st.upload<__half>(eng->owned, "transformer.decoder.norm.weight");
    eng->dec_norm_b  = st.upload<__half>(eng->owned, "transformer.decoder.norm.bias");
    eng->ref_head_w0 = st.upload<__half>(eng->owned, "transformer.decoder.ref_point_head.layers.0.weight");
    eng->ref_head_b0 = st.upload<__half>(eng->owned, "transformer.decoder.ref_point_head.layers.0.bias");
    eng->ref_head_w1 = st.upload<__half>(eng->owned, "transformer.decoder.ref_point_head.layers.1.weight");
    eng->ref_head_b1 = st.upload<__half>(eng->owned, "transformer.decoder.ref_point_head.layers.1.bias");
    eng->rpb_x_w0    = st.upload<__half>(eng->owned, "transformer.decoder.boxRPB_embed_x.layers.0.weight");
    eng->rpb_x_b0    = st.upload<__half>(eng->owned, "transformer.decoder.boxRPB_embed_x.layers.0.bias");
    eng->rpb_x_w1    = st.upload<__half>(eng->owned, "transformer.decoder.boxRPB_embed_x.layers.1.weight");
    eng->rpb_x_b1    = st.upload<__half>(eng->owned, "transformer.decoder.boxRPB_embed_x.layers.1.bias");
    eng->rpb_y_w0    = st.upload<__half>(eng->owned, "transformer.decoder.boxRPB_embed_y.layers.0.weight");
    eng->rpb_y_b0    = st.upload<__half>(eng->owned, "transformer.decoder.boxRPB_embed_y.layers.0.bias");
    eng->rpb_y_w1    = st.upload<__half>(eng->owned, "transformer.decoder.boxRPB_embed_y.layers.1.weight");
    eng->rpb_y_b1    = st.upload<__half>(eng->owned, "transformer.decoder.boxRPB_embed_y.layers.1.bias");

    for (int i = 0; i < 6; ++i) {
        std::string pfx = "transformer.decoder.layers." + std::to_string(i);
        DecLayerWeights& d = eng->dec_layers[i];
        d.self_attn     = load_packed_mha(eng->owned, st, pfx + ".self_attn");
        d.ca_text       = load_packed_mha(eng->owned, st, pfx + ".ca_text");
        d.cross_attn    = load_packed_mha(eng->owned, st, pfx + ".cross_attn");
        d.norm1_w       = st.upload<__half>(eng->owned, pfx + ".norm1.weight");
        d.norm1_b       = st.upload<__half>(eng->owned, pfx + ".norm1.bias");
        d.catext_norm_w = st.upload<__half>(eng->owned, pfx + ".catext_norm.weight");
        d.catext_norm_b = st.upload<__half>(eng->owned, pfx + ".catext_norm.bias");
        d.norm2_w       = st.upload<__half>(eng->owned, pfx + ".norm2.weight");
        d.norm2_b       = st.upload<__half>(eng->owned, pfx + ".norm2.bias");
        d.norm3_w       = st.upload<__half>(eng->owned, pfx + ".norm3.weight");
        d.norm3_b       = st.upload<__half>(eng->owned, pfx + ".norm3.bias");
        d.lin1_w        = st.upload<__half>(eng->owned, pfx + ".linear1.weight");
        d.lin1_b        = st.upload<__half>(eng->owned, pfx + ".linear1.bias");
        d.lin2_w        = st.upload<__half>(eng->owned, pfx + ".linear2.weight");
        d.lin2_b        = st.upload<__half>(eng->owned, pfx + ".linear2.bias");
    }

    // DotProductScoring
    eng->dp_mlp_w0         = st.upload<__half>(eng->owned, "dot_prod_scoring.prompt_mlp.layers.0.weight");
    eng->dp_mlp_b0         = st.upload<__half>(eng->owned, "dot_prod_scoring.prompt_mlp.layers.0.bias");
    eng->dp_mlp_w1         = st.upload<__half>(eng->owned, "dot_prod_scoring.prompt_mlp.layers.1.weight");
    eng->dp_mlp_b1         = st.upload<__half>(eng->owned, "dot_prod_scoring.prompt_mlp.layers.1.bias");
    eng->dp_mlp_norm_w     = st.upload<__half>(eng->owned, "dot_prod_scoring.prompt_mlp.out_norm.weight");
    eng->dp_mlp_norm_b     = st.upload<__half>(eng->owned, "dot_prod_scoring.prompt_mlp.out_norm.bias");
    eng->dp_prompt_proj_w  = st.upload<__half>(eng->owned, "dot_prod_scoring.prompt_proj.weight");
    eng->dp_prompt_proj_b  = st.upload<__half>(eng->owned, "dot_prod_scoring.prompt_proj.bias");
    eng->dp_hs_proj_w      = st.upload<__half>(eng->owned, "dot_prod_scoring.hs_proj.weight");
    eng->dp_hs_proj_b      = st.upload<__half>(eng->owned, "dot_prod_scoring.hs_proj.bias");

    // SegmentationHead
    eng->seg_cross_prompt = load_packed_mha(eng->owned, st, "segmentation_head.cross_attend_prompt");
    eng->seg_cnorm_w      = st.upload<__half>(eng->owned, "segmentation_head.cross_attn_norm.weight");
    eng->seg_cnorm_b      = st.upload<__half>(eng->owned, "segmentation_head.cross_attn_norm.bias");
    for (int j = 0; j < 2; ++j) {
        eng->pix_conv_w[j] = st.upload<__half>(eng->owned, "segmentation_head.pixel_decoder.conv_layers." + std::to_string(j) + ".weight");
        eng->pix_conv_b[j] = st.upload<__half>(eng->owned, "segmentation_head.pixel_decoder.conv_layers." + std::to_string(j) + ".bias");
        eng->pix_gn_w[j]   = st.upload<__half>(eng->owned, "segmentation_head.pixel_decoder.norms." + std::to_string(j) + ".weight");
        eng->pix_gn_b[j]   = st.upload<__half>(eng->owned, "segmentation_head.pixel_decoder.norms." + std::to_string(j) + ".bias");
    }
    eng->inst_seg_w = st.upload<__half>(eng->owned, "segmentation_head.instance_seg_head.weight");
    eng->inst_seg_b = st.upload<__half>(eng->owned, "segmentation_head.instance_seg_head.bias");

    // Static workspaces
    eng->tok_ids_dev = static_cast<int32_t*>(alloc_gpu(32 * sizeof(int32_t)));
    eng->clip_x      = static_cast<__half*>(alloc_gpu(32 * 1024 * sizeof(__half)));
    eng->clip_tmp    = static_cast<__half*>(alloc_gpu(32 * 1024 * sizeof(__half)));
    eng->clip_qkv    = static_cast<__half*>(alloc_gpu(32 * 3072 * sizeof(__half)));
    eng->clip_q      = static_cast<__half*>(alloc_gpu(32 * 1024 * sizeof(__half)));
    eng->clip_k      = static_cast<__half*>(alloc_gpu(32 * 1024 * sizeof(__half)));
    eng->clip_v      = static_cast<__half*>(alloc_gpu(32 * 1024 * sizeof(__half)));
    eng->clip_attn   = static_cast<__half*>(alloc_gpu(32 * 1024 * sizeof(__half)));
    eng->clip_mlp     = static_cast<__half*>(alloc_gpu(32 * 4096 * sizeof(__half)));
    eng->clip_out_dev = static_cast<__half*>(alloc_gpu(32 * 256 * sizeof(__half)));

    eng->pos_enc_72_chw = static_cast<__half*>(alloc_gpu(256ULL * 72 * 72 * sizeof(__half)));
    eng->pos_enc_72_hwc = static_cast<__half*>(alloc_gpu(5184ULL * 256 * sizeof(__half)));
    halo_sin_pos_enc_2d_f16(72, 72, 256, eng->pos_enc_72_chw, 0);
    halo_transpose_chw_to_hwc_f16(eng->pos_enc_72_chw, eng->pos_enc_72_hwc, 256, 5184, 0);
    HIP_CHECK(hipDeviceSynchronize());

    eng->prompt_33      = static_cast<__half*>(alloc_gpu(33 * 256 * sizeof(__half)));
    eng->prompt_mask_33 = static_cast<uint8_t*>(alloc_gpu(33));
    eng->cls_a          = static_cast<__half*>(alloc_gpu(256 * sizeof(__half)));
    eng->cls_b          = static_cast<__half*>(alloc_gpu(256 * sizeof(__half)));

    eng->img_mem  = static_cast<__half*>(alloc_gpu(5184ULL * 256 * sizeof(__half)));
    eng->img_tmp  = static_cast<__half*>(alloc_gpu(5184ULL * 256 * sizeof(__half)));
    eng->img_qkv  = static_cast<__half*>(alloc_gpu(5184ULL * 768 * sizeof(__half)));
    eng->img_q    = static_cast<__half*>(alloc_gpu(5184ULL * 256 * sizeof(__half)));
    eng->img_k    = static_cast<__half*>(alloc_gpu(5184ULL * 256 * sizeof(__half)));
    eng->img_v    = static_cast<__half*>(alloc_gpu(5184ULL * 256 * sizeof(__half)));
    eng->img_attn = static_cast<__half*>(alloc_gpu(5184ULL * 256 * sizeof(__half)));
    eng->img_mlp  = static_cast<__half*>(alloc_gpu(5184ULL * 2048 * sizeof(__half)));
    eng->k_prompt = static_cast<__half*>(alloc_gpu(33ULL * 256 * sizeof(__half)));
    eng->v_prompt = static_cast<__half*>(alloc_gpu(33ULL * 256 * sizeof(__half)));

    eng->ref_boxes_dev = static_cast<float*>(alloc_gpu(200 * 4 * sizeof(float)));
    eng->dec_out       = static_cast<__half*>(alloc_gpu(200 * 256 * sizeof(__half)));
    eng->dec_pres      = static_cast<__half*>(alloc_gpu(256 * sizeof(__half)));
    eng->dec_tgt       = static_cast<__half*>(alloc_gpu(201 * 256 * sizeof(__half)));
    eng->dec_qpos      = static_cast<__half*>(alloc_gpu(201 * 256 * sizeof(__half)));
    eng->dec_tmp       = static_cast<__half*>(alloc_gpu(201 * 256 * sizeof(__half)));
    eng->dec_sine      = static_cast<__half*>(alloc_gpu(200 * 512 * sizeof(__half)));
    eng->dec_ref_hid   = static_cast<__half*>(alloc_gpu(200 * 256 * sizeof(__half)));
    eng->dec_qkv       = static_cast<__half*>(alloc_gpu(201 * 768 * sizeof(__half)));
    eng->dec_q         = static_cast<__half*>(alloc_gpu(201 * 256 * sizeof(__half)));
    eng->dec_k         = static_cast<__half*>(alloc_gpu(201 * 256 * sizeof(__half)));
    eng->dec_v         = static_cast<__half*>(alloc_gpu(201 * 256 * sizeof(__half)));
    eng->dec_attn      = static_cast<__half*>(alloc_gpu(201 * 256 * sizeof(__half)));
    eng->dec_mlp       = static_cast<__half*>(alloc_gpu(201 * 2048 * sizeof(__half)));
    eng->dec_out_norm  = static_cast<__half*>(alloc_gpu(200 * 256 * sizeof(__half)));
    eng->bbox_hid      = static_cast<__half*>(alloc_gpu(200 * 256 * sizeof(__half)));
    eng->bbox_hid2     = static_cast<__half*>(alloc_gpu(200 * 256 * sizeof(__half)));
    eng->bbox_delta    = static_cast<__half*>(alloc_gpu(200 * 4 * sizeof(__half)));

    eng->rpb_in       = static_cast<__half*>(alloc_gpu(2ULL * 200 * 72 * 2 * sizeof(__half)));
    eng->rpb_hid      = static_cast<__half*>(alloc_gpu(200 * 72 * 256 * sizeof(__half)));
    eng->rpb_y        = static_cast<__half*>(alloc_gpu(200 * 72 * 8 * sizeof(__half)));
    eng->rpb_x        = static_cast<__half*>(alloc_gpu(200 * 72 * 8 * sizeof(__half)));

    eng->pres_hid       = static_cast<__half*>(alloc_gpu(256 * sizeof(__half)));
    eng->pres_hid2      = static_cast<__half*>(alloc_gpu(256 * sizeof(__half)));
    eng->pres_logit_dev = static_cast<__half*>(alloc_gpu(16 * sizeof(__half)));

    eng->dp_p0     = static_cast<__half*>(alloc_gpu(33 * 2048 * sizeof(__half)));
    eng->dp_p1     = static_cast<__half*>(alloc_gpu(33 * 256 * sizeof(__half)));
    eng->dp_pooled = static_cast<__half*>(alloc_gpu(256 * sizeof(__half)));
    eng->dp_pproj  = static_cast<__half*>(alloc_gpu(256 * sizeof(__half)));
    eng->dp_hs     = static_cast<__half*>(alloc_gpu(200 * 256 * sizeof(__half)));
    eng->dp_scores = static_cast<__half*>(alloc_gpu(200 * sizeof(__half)));

    eng->seg_mem_chw = static_cast<__half*>(alloc_gpu(256ULL * 72 * 72 * sizeof(__half)));
    eng->seg_tmp_a   = static_cast<__half*>(alloc_gpu(256ULL * 288 * 288 * sizeof(__half)));
    eng->seg_tmp_b   = static_cast<__half*>(alloc_gpu(256ULL * 288 * 288 * sizeof(__half)));
    eng->conv3_ws    = static_cast<__half*>(alloc_gpu(72ULL * 288 * (256 * 9 + 256) * sizeof(__half)));
    eng->kept_q      = static_cast<__half*>(alloc_gpu(200 * 256 * sizeof(__half)));
    eng->kept_emb    = static_cast<__half*>(alloc_gpu(200 * 256 * sizeof(__half)));
    eng->kept_emb2   = static_cast<__half*>(alloc_gpu(200 * 256 * sizeof(__half)));
    eng->masks_288_dev = static_cast<float*>(alloc_gpu(200ULL * 288 * 288 * sizeof(float)));

    if (verbose) {
        printf("HaloSamPcsEngine loaded %s\n", pcs_safetensors_path);
    }
    return eng;
}

void halo_pcs_destroy(HaloSamPcsEngine* eng) {
    delete eng;
}

int halo_pcs_encode_text(
    HaloSamPcsEngine* eng,
    const int32_t* token_ids_32,
    __half* out_text_32x256_dev,
    uint8_t* out_pad_mask_32_dev,
    hipStream_t stream) {
    if (!eng || !token_ids_32 || !out_text_32x256_dev || !out_pad_mask_32_dev) return -1;

    uint8_t h_pad[32];
    __half h_emb[32 * 1024];
    for (int i = 0; i < 32; ++i) {
        int tid = token_ids_32[i];
        h_pad[i] = (tid == 0) ? 1 : 0;
        if (tid < 0 || tid >= eng->clip_vocab) tid = 0;
        std::memcpy(h_emb + static_cast<size_t>(i) * 1024,
                    eng->tok_embed_mmap + static_cast<size_t>(tid) * 1024,
                    1024 * sizeof(__half));
    }
    HIP_CHECK(hipMemcpyAsync(eng->clip_x, h_emb, sizeof(h_emb), hipMemcpyHostToDevice, stream));
    HIP_CHECK(hipMemcpyAsync(out_pad_mask_32_dev, h_pad, 32, hipMemcpyHostToDevice, stream));

    if (eng->clip_graph_exec) {
        HIP_CHECK(hipGraphLaunch(eng->clip_graph_exec, stream));
    } else if (eng->clip_calls >= 1 && !eng->clip_graph_tried) {
        eng->clip_graph_tried = true;
        HIP_CHECK(hipStreamSynchronize(stream));
        if (hipStreamCreateWithFlags(&eng->cap_stream, hipStreamNonBlocking) == hipSuccess) {
            hipGraph_t graph = nullptr;
            if (hipStreamBeginCapture(eng->cap_stream, hipStreamCaptureModeThreadLocal) == hipSuccess) {
                run_clip_layers(eng, eng->clip_out_dev, eng->cap_stream);
                if (hipStreamEndCapture(eng->cap_stream, &graph) == hipSuccess && graph != nullptr) {
                    if (hipGraphInstantiate(&eng->clip_graph_exec, graph, nullptr, nullptr, 0) != hipSuccess) {
                        eng->clip_graph_exec = nullptr;
                    }
                    (void)hipGraphDestroy(graph);
                }
            }
        }
        if (eng->clip_graph_exec) {
            HIP_CHECK(hipGraphLaunch(eng->clip_graph_exec, stream));
        } else {
            run_clip_layers(eng, eng->clip_out_dev, stream);
        }
    } else {
        run_clip_layers(eng, eng->clip_out_dev, stream);
    }
    ++eng->clip_calls;

    HIP_CHECK(hipMemcpyAsync(out_text_32x256_dev, eng->clip_out_dev,
                             32 * 256 * sizeof(__half), hipMemcpyDeviceToDevice, stream));
    return 0;
}

}  // extern "C"

static int pcs_decode_internal(
    HaloSamPcsEngine* eng,
    const HaloVisionOutputs* vis,
    const __half* text_32x256_dev,
    const uint8_t* pad_mask_32_dev,
    float score_threshold,
    int max_dets,
    float* out_boxes_xyxy_norm_host,
    float* out_scores_host,
    float* out_masks_288_host_opt,
    const float** out_masks_288_dev_opt,
    int* out_num_dets,
    hipStream_t stream) {
    if (!eng || !vis || !text_32x256_dev || !pad_mask_32_dev || !out_num_dets) return -1;

    // 1. Visual features [256, 72, 72] -> [5184, 256]
    halo_transpose_chw_to_hwc_f16(vis->pcs_fpn[2], eng->img_mem, 256, 5184, stream);

    // 2. SequenceGeometryEncoder (text-only CLS path)
    // norm(final_proj(cls_embed)) -> 3 pre-norm encode layers -> encode_norm
    halo_fp16_gemm_bias_res(eng->cls_embed, eng->geo_final_w, eng->geo_final_b, nullptr, eng->cls_b, 1, 256, 256, stream);
    halo_layernorm_fp16(eng->cls_b, eng->geo_norm_w, eng->geo_norm_b, eng->cls_a, 1, 256, 1e-5f, stream);

    for (int i = 0; i < 3; ++i) {
        const EncLayerWeights& l = eng->geo_encode[i];
        // self_attn (pre-norm, Sq=1, pos_enc_at_attn=False)
        halo_layernorm_fp16(eng->cls_a, l.norm1_w, l.norm1_b, eng->cls_b, 1, 256, 1e-5f, stream);
        run_packed_mha(l.self_attn, eng->cls_b, eng->cls_b, eng->cls_b,
                       eng->dec_qkv, eng->dec_q, eng->dec_k, eng->dec_v, eng->dec_attn,
                       eng->cls_a, eng->cls_b, 1, 1, 8, 32, 0, nullptr, nullptr, stream);
        HIP_CHECK(hipMemcpyAsync(eng->cls_a, eng->cls_b, 256 * sizeof(__half), hipMemcpyDeviceToDevice, stream));

        // cross_attn_image (pre-norm, pos_enc_at_cross_attn_queries=False, keys=True)
        halo_layernorm_fp16(eng->cls_a, l.norm2_w, l.norm2_b, eng->cls_b, 1, 256, 1e-5f, stream);
        halo_add_f16(eng->img_mem, eng->pos_enc_72_hwc, eng->img_tmp, 5184ULL * 256, stream);
        run_packed_mha(l.cross_attn, eng->cls_b, eng->img_tmp, eng->img_mem,
                       nullptr, eng->dec_q, eng->img_k, eng->img_v, eng->dec_attn,
                       eng->cls_a, eng->cls_b, 1, 5184, 8, 32, 0, nullptr, nullptr, stream);
        HIP_CHECK(hipMemcpyAsync(eng->cls_a, eng->cls_b, 256 * sizeof(__half), hipMemcpyDeviceToDevice, stream));

        // FFN (ReLU, pre-norm)
        halo_layernorm_fp16(eng->cls_a, l.norm3_w, l.norm3_b, eng->cls_b, 1, 256, 1e-5f, stream);
        halo_fp16_gemm_bias_res(eng->cls_b, l.lin1_w, l.lin1_b, nullptr, eng->dec_mlp, 1, 2048, 256, stream);
        halo_relu_f16(eng->dec_mlp, eng->dec_mlp, 2048, stream);
        halo_fp16_gemm_bias_res(eng->dec_mlp, l.lin2_w, l.lin2_b, eng->cls_a, eng->cls_b, 1, 256, 2048, stream);
        HIP_CHECK(hipMemcpyAsync(eng->cls_a, eng->cls_b, 256 * sizeof(__half), hipMemcpyDeviceToDevice, stream));
    }
    halo_layernorm_fp16(eng->cls_a, eng->geo_enc_norm_w, eng->geo_enc_norm_b, eng->cls_b, 1, 256, 1e-5f, stream);

    hipLaunchKernelGGL(concat_prompt_cls_kernel, dim3((33 * 256 + 255) / 256), dim3(256), 0, stream,
                       text_32x256_dev, pad_mask_32_dev, eng->cls_b, eng->prompt_33, eng->prompt_mask_33);

    // 3. TransformerEncoderFusion (6 layers, pre_norm=True)
    for (int i = 0; i < 6; ++i) {
        const EncLayerWeights& l = eng->enc_layers[i];
        // self_attn (pos_enc_at_attn=True: q=k=norm1+pos, v=norm1)
        halo_layernorm_fp16(eng->img_mem, l.norm1_w, l.norm1_b, eng->img_tmp, 5184, 256, 1e-5f, stream);
        halo_add_f16(eng->img_tmp, eng->pos_enc_72_hwc, eng->img_attn, 5184ULL * 256, stream);
        halo_fp16_gemm_bias_res(eng->img_attn, l.self_attn.in_w,           l.self_attn.in_b,       nullptr, eng->img_q, 5184, 256, 256, stream);
        halo_fp16_gemm_bias_res(eng->img_attn, l.self_attn.in_w + 256*256, l.self_attn.in_b + 256, nullptr, eng->img_k, 5184, 256, 256, stream);
        halo_fp16_gemm_bias_res(eng->img_tmp,  l.self_attn.in_w + 512*256, l.self_attn.in_b + 512, nullptr, eng->img_v, 5184, 256, 256, stream);
        halo_mha_f16(eng->img_q, eng->img_k, eng->img_v, eng->img_attn, 5184, 5184, 8, 32,
                     1.0f / sqrtf(32.0f), 0, nullptr, nullptr, stream);
        halo_fp16_gemm_bias_res(eng->img_attn, l.self_attn.out_w, l.self_attn.out_b, eng->img_mem,
                                eng->img_tmp, 5184, 256, 256, stream);
        HIP_CHECK(hipMemcpyAsync(eng->img_mem, eng->img_tmp, 5184ULL * 256 * sizeof(__half), hipMemcpyDeviceToDevice, stream));

        // cross_attn_image (q=norm2, k=v=prompt_33, no pos enc)
        halo_layernorm_fp16(eng->img_mem, l.norm2_w, l.norm2_b, eng->img_tmp, 5184, 256, 1e-5f, stream);
        run_packed_mha(l.cross_attn, eng->img_tmp, eng->prompt_33, eng->prompt_33,
                       nullptr, eng->img_q, eng->k_prompt, eng->v_prompt, eng->img_attn,
                       eng->img_mem, eng->img_tmp, 5184, 33, 8, 32, 0, eng->prompt_mask_33, nullptr, stream);
        HIP_CHECK(hipMemcpyAsync(eng->img_mem, eng->img_tmp, 5184ULL * 256 * sizeof(__half), hipMemcpyDeviceToDevice, stream));

        // FFN (ReLU)
        halo_layernorm_fp16(eng->img_mem, l.norm3_w, l.norm3_b, eng->img_tmp, 5184, 256, 1e-5f, stream);
        halo_fp16_gemm_bias_res(eng->img_tmp, l.lin1_w, l.lin1_b, nullptr, eng->img_mlp, 5184, 2048, 256, stream);
        halo_relu_f16(eng->img_mlp, eng->img_mlp, 5184ULL * 2048, stream);
        halo_fp16_gemm_bias_res(eng->img_mlp, l.lin2_w, l.lin2_b, eng->img_mem, eng->img_tmp, 5184, 256, 2048, stream);
        HIP_CHECK(hipMemcpyAsync(eng->img_mem, eng->img_tmp, 5184ULL * 256 * sizeof(__half), hipMemcpyDeviceToDevice, stream));
    }

    // 4. TransformerDecoder (6 layers, 200 queries + 1 presence_token, box_refine=True, boxRPB="log")
    HIP_CHECK(hipMemcpyAsync(eng->dec_out, eng->query_embed, 200 * 256 * sizeof(__half), hipMemcpyDeviceToDevice, stream));
    HIP_CHECK(hipMemcpyAsync(eng->dec_pres, eng->presence_token, 256 * sizeof(__half), hipMemcpyDeviceToDevice, stream));
    HIP_CHECK(hipMemcpyAsync(eng->ref_boxes_dev, eng->ref_points_init.data(), 200 * 4 * sizeof(float), hipMemcpyHostToDevice, stream));

    for (int l_idx = 0; l_idx < 6; ++l_idx) {
        const DecLayerWeights& dl = eng->dec_layers[l_idx];

        // Conditional query pos: gen_sineembed_for_position -> ref_point_head
        hipLaunchKernelGGL(gen_sine_embed_4d_kernel, dim3((200 * 512 + 255) / 256), dim3(256), 0, stream,
                           eng->ref_boxes_dev, eng->dec_sine, 200, 256);
        halo_fp16_gemm_bias_res(eng->dec_sine, eng->ref_head_w0, eng->ref_head_b0, nullptr, eng->dec_ref_hid, 200, 256, 512, stream);
        halo_relu_f16(eng->dec_ref_hid, eng->dec_ref_hid, 200 * 256, stream);
        halo_fp16_gemm_bias_res(eng->dec_ref_hid, eng->ref_head_w1, eng->ref_head_b1, nullptr, eng->dec_out_norm, 200, 256, 256, stream);

        // boxRPB="log" matrix [8, 201, 5184]
        hipLaunchKernelGGL(build_rpb_deltas_kernel, dim3((200 * 72 + 255) / 256), dim3(256), 0, stream,
                           eng->ref_boxes_dev, eng->rpb_in, eng->rpb_in + 200 * 72 * 2, 200, 72, 72);
        // Y embed
        halo_fp16_gemm_bias_res(eng->rpb_in, eng->rpb_y_w0, eng->rpb_y_b0, nullptr, eng->rpb_hid, 200 * 72, 256, 2, stream);
        halo_relu_f16(eng->rpb_hid, eng->rpb_hid, 200ULL * 72 * 256, stream);
        halo_fp16_gemm_bias_res(eng->rpb_hid, eng->rpb_y_w1, eng->rpb_y_b1, nullptr, eng->rpb_y, 200 * 72, 8, 256, stream);
        // X embed
        halo_fp16_gemm_bias_res(eng->rpb_in + 200 * 72 * 2, eng->rpb_x_w0, eng->rpb_x_b0, nullptr, eng->rpb_hid, 200 * 72, 256, 2, stream);
        halo_relu_f16(eng->rpb_hid, eng->rpb_hid, 200ULL * 72 * 256, stream);
        halo_fp16_gemm_bias_res(eng->rpb_hid, eng->rpb_x_w1, eng->rpb_x_b1, nullptr, eng->rpb_x, 200 * 72, 8, 256, stream);

        // Prepend presence_token -> dec_tgt [201, 256], dec_qpos [201, 256]
        hipLaunchKernelGGL(prepend_presence_kernel, dim3((201 * 256 + 255) / 256), dim3(256), 0, stream,
                           eng->dec_pres, eng->dec_out, eng->dec_out_norm, eng->dec_tgt, eng->dec_qpos, 200, 256);

        // Post-norm Self-Attention
        halo_add_f16(eng->dec_tgt, eng->dec_qpos, eng->dec_tmp, 201 * 256, stream);
        halo_fp16_gemm_bias_res(eng->dec_tmp, dl.self_attn.in_w,           dl.self_attn.in_b,       nullptr, eng->dec_q, 201, 256, 256, stream);
        halo_fp16_gemm_bias_res(eng->dec_tmp, dl.self_attn.in_w + 256*256, dl.self_attn.in_b + 256, nullptr, eng->dec_k, 201, 256, 256, stream);
        halo_fp16_gemm_bias_res(eng->dec_tgt, dl.self_attn.in_w + 512*256, dl.self_attn.in_b + 512, nullptr, eng->dec_v, 201, 256, 256, stream);
        halo_mha_f16(eng->dec_q, eng->dec_k, eng->dec_v, eng->dec_attn, 201, 201, 8, 32,
                     1.0f / sqrtf(32.0f), 0, nullptr, nullptr, stream);
        halo_fp16_gemm_bias_res(eng->dec_attn, dl.self_attn.out_w, dl.self_attn.out_b, eng->dec_tgt,
                                eng->dec_tmp, 201, 256, 256, stream);
        halo_layernorm_fp16(eng->dec_tmp, dl.norm2_w, dl.norm2_b, eng->dec_tgt, 201, 256, 1e-5f, stream);

        // Post-norm ca_text
        halo_add_f16(eng->dec_tgt, eng->dec_qpos, eng->dec_tmp, 201 * 256, stream);
        run_packed_mha(dl.ca_text, eng->dec_tmp, eng->prompt_33, eng->prompt_33,
                       nullptr, eng->dec_q, eng->k_prompt, eng->v_prompt, eng->dec_attn,
                       eng->dec_tgt, eng->dec_tmp, 201, 33, 8, 32, 0, eng->prompt_mask_33, nullptr, stream);
        halo_layernorm_fp16(eng->dec_tmp, dl.catext_norm_w, dl.catext_norm_b, eng->dec_tgt, 201, 256, 1e-5f, stream);

        // Post-norm cross_attn to image memory + boxRPB bias
        halo_add_f16(eng->dec_tgt, eng->dec_qpos, eng->dec_tmp, 201 * 256, stream);
        halo_add_f16(eng->img_mem, eng->pos_enc_72_hwc, eng->img_tmp, 5184ULL * 256, stream);
        halo_fp16_gemm_bias_res(eng->dec_tmp, dl.cross_attn.in_w,           dl.cross_attn.in_b,       nullptr, eng->dec_q, 201,  256, 256, stream);
        halo_fp16_gemm_bias_res(eng->img_tmp, dl.cross_attn.in_w + 256*256, dl.cross_attn.in_b + 256, nullptr, eng->img_k, 5184, 256, 256, stream);
        halo_fp16_gemm_bias_res(eng->img_mem, dl.cross_attn.in_w + 512*256, dl.cross_attn.in_b + 512, nullptr, eng->img_v, 5184, 256, 256, stream);
        halo_mha_f16_sep_rpb(eng->dec_q, eng->img_k, eng->img_v, eng->dec_attn, 201, 5184, 8, 32,
                             1.0f / sqrtf(32.0f), eng->rpb_y, eng->rpb_x, 1, 72, 72, stream);
        halo_fp16_gemm_bias_res(eng->dec_attn, dl.cross_attn.out_w, dl.cross_attn.out_b, eng->dec_tgt,
                                eng->dec_tmp, 201, 256, 256, stream);
        halo_layernorm_fp16(eng->dec_tmp, dl.norm1_w, dl.norm1_b, eng->dec_tgt, 201, 256, 1e-5f, stream);

        // Post-norm FFN (ReLU)
        halo_fp16_gemm_bias_res(eng->dec_tgt, dl.lin1_w, dl.lin1_b, nullptr, eng->dec_mlp, 201, 2048, 256, stream);
        halo_relu_f16(eng->dec_mlp, eng->dec_mlp, 201ULL * 2048, stream);
        halo_fp16_gemm_bias_res(eng->dec_mlp, dl.lin2_w, dl.lin2_b, eng->dec_tgt, eng->dec_tmp, 201, 256, 2048, stream);
        halo_layernorm_fp16(eng->dec_tmp, dl.norm3_w, dl.norm3_b, eng->dec_tgt, 201, 256, 1e-5f, stream);

        // Split presence_out and output
        HIP_CHECK(hipMemcpyAsync(eng->dec_pres, eng->dec_tgt, 256 * sizeof(__half), hipMemcpyDeviceToDevice, stream));
        HIP_CHECK(hipMemcpyAsync(eng->dec_out, eng->dec_tgt + 256, 200 * 256 * sizeof(__half), hipMemcpyDeviceToDevice, stream));

        // box_refine (use_normed_output_consistently=True)
        halo_layernorm_fp16(eng->dec_out, eng->dec_norm_w, eng->dec_norm_b, eng->dec_out_norm, 200, 256, 1e-5f, stream);
        halo_fp16_gemm_bias_res(eng->dec_out_norm, eng->bbox_w[0], eng->bbox_b[0], nullptr, eng->bbox_hid, 200, 256, 256, stream);
        halo_relu_f16(eng->bbox_hid, eng->bbox_hid, 200 * 256, stream);
        halo_fp16_gemm_bias_res(eng->bbox_hid, eng->bbox_w[1], eng->bbox_b[1], nullptr, eng->bbox_hid2, 200, 256, 256, stream);
        halo_relu_f16(eng->bbox_hid2, eng->bbox_hid2, 200 * 256, stream);
        halo_fp16_gemm_bias_res(eng->bbox_hid2, eng->bbox_w[2], eng->bbox_b[2], nullptr, eng->bbox_delta, 200, 4, 256, stream);

        hipLaunchKernelGGL(update_ref_boxes_kernel, dim3((200 * 4 + 255) / 256), dim3(256), 0, stream,
                           eng->ref_boxes_dev, eng->bbox_delta, 200 * 4);
    }

    // 5. Presence logit + DotProductScoring
    halo_layernorm_fp16(eng->dec_pres, eng->pres_out_norm_w, eng->pres_out_norm_b, eng->pres_hid, 1, 256, 1e-5f, stream);
    halo_fp16_gemm_bias_res(eng->pres_hid, eng->pres_head_w[0], eng->pres_head_b[0], nullptr, eng->pres_hid2, 1, 256, 256, stream);
    halo_relu_f16(eng->pres_hid2, eng->pres_hid2, 256, stream);
    halo_fp16_gemm_bias_res(eng->pres_hid2, eng->pres_head_w[1], eng->pres_head_b[1], nullptr, eng->pres_hid, 1, 256, 256, stream);
    halo_relu_f16(eng->pres_hid, eng->pres_hid, 256, stream);
    halo_fp16_gemm_bias_res(eng->pres_hid, eng->pres_head_w[2], eng->pres_head_b[2], nullptr, eng->pres_logit_dev, 1, 1, 256, stream);

    // DotProductScoring: prompt_mlp (residual + out_norm) -> mean_pool -> prompt_proj & hs_proj
    halo_fp16_gemm_bias_res(eng->prompt_33, eng->dp_mlp_w0, eng->dp_mlp_b0, nullptr, eng->dp_p0, 33, 2048, 256, stream);
    halo_relu_f16(eng->dp_p0, eng->dp_p0, 33 * 2048, stream);
    halo_fp16_gemm_bias_res(eng->dp_p0, eng->dp_mlp_w1, eng->dp_mlp_b1, eng->prompt_33, eng->dp_p1, 33, 256, 2048, stream);
    halo_layernorm_fp16(eng->dp_p1, eng->dp_mlp_norm_w, eng->dp_mlp_norm_b, eng->dp_p1, 33, 256, 1e-5f, stream);

    hipLaunchKernelGGL(mean_pool_valid_f16_kernel, dim3(1), dim3(256), 0, stream,
                       eng->dp_p1, eng->prompt_mask_33, eng->dp_pooled, 33, 256);
    halo_fp16_gemm_bias_res(eng->dp_pooled, eng->dp_prompt_proj_w, eng->dp_prompt_proj_b, nullptr, eng->dp_pproj, 1, 256, 256, stream);
    halo_fp16_gemm_bias_res(eng->dec_out_norm, eng->dp_hs_proj_w, eng->dp_hs_proj_b, nullptr, eng->dp_hs, 200, 256, 256, stream);
    halo_fp16_gemm_bias_res(eng->dp_hs, eng->dp_pproj, nullptr, nullptr, eng->dp_scores, 200, 1, 256, stream);

    __half h_pres_logit = __float2half(0.0f);
    std::vector<__half> h_scores(200);
    std::vector<float> ref_boxes(200 * 4);
    HIP_CHECK(hipMemcpyAsync(&h_pres_logit, eng->pres_logit_dev, sizeof(__half), hipMemcpyDeviceToHost, stream));
    HIP_CHECK(hipMemcpyAsync(h_scores.data(), eng->dp_scores, 200 * sizeof(__half), hipMemcpyDeviceToHost, stream));
    HIP_CHECK(hipMemcpyAsync(ref_boxes.data(), eng->ref_boxes_dev, 200 * 4 * sizeof(float), hipMemcpyDeviceToHost, stream));
    HIP_CHECK(hipStreamSynchronize(stream));

    float pl = std::min(std::max(__half2float(h_pres_logit), -10.0f), 10.0f);
    float presence_prob = 1.0f / (1.0f + expf(-pl));

    std::vector<std::pair<float, int>> kept;
    for (int q = 0; q < 200; ++q) {
        float sc = std::min(std::max(__half2float(h_scores[q]) * (1.0f / 16.0f), -10.0f), 10.0f);
        float prob = (1.0f / (1.0f + expf(-sc))) * presence_prob;
        if (prob > score_threshold) {
            kept.emplace_back(prob, q);
        }
    }
    std::sort(kept.begin(), kept.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    if (static_cast<int>(kept.size()) > max_dets) {
        kept.resize(max_dets);
    }

    int K = static_cast<int>(kept.size());
    *out_num_dets = K;
    if (K == 0) {
        return 0;
    }

    // 6. UniversalSegmentationHead: cross_attend_prompt + PixelDecoder + MaskPredictor
    halo_layernorm_fp16(eng->img_mem, eng->seg_cnorm_w, eng->seg_cnorm_b, eng->img_tmp, 5184, 256, 1e-5f, stream);
    run_packed_mha(eng->seg_cross_prompt, eng->img_tmp, eng->prompt_33, eng->prompt_33,
                   nullptr, eng->img_q, eng->k_prompt, eng->v_prompt, eng->img_attn,
                   eng->img_mem, eng->img_tmp, 5184, 33, 8, 32, 0, eng->prompt_mask_33, nullptr, stream);
    halo_transpose_hwc_to_chw_f16(eng->img_tmp, eng->seg_mem_chw, 5184, 256, stream);

    // PixelDecoder stage 0: nearest2x(72->144) + pcs_fpn[1] -> conv3x3 -> GroupNorm(8) -> ReLU
    halo_nearest_upsample2x_add_f16(eng->seg_mem_chw, vis->pcs_fpn[1], eng->seg_tmp_a, 256, 72, 72, stream);
    halo_conv2d_3x3_chw_f16(eng->seg_tmp_a, eng->pix_conv_w[0], eng->pix_conv_b[0],
                            eng->seg_tmp_b, eng->conv3_ws, 256, 256, 144, 144, stream);
    halo_groupnorm_relu_f16(eng->seg_tmp_b, eng->pix_gn_w[0], eng->pix_gn_b[0],
                            eng->seg_tmp_a, 256, 144 * 144, 8, 1e-5f, 1, stream);

    // PixelDecoder stage 1: nearest2x(144->288) + pcs_fpn[0] -> conv3x3 -> GroupNorm(8) -> ReLU
    halo_nearest_upsample2x_add_f16(eng->seg_tmp_a, vis->pcs_fpn[0], eng->seg_tmp_b, 256, 144, 144, stream);
    halo_conv2d_3x3_chw_f16(eng->seg_tmp_b, eng->pix_conv_w[1], eng->pix_conv_b[1],
                            eng->seg_tmp_a, eng->conv3_ws, 256, 256, 288, 288, stream);
    halo_groupnorm_relu_f16(eng->seg_tmp_a, eng->pix_gn_w[1], eng->pix_gn_b[1],
                            eng->seg_tmp_b, 256, 288 * 288, 8, 1e-5f, 1, stream);

    // instance_seg_head (1x1 conv 256->256)
    halo_conv2d_1x1_chw_f16(eng->seg_tmp_b, eng->inst_seg_w, eng->inst_seg_b,
                            eng->seg_tmp_a, 256, 256, 288, 288, stream);

    // Gather kept query hidden states, run mask_embed MLP(3 layers), dot with inst_embed
    for (int i = 0; i < K; ++i) {
        int q = kept[i].second;
        out_scores_host[i] = kept[i].first;
        float cx = ref_boxes[q * 4 + 0], cy = ref_boxes[q * 4 + 1];
        float bw = ref_boxes[q * 4 + 2], bh = ref_boxes[q * 4 + 3];
        out_boxes_xyxy_norm_host[i * 4 + 0] = cx - 0.5f * bw;
        out_boxes_xyxy_norm_host[i * 4 + 1] = cy - 0.5f * bh;
        out_boxes_xyxy_norm_host[i * 4 + 2] = cx + 0.5f * bw;
        out_boxes_xyxy_norm_host[i * 4 + 3] = cy + 0.5f * bh;
        HIP_CHECK(hipMemcpyAsync(eng->kept_q + static_cast<size_t>(i) * 256,
                                 eng->dec_out_norm + static_cast<size_t>(q) * 256,
                                 256 * sizeof(__half), hipMemcpyDeviceToDevice, stream));
    }

    halo_fp16_gemm_bias_res(eng->kept_q, eng->mask_emb_w[0], eng->mask_emb_b[0], nullptr, eng->kept_emb, K, 256, 256, stream);
    halo_relu_f16(eng->kept_emb, eng->kept_emb, static_cast<size_t>(K) * 256, stream);
    halo_fp16_gemm_bias_res(eng->kept_emb, eng->mask_emb_w[1], eng->mask_emb_b[1], nullptr, eng->kept_emb2, K, 256, 256, stream);
    halo_relu_f16(eng->kept_emb2, eng->kept_emb2, static_cast<size_t>(K) * 256, stream);
    halo_fp16_gemm_bias_res(eng->kept_emb2, eng->mask_emb_w[2], eng->mask_emb_b[2], nullptr, eng->kept_q, K, 256, 256, stream);

    halo_mask_dot_chw_f32(eng->kept_q, eng->seg_tmp_a, eng->masks_288_dev, K, 256, 288 * 288, stream);
    if (out_masks_288_dev_opt) {
        *out_masks_288_dev_opt = eng->masks_288_dev;
    }
    if (out_masks_288_host_opt) {
        HIP_CHECK(hipMemcpyAsync(out_masks_288_host_opt, eng->masks_288_dev,
                                 static_cast<size_t>(K) * 288 * 288 * sizeof(float), hipMemcpyDeviceToHost, stream));
        HIP_CHECK(hipStreamSynchronize(stream));
    }
    return 0;
}

extern "C" {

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
    hipStream_t stream) {
    return pcs_decode_internal(
        eng, vis, text_32x256_dev, pad_mask_32_dev, score_threshold, max_dets,
        out_boxes_xyxy_norm_host, out_scores_host, out_masks_288_host, nullptr, out_num_dets, stream);
}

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
    hipStream_t stream) {
    return pcs_decode_internal(
        eng, vis, text_32x256_dev, pad_mask_32_dev, score_threshold, max_dets,
        out_boxes_xyxy_norm_host, out_scores_host, nullptr, out_masks_288_dev, out_num_dets, stream);
}

}  // extern "C"
