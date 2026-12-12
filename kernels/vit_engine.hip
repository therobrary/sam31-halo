#include "halo_sam.h"
#include "safetensors_io.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#define HIP_CHECK HALO_HIP_CHECK

namespace {

struct LinearWeights {
    bool is_quant = false;
    int N = 0, K = 0;
    uint8_t* qw_swiz = nullptr;  // W4A4 swizzled
    __half* sw = nullptr;        // [N, K/64]
    __half* w_fp16 = nullptr;    // FP16 fallback [N, K]
    __half* bias = nullptr;      // [N]
};

struct BlockWeights {
    bool is_global = false;
    bool is_quant = false;
    __half *norm1_w = nullptr, *norm1_b = nullptr;
    __half *norm2_w = nullptr, *norm2_b = nullptr;
    float* freqs_cis = nullptr;  // [576 or 5184, 32, 2]
    LinearWeights qkv, proj, fc1, fc2;
};

struct NeckWeights {
    // Level 0 (288x288): dconv0 -> gelu -> dconv1 -> conv1x1 -> conv3x3
    __half *dconv0_w_re = nullptr, *dconv0_b = nullptr;
    __half *dconv1_w_re = nullptr, *dconv1_b = nullptr;
    __half *l0_c1_w = nullptr, *l0_c1_b = nullptr;
    __half *l0_c3_w = nullptr, *l0_c3_b = nullptr;
    // Level 1 (144x144): dconv -> conv1x1 -> conv3x3
    __half *l1_dconv_w_re = nullptr, *l1_dconv_b = nullptr;
    __half *l1_c1_w = nullptr, *l1_c1_b = nullptr;
    __half *l1_c3_w = nullptr, *l1_c3_b = nullptr;
    // Level 2 (72x72): conv1x1 -> conv3x3
    __half *l2_c1_w = nullptr, *l2_c1_b = nullptr;
    __half *l2_c3_w = nullptr, *l2_c3_b = nullptr;
};

}  // namespace

struct HaloSamVisionEngine {
    bool is_hybrid = false;
    int group_size = 64;

    __half* patch_w = nullptr;     // [1024, 588]
    __half* pos_embed = nullptr;   // [577, 1024]
    __half *ln_pre_w = nullptr, *ln_pre_b = nullptr;

    BlockWeights blocks[32];
    NeckWeights pcs_neck;
    NeckWeights pvs_neck;

    // Static workspace & outputs (zero per-frame hipMalloc)
    std::vector<void*> owned_allocs;
    __half* img_chw = nullptr;      // [3, 1008, 1008]
    __half* patch_col = nullptr;    // [5184, 588]
    __half* x_tokens = nullptr;     // [5184, 1024]
    __half* norm_fp16 = nullptr;    // [5184, 1024] (hybrid FP16 blocks + ln_pre)
    __half* qkv_buf = nullptr;      // [5184, 3072]
    __half* attn_out = nullptr;     // [5184, 1024]
    __half* fc1_buf = nullptr;      // [5184, 4736]
    uint8_t* qa_buf = nullptr;      // [5184, 1024 / 2]
    __half* sa_buf = nullptr;       // [5184, 1024 / 64]
    uint8_t* qa_fc1_buf = nullptr;  // [5184, 4736 / 2]
    __half* sa_fc1_buf = nullptr;   // [5184, 4736 / 64]

    hipStream_t cap_stream = nullptr;
    hipGraphExec_t trunk_graph_exec = nullptr;
    bool trunk_graph_tried = false;
    int trunk_calls = 0;

    __half* trunk_chw = nullptr;    // [1024, 72, 72]
    __half* fpn_tmp_a = nullptr;    // up to [512, 144, 144] -> ~21 MB
    __half* fpn_tmp_b = nullptr;    // up to [256, 288, 288] -> ~42 MB
    __half* dconv_ws = nullptr;     // max [2048, 72*72] = ~21 MB (for dconv0 4*512*5184)
    __half* conv3_ws = nullptr;     // strip(72)*288*(256*9 + 256) = ~106 MB

    __half* pcs_out[3] = {nullptr, nullptr, nullptr};
    __half* pvs_out[3] = {nullptr, nullptr, nullptr};

    template <typename T>
    T* gpu_alloc(size_t count) {
        T* ptr = nullptr;
        HIP_CHECK(hipMalloc(&ptr, count * sizeof(T)));
        owned_allocs.push_back(ptr);
        return ptr;
    }

    ~HaloSamVisionEngine() {
        if (trunk_graph_exec) (void)hipGraphExecDestroy(trunk_graph_exec);
        if (cap_stream) (void)hipStreamDestroy(cap_stream);
        for (void* p : owned_allocs) {
            (void)hipFree(p);
        }
        owned_allocs.clear();
    }
};

namespace {

template <typename T>
T* upload_tensor(HaloSamVisionEngine* eng, const HaloStFile& st, const std::string& name) {
    return st.upload<T>(eng->owned_allocs, name);
}

void load_linear(
    HaloSamVisionEngine* eng,
    const HaloStFile& st,
    const std::string& prefix,
    int N, int K,
    LinearWeights& lw) {
    lw.N = N;
    lw.K = K;
    lw.bias = upload_tensor<__half>(eng, st, prefix + ".bias");
    if (st.meta.count(prefix + ".qweight")) {
        lw.is_quant = true;
        uint8_t* d_rm = nullptr;
        size_t qbytes = static_cast<size_t>(N) * (K / 2);
        HIP_CHECK(hipMalloc(&d_rm, qbytes));
        HIP_CHECK(hipMemcpy(d_rm, st.data_base + st.meta.at(prefix + ".qweight").off0, qbytes, hipMemcpyHostToDevice));
        lw.qw_swiz = eng->gpu_alloc<uint8_t>(qbytes);
        halo_swizzle_w4_weights(d_rm, lw.qw_swiz, N, K, 0);
        HIP_CHECK(hipDeviceSynchronize());
        HIP_CHECK(hipFree(d_rm));
        lw.sw = upload_tensor<__half>(eng, st, prefix + ".scales");
    } else {
        lw.is_quant = false;
        lw.w_fp16 = upload_tensor<__half>(eng, st, prefix + ".weight");
    }
}

void load_dconv_prepacked(
    HaloSamVisionEngine* eng,
    const HaloStFile& st,
    const std::string& prefix,
    int C_in, int C_out,
    __half*& w_re_out, __half*& b_out) {
    b_out = upload_tensor<__half>(eng, st, prefix + ".bias");
    size_t w_cnt = static_cast<size_t>(C_in) * C_out * 4;
    __half* d_raw = nullptr;
    HIP_CHECK(hipMalloc(&d_raw, w_cnt * sizeof(__half)));
    HIP_CHECK(hipMemcpy(d_raw, st.data_base + st.meta.at(prefix + ".weight").off0, w_cnt * sizeof(__half), hipMemcpyHostToDevice));
    w_re_out = eng->gpu_alloc<__half>(w_cnt);
    halo_dconv_2x2_prepack_w_f16(d_raw, w_re_out, C_in, C_out, 0);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipFree(d_raw));
}

void load_neck(
    HaloSamVisionEngine* eng,
    const HaloStFile& st,
    const std::string& neck_prefix,
    NeckWeights& nw) {
    load_dconv_prepacked(eng, st, neck_prefix + ".0.dconv_2x2_0", 1024, 512, nw.dconv0_w_re, nw.dconv0_b);
    load_dconv_prepacked(eng, st, neck_prefix + ".0.dconv_2x2_1", 512, 256, nw.dconv1_w_re, nw.dconv1_b);
    nw.l0_c1_w = upload_tensor<__half>(eng, st, neck_prefix + ".0.conv_1x1.weight");
    nw.l0_c1_b = upload_tensor<__half>(eng, st, neck_prefix + ".0.conv_1x1.bias");
    nw.l0_c3_w = upload_tensor<__half>(eng, st, neck_prefix + ".0.conv_3x3.weight");
    nw.l0_c3_b = upload_tensor<__half>(eng, st, neck_prefix + ".0.conv_3x3.bias");

    load_dconv_prepacked(eng, st, neck_prefix + ".1.dconv_2x2", 1024, 512, nw.l1_dconv_w_re, nw.l1_dconv_b);
    nw.l1_c1_w = upload_tensor<__half>(eng, st, neck_prefix + ".1.conv_1x1.weight");
    nw.l1_c1_b = upload_tensor<__half>(eng, st, neck_prefix + ".1.conv_1x1.bias");
    nw.l1_c3_w = upload_tensor<__half>(eng, st, neck_prefix + ".1.conv_3x3.weight");
    nw.l1_c3_b = upload_tensor<__half>(eng, st, neck_prefix + ".1.conv_3x3.bias");

    nw.l2_c1_w = upload_tensor<__half>(eng, st, neck_prefix + ".2.conv_1x1.weight");
    nw.l2_c1_b = upload_tensor<__half>(eng, st, neck_prefix + ".2.conv_1x1.bias");
    nw.l2_c3_w = upload_tensor<__half>(eng, st, neck_prefix + ".2.conv_3x3.weight");
    nw.l2_c3_b = upload_tensor<__half>(eng, st, neck_prefix + ".2.conv_3x3.bias");
}

void run_neck(
    HaloSamVisionEngine* eng,
    const NeckWeights& nw,
    __half* const out[3],
    hipStream_t stream) {
    // Level 0: [1024, 72, 72] -> dconv0+gelu [512, 144, 144] -> dconv1 [256, 288, 288] -> conv1x1 -> conv3x3
    halo_dconv_2x2_gelu_ws_f16(eng->trunk_chw, nw.dconv0_w_re, nw.dconv0_b,
                               eng->fpn_tmp_a, eng->dconv_ws, 1024, 72, 72, 512, 1, stream);
    halo_dconv_2x2_gelu_ws_f16(eng->fpn_tmp_a, nw.dconv1_w_re, nw.dconv1_b,
                               eng->fpn_tmp_b, eng->dconv_ws, 512, 144, 144, 256, 0, stream);
    halo_conv2d_1x1_chw_f16(eng->fpn_tmp_b, nw.l0_c1_w, nw.l0_c1_b,
                            eng->fpn_tmp_a, 256, 256, 288, 288, stream);
    halo_conv2d_3x3_chw_f16(eng->fpn_tmp_a, nw.l0_c3_w, nw.l0_c3_b,
                            out[0], eng->conv3_ws, 256, 256, 288, 288, stream);

    // Level 1: [1024, 72, 72] -> dconv [512, 144, 144] -> conv1x1 [256, 144, 144] -> conv3x3
    halo_dconv_2x2_gelu_ws_f16(eng->trunk_chw, nw.l1_dconv_w_re, nw.l1_dconv_b,
                               eng->fpn_tmp_a, eng->dconv_ws, 1024, 72, 72, 512, 0, stream);
    halo_conv2d_1x1_chw_f16(eng->fpn_tmp_a, nw.l1_c1_w, nw.l1_c1_b,
                            eng->fpn_tmp_b, 512, 256, 144, 144, stream);
    halo_conv2d_3x3_chw_f16(eng->fpn_tmp_b, nw.l1_c3_w, nw.l1_c3_b,
                            out[1], eng->conv3_ws, 256, 256, 144, 144, stream);

    // Level 2: [1024, 72, 72] -> conv1x1 [256, 72, 72] -> conv3x3
    halo_conv2d_1x1_chw_f16(eng->trunk_chw, nw.l2_c1_w, nw.l2_c1_b,
                            eng->fpn_tmp_a, 1024, 256, 72, 72, stream);
    halo_conv2d_3x3_chw_f16(eng->fpn_tmp_a, nw.l2_c3_w, nw.l2_c3_b,
                            out[2], eng->conv3_ws, 256, 256, 72, 72, stream);
}

static void run_vit_trunk(HaloSamVisionEngine* eng, hipStream_t stream) {
    for (int i = 0; i < 32; ++i) {
        const BlockWeights& bw = eng->blocks[i];
        int win_sz = bw.is_global ? 0 : 24;

        if (bw.is_quant) {
            halo_fused_layernorm_wht64_q4(
                eng->x_tokens, bw.norm1_w, bw.norm1_b,
                eng->qa_buf, eng->sa_buf, 5184, 1024, 1e-5f, stream);
            halo_w4a4_convrot_gemm_f16(
                eng->qa_buf, eng->sa_buf, bw.qkv.qw_swiz, bw.qkv.sw,
                bw.qkv.bias, nullptr, eng->qkv_buf, 5184, 3072, 1024, stream);
            halo_apply_rope_qk_inplace_f16(
                eng->qkv_buf, bw.freqs_cis, 72, 72, 16, 64, win_sz, stream);
            halo_flash_attn_preroped_wht64_q4_f16(
                eng->qkv_buf, eng->qa_buf, eng->sa_buf, 72, 72, 16, 64, win_sz, stream);
            halo_w4a4_convrot_gemm_f16(
                eng->qa_buf, eng->sa_buf, bw.proj.qw_swiz, bw.proj.sw,
                bw.proj.bias, eng->x_tokens, eng->x_tokens, 5184, 1024, 1024, stream);

            halo_fused_layernorm_wht64_q4(
                eng->x_tokens, bw.norm2_w, bw.norm2_b,
                eng->qa_buf, eng->sa_buf, 5184, 1024, 1e-5f, stream);
            halo_w4a4_convrot_gemm_gelu_wht64_q4(
                eng->qa_buf, eng->sa_buf, bw.fc1.qw_swiz, bw.fc1.sw,
                bw.fc1.bias, eng->qa_fc1_buf, eng->sa_fc1_buf, 5184, 4736, 1024, stream);
            halo_w4a4_convrot_gemm_f16(
                eng->qa_fc1_buf, eng->sa_fc1_buf, bw.fc2.qw_swiz, bw.fc2.sw,
                bw.fc2.bias, eng->x_tokens, eng->x_tokens, 5184, 1024, 4736, stream);
        } else {
            halo_layernorm_fp16(
                eng->x_tokens, bw.norm1_w, bw.norm1_b,
                eng->norm_fp16, 5184, 1024, 1e-5f, stream);
            halo_fp16_gemm_bias_res(
                eng->norm_fp16, bw.qkv.w_fp16, bw.qkv.bias, nullptr,
                eng->qkv_buf, 5184, 3072, 1024, stream);
            halo_apply_rope_qk_inplace_f16(
                eng->qkv_buf, bw.freqs_cis, 72, 72, 16, 64, win_sz, stream);
            halo_flash_attn_preroped_f16(
                eng->qkv_buf, eng->attn_out, 72, 72, 16, 64, win_sz, stream);
            halo_fp16_gemm_bias_res(
                eng->attn_out, bw.proj.w_fp16, bw.proj.bias, eng->x_tokens,
                eng->norm_fp16, 5184, 1024, 1024, stream);
            HIP_CHECK(hipMemcpyAsync(
                eng->x_tokens, eng->norm_fp16, 5184ULL * 1024 * sizeof(__half),
                hipMemcpyDeviceToDevice, stream));

            halo_layernorm_fp16(
                eng->x_tokens, bw.norm2_w, bw.norm2_b,
                eng->norm_fp16, 5184, 1024, 1e-5f, stream);
            halo_fp16_gemm_bias_res(
                eng->norm_fp16, bw.fc1.w_fp16, bw.fc1.bias, nullptr,
                eng->fc1_buf, 5184, 4736, 1024, stream);
            halo_gelu_fp16(eng->fc1_buf, eng->fc1_buf, 5184 * 4736, stream);
            halo_fp16_gemm_bias_res(
                eng->fc1_buf, bw.fc2.w_fp16, bw.fc2.bias, eng->x_tokens,
                eng->norm_fp16, 5184, 1024, 4736, stream);
            HIP_CHECK(hipMemcpyAsync(
                eng->x_tokens, eng->norm_fp16, 5184ULL * 1024 * sizeof(__half),
                hipMemcpyDeviceToDevice, stream));
        }
    }
    halo_transpose_hwc_to_chw_f16(eng->x_tokens, eng->trunk_chw, 5184, 1024, stream);
}

}  // namespace

extern "C" {

HaloSamVisionEngine* halo_vision_create(const char* vision_safetensors_path, int verbose) {
    halo_fp16_gemm_init();

    HaloStFile st;
    if (!st.open_file(vision_safetensors_path)) return nullptr;

    auto* eng = new HaloSamVisionEngine();

    // Check group size from block 0 qkv scales shape [3072, K/g]
    auto& sc_meta = st.meta.at("vision_backbone.trunk.blocks.0.attn.qkv.scales");
    eng->group_size = static_cast<int>(1024 / sc_meta.shape[1]);
    if (eng->group_size != 64) {
        fprintf(stderr, "Unsupported group_size=%d (engine expects g=64)\n", eng->group_size);
        delete eng;
        return nullptr;
    }

    eng->patch_w = upload_tensor<__half>(eng, st, "vision_backbone.trunk.patch_embed.proj.weight");
    eng->pos_embed = upload_tensor<__half>(eng, st, "vision_backbone.trunk.pos_embed");
    eng->ln_pre_w = upload_tensor<__half>(eng, st, "vision_backbone.trunk.ln_pre.weight");
    eng->ln_pre_b = upload_tensor<__half>(eng, st, "vision_backbone.trunk.ln_pre.bias");

    int quant_blocks = 0;
    for (int i = 0; i < 32; ++i) {
        BlockWeights& bw = eng->blocks[i];
        bw.is_global = (i == 7 || i == 15 || i == 23 || i == 31);
        std::string pfx = "vision_backbone.trunk.blocks." + std::to_string(i);
        bw.norm1_w = upload_tensor<__half>(eng, st, pfx + ".norm1.weight");
        bw.norm1_b = upload_tensor<__half>(eng, st, pfx + ".norm1.bias");
        bw.norm2_w = upload_tensor<__half>(eng, st, pfx + ".norm2.weight");
        bw.norm2_b = upload_tensor<__half>(eng, st, pfx + ".norm2.bias");
        bw.freqs_cis = upload_tensor<float>(eng, st, pfx + ".attn.freqs_cis");

        load_linear(eng, st, pfx + ".attn.qkv", 3072, 1024, bw.qkv);
        load_linear(eng, st, pfx + ".attn.proj", 1024, 1024, bw.proj);
        load_linear(eng, st, pfx + ".mlp.fc1", 4736, 1024, bw.fc1);
        load_linear(eng, st, pfx + ".mlp.fc2", 1024, 4736, bw.fc2);
        bw.is_quant = bw.qkv.is_quant;
        if (bw.is_quant) ++quant_blocks;
    }
    eng->is_hybrid = (quant_blocks < 32);

    load_neck(eng, st, "vision_backbone.convs", eng->pcs_neck);
    load_neck(eng, st, "vision_backbone.interactive_convs", eng->pvs_neck);

    // Pre-allocate static GPU workspace
    eng->img_chw   = eng->gpu_alloc<__half>(3ULL * 1008 * 1008);
    eng->patch_col = eng->gpu_alloc<__half>(5184ULL * 588);
    eng->x_tokens  = eng->gpu_alloc<__half>(5184ULL * 1024);
    eng->norm_fp16 = eng->gpu_alloc<__half>(5184ULL * 1024);
    eng->qkv_buf   = eng->gpu_alloc<__half>(5184ULL * 3072);
    if (eng->is_hybrid) {
        eng->fc1_buf = eng->gpu_alloc<__half>(5184ULL * 4736);
        eng->attn_out = eng->gpu_alloc<__half>(5184ULL * 1024);
    }
    eng->qa_buf     = eng->gpu_alloc<uint8_t>(5184ULL * (1024 / 2));
    eng->sa_buf     = eng->gpu_alloc<__half>(5184ULL * (1024 / 64));
    eng->qa_fc1_buf = eng->gpu_alloc<uint8_t>(5184ULL * (4736 / 2));
    eng->sa_fc1_buf = eng->gpu_alloc<__half>(5184ULL * (4736 / 64));

    eng->trunk_chw = eng->gpu_alloc<__half>(1024ULL * 72 * 72);
    eng->fpn_tmp_a = eng->gpu_alloc<__half>(256ULL * 288 * 288);
    eng->fpn_tmp_b = eng->gpu_alloc<__half>(256ULL * 288 * 288);
    eng->dconv_ws  = eng->gpu_alloc<__half>(1024ULL * 144 * 144);
    eng->conv3_ws  = eng->gpu_alloc<__half>(72ULL * 288 * (256 * 9 + 256));

    eng->pcs_out[0] = eng->gpu_alloc<__half>(256ULL * 288 * 288);
    eng->pcs_out[1] = eng->gpu_alloc<__half>(256ULL * 144 * 144);
    eng->pcs_out[2] = eng->gpu_alloc<__half>(256ULL * 72 * 72);
    eng->pvs_out[0] = eng->gpu_alloc<__half>(256ULL * 288 * 288);
    eng->pvs_out[1] = eng->gpu_alloc<__half>(256ULL * 144 * 144);
    eng->pvs_out[2] = eng->gpu_alloc<__half>(256ULL * 72 * 72);

    if (verbose) {
        printf("HaloSamVisionEngine loaded %s (quant_blocks=%d/32, hybrid=%d, group_size=%d)\n",
               vision_safetensors_path, quant_blocks, eng->is_hybrid ? 1 : 0, eng->group_size);
    }
    return eng;
}

void halo_vision_destroy(HaloSamVisionEngine* eng) {
    delete eng;
}

int halo_vision_is_hybrid(const HaloSamVisionEngine* eng) {
    return eng ? (eng->is_hybrid ? 1 : 0) : 0;
}

int halo_vision_group_size(const HaloSamVisionEngine* eng) {
    return eng ? eng->group_size : 0;
}

int halo_vision_encode_rgb_u8(
    HaloSamVisionEngine* eng,
    const uint8_t* rgb_dev, int src_w, int src_h,
    int crop_x0, int crop_y0, int crop_x1, int crop_y1,
    int need_pcs, int need_pvs,
    HaloVisionOutputs* out,
    hipStream_t stream) {
    if (!eng || !rgb_dev) return -1;

    // 1. Crop + resize + normalize RGB u8 -> [3, 1008, 1008] FP16
    halo_crop_resize_norm_rgb_u8(
        rgb_dev, src_w, src_h, crop_x0, crop_y0, crop_x1, crop_y1,
        eng->img_chw, 1008, 1008, stream);

    // 2. PatchEmbed (14x14) + tiled pos_embed + ln_pre
    halo_im2col_patch14_f16(eng->img_chw, 1008, 1008, eng->patch_col, stream);
    halo_fp16_gemm_bias_res(eng->patch_col, eng->patch_w, nullptr, nullptr,
                            eng->norm_fp16, 5184, 1024, 588, stream);
    halo_add_tiled_pos_embed_f16(eng->norm_fp16, eng->pos_embed, 72, 72, 1024, 24, 1, stream);
    halo_layernorm_fp16(eng->norm_fp16, eng->ln_pre_w, eng->ln_pre_b,
                        eng->x_tokens, 5184, 1024, 1e-5f, stream);

    // 3 + 4. 32 ViT-H/14 blocks + [72, 72, 1024] -> [1024, 72, 72] (HIP Graph captured after warmup pass)
    if (eng->trunk_graph_exec) {
        HIP_CHECK(hipGraphLaunch(eng->trunk_graph_exec, stream));
    } else if (eng->trunk_calls >= 1 && !eng->trunk_graph_tried) {
        eng->trunk_graph_tried = true;
        HIP_CHECK(hipStreamSynchronize(stream));
        if (hipStreamCreateWithFlags(&eng->cap_stream, hipStreamNonBlocking) == hipSuccess) {
            hipGraph_t graph = nullptr;
            if (hipStreamBeginCapture(eng->cap_stream, hipStreamCaptureModeThreadLocal) == hipSuccess) {
                run_vit_trunk(eng, eng->cap_stream);
                if (hipStreamEndCapture(eng->cap_stream, &graph) == hipSuccess && graph != nullptr) {
                    if (hipGraphInstantiate(&eng->trunk_graph_exec, graph, nullptr, nullptr, 0) != hipSuccess) {
                        eng->trunk_graph_exec = nullptr;
                    }
                    (void)hipGraphDestroy(graph);
                }
            }
        }
        if (eng->trunk_graph_exec) {
            HIP_CHECK(hipGraphLaunch(eng->trunk_graph_exec, stream));
        } else {
            run_vit_trunk(eng, stream);
        }
    } else {
        run_vit_trunk(eng, stream);
    }
    ++eng->trunk_calls;

    // 5. FPN Necks
    if (need_pcs) {
        run_neck(eng, eng->pcs_neck, eng->pcs_out, stream);
    }
    if (need_pvs) {
        run_neck(eng, eng->pvs_neck, eng->pvs_out, stream);
    }

    if (out) {
        for (int i = 0; i < 3; ++i) {
            out->pcs_fpn[i] = eng->pcs_out[i];
            out->pvs_fpn[i] = eng->pvs_out[i];
        }
    }
    return 0;
}

}  // extern "C"
