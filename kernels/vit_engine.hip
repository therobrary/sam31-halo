#include "halo_sam.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

#define HIP_CHECK(call)                                                        \
    do {                                                                       \
        hipError_t err = (call);                                               \
        if (err != hipSuccess) {                                               \
            fprintf(stderr, "HIP error %s:%d: %s\n", __FILE__, __LINE__,       \
                    hipGetErrorString(err));                                   \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

namespace {

struct StTensorMeta {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t off0 = 0;
    uint64_t off1 = 0;
};

static const char* skip_ws(const char* p, const char* end) {
    while (p < end && std::isspace(static_cast<unsigned char>(*p))) ++p;
    return p;
}

static std::string parse_json_str(const char*& p, const char* end) {
    p = skip_ws(p, end);
    if (p >= end || *p != '"') {
        fprintf(stderr, "safetensors JSON expected '\"'\n");
        std::exit(1);
    }
    ++p;
    std::string out;
    while (p < end && *p != '"') {
        if (*p == '\\' && p + 1 < end) {
            ++p;
        }
        out.push_back(*p++);
    }
    if (p < end) ++p;
    return out;
}

static uint64_t parse_json_u64(const char*& p, const char* end) {
    p = skip_ws(p, end);
    uint64_t v = 0;
    while (p < end && std::isdigit(static_cast<unsigned char>(*p))) {
        v = v * 10 + static_cast<uint64_t>(*p - '0');
        ++p;
    }
    return v;
}

static std::unordered_map<std::string, StTensorMeta> parse_safetensors_header(
    const char* json, size_t len) {
    std::unordered_map<std::string, StTensorMeta> map;
    const char* p = json;
    const char* end = json + len;
    p = skip_ws(p, end);
    if (p >= end || *p != '{') {
        fprintf(stderr, "safetensors header missing '{'\n");
        std::exit(1);
    }
    ++p;
    while (p < end) {
        p = skip_ws(p, end);
        if (p < end && *p == '}') break;
        if (p < end && *p == ',') { ++p; continue; }
        std::string key = parse_json_str(p, end);
        p = skip_ws(p, end);
        if (p < end && *p == ':') ++p;
        p = skip_ws(p, end);
        if (p >= end || *p != '{') {
            fprintf(stderr, "safetensors expected object for %s\n", key.c_str());
            std::exit(1);
        }
        ++p;
        StTensorMeta meta;
        int depth = 1;
        // Handle __metadata__ arbitrary nested object safely
        if (key == "__metadata__") {
            while (p < end && depth > 0) {
                if (*p == '"') {
                    parse_json_str(p, end);
                } else {
                    if (*p == '{') ++depth;
                    else if (*p == '}') --depth;
                    ++p;
                }
            }
            continue;
        }
        while (p < end) {
            p = skip_ws(p, end);
            if (p < end && *p == '}') { ++p; break; }
            if (p < end && *p == ',') { ++p; continue; }
            std::string f = parse_json_str(p, end);
            p = skip_ws(p, end);
            if (p < end && *p == ':') ++p;
            p = skip_ws(p, end);
            if (f == "dtype") {
                meta.dtype = parse_json_str(p, end);
            } else if (f == "shape") {
                if (*p == '[') ++p;
                while (p < end) {
                    p = skip_ws(p, end);
                    if (*p == ']') { ++p; break; }
                    if (*p == ',') { ++p; continue; }
                    meta.shape.push_back(static_cast<int64_t>(parse_json_u64(p, end)));
                }
            } else if (f == "data_offsets") {
                if (*p == '[') ++p;
                meta.off0 = parse_json_u64(p, end);
                p = skip_ws(p, end);
                if (p < end && *p == ',') ++p;
                meta.off1 = parse_json_u64(p, end);
                p = skip_ws(p, end);
                if (p < end && *p == ']') ++p;
            } else {
                // Skip unknown field
                while (p < end && *p != ',' && *p != '}') ++p;
            }
        }
        map.emplace(std::move(key), std::move(meta));
    }
    return map;
}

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
    uint8_t* qa_buf = nullptr;      // [5184, 4736 / 2]
    __half* sa_buf = nullptr;       // [5184, 4736 / 64]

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
        for (void* p : owned_allocs) {
            (void)hipFree(p);
        }
        owned_allocs.clear();
    }
};

namespace {

template <typename T>
T* upload_tensor(
    HaloSamVisionEngine* eng,
    const std::unordered_map<std::string, StTensorMeta>& meta,
    const uint8_t* data_base,
    const std::string& name) {
    auto it = meta.find(name);
    if (it == meta.end()) {
        fprintf(stderr, "Missing tensor in safetensors: %s\n", name.c_str());
        std::exit(1);
    }
    size_t bytes = it->second.off1 - it->second.off0;
    size_t count = bytes / sizeof(T);
    T* d_ptr = eng->gpu_alloc<T>(count);
    HIP_CHECK(hipMemcpy(d_ptr, data_base + it->second.off0, bytes, hipMemcpyHostToDevice));
    return d_ptr;
}

void load_linear(
    HaloSamVisionEngine* eng,
    const std::unordered_map<std::string, StTensorMeta>& meta,
    const uint8_t* data_base,
    const std::string& prefix,
    int N, int K,
    LinearWeights& lw) {
    lw.N = N;
    lw.K = K;
    lw.bias = upload_tensor<__half>(eng, meta, data_base, prefix + ".bias");
    if (meta.count(prefix + ".qweight")) {
        lw.is_quant = true;
        uint8_t* d_rm = nullptr;
        size_t qbytes = static_cast<size_t>(N) * (K / 2);
        HIP_CHECK(hipMalloc(&d_rm, qbytes));
        HIP_CHECK(hipMemcpy(d_rm, data_base + meta.at(prefix + ".qweight").off0, qbytes, hipMemcpyHostToDevice));
        lw.qw_swiz = eng->gpu_alloc<uint8_t>(qbytes);
        halo_swizzle_w4_weights(d_rm, lw.qw_swiz, N, K, 0);
        HIP_CHECK(hipDeviceSynchronize());
        HIP_CHECK(hipFree(d_rm));
        lw.sw = upload_tensor<__half>(eng, meta, data_base, prefix + ".scales");
    } else {
        lw.is_quant = false;
        lw.w_fp16 = upload_tensor<__half>(eng, meta, data_base, prefix + ".weight");
    }
}

void load_dconv_prepacked(
    HaloSamVisionEngine* eng,
    const std::unordered_map<std::string, StTensorMeta>& meta,
    const uint8_t* data_base,
    const std::string& prefix,
    int C_in, int C_out,
    __half*& w_re_out, __half*& b_out) {
    b_out = upload_tensor<__half>(eng, meta, data_base, prefix + ".bias");
    size_t w_cnt = static_cast<size_t>(C_in) * C_out * 4;
    __half* d_raw = nullptr;
    HIP_CHECK(hipMalloc(&d_raw, w_cnt * sizeof(__half)));
    HIP_CHECK(hipMemcpy(d_raw, data_base + meta.at(prefix + ".weight").off0, w_cnt * sizeof(__half), hipMemcpyHostToDevice));
    w_re_out = eng->gpu_alloc<__half>(w_cnt);
    halo_dconv_2x2_prepack_w_f16(d_raw, w_re_out, C_in, C_out, 0);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipFree(d_raw));
}

void load_neck(
    HaloSamVisionEngine* eng,
    const std::unordered_map<std::string, StTensorMeta>& meta,
    const uint8_t* data_base,
    const std::string& neck_prefix,
    NeckWeights& nw) {
    load_dconv_prepacked(eng, meta, data_base, neck_prefix + ".0.dconv_2x2_0", 1024, 512, nw.dconv0_w_re, nw.dconv0_b);
    load_dconv_prepacked(eng, meta, data_base, neck_prefix + ".0.dconv_2x2_1", 512, 256, nw.dconv1_w_re, nw.dconv1_b);
    nw.l0_c1_w = upload_tensor<__half>(eng, meta, data_base, neck_prefix + ".0.conv_1x1.weight");
    nw.l0_c1_b = upload_tensor<__half>(eng, meta, data_base, neck_prefix + ".0.conv_1x1.bias");
    nw.l0_c3_w = upload_tensor<__half>(eng, meta, data_base, neck_prefix + ".0.conv_3x3.weight");
    nw.l0_c3_b = upload_tensor<__half>(eng, meta, data_base, neck_prefix + ".0.conv_3x3.bias");

    load_dconv_prepacked(eng, meta, data_base, neck_prefix + ".1.dconv_2x2", 1024, 512, nw.l1_dconv_w_re, nw.l1_dconv_b);
    nw.l1_c1_w = upload_tensor<__half>(eng, meta, data_base, neck_prefix + ".1.conv_1x1.weight");
    nw.l1_c1_b = upload_tensor<__half>(eng, meta, data_base, neck_prefix + ".1.conv_1x1.bias");
    nw.l1_c3_w = upload_tensor<__half>(eng, meta, data_base, neck_prefix + ".1.conv_3x3.weight");
    nw.l1_c3_b = upload_tensor<__half>(eng, meta, data_base, neck_prefix + ".1.conv_3x3.bias");

    nw.l2_c1_w = upload_tensor<__half>(eng, meta, data_base, neck_prefix + ".2.conv_1x1.weight");
    nw.l2_c1_b = upload_tensor<__half>(eng, meta, data_base, neck_prefix + ".2.conv_1x1.bias");
    nw.l2_c3_w = upload_tensor<__half>(eng, meta, data_base, neck_prefix + ".2.conv_3x3.weight");
    nw.l2_c3_b = upload_tensor<__half>(eng, meta, data_base, neck_prefix + ".2.conv_3x3.bias");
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

}  // namespace

extern "C" {

HaloSamVisionEngine* halo_vision_create(const char* vision_safetensors_path, int verbose) {
    halo_fp16_gemm_init();

    int fd = open(vision_safetensors_path, O_RDONLY);
    if (fd < 0) {
        perror("open vision safetensors");
        return nullptr;
    }
    struct stat st{};
    fstat(fd, &st);
    size_t file_sz = static_cast<size_t>(st.st_size);
    void* mapped = mmap(nullptr, file_sz, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mapped == MAP_FAILED) {
        perror("mmap vision safetensors");
        return nullptr;
    }

    const uint8_t* raw = static_cast<const uint8_t*>(mapped);
    uint64_t hdr_len = 0;
    std::memcpy(&hdr_len, raw, 8);
    const char* hdr_json = reinterpret_cast<const char*>(raw + 8);
    const uint8_t* data_base = raw + 8 + hdr_len;

    auto meta = parse_safetensors_header(hdr_json, static_cast<size_t>(hdr_len));
    auto* eng = new HaloSamVisionEngine();

    // Check group size from block 0 qkv scales shape [3072, K/g]
    auto& sc_meta = meta.at("vision_backbone.trunk.blocks.0.attn.qkv.scales");
    eng->group_size = static_cast<int>(1024 / sc_meta.shape[1]);
    if (eng->group_size != 64) {
        fprintf(stderr, "Unsupported group_size=%d (Phase 2 engine expects g=64)\n", eng->group_size);
        munmap(mapped, file_sz);
        delete eng;
        return nullptr;
    }

    eng->patch_w = upload_tensor<__half>(eng, meta, data_base, "vision_backbone.trunk.patch_embed.proj.weight");
    eng->pos_embed = upload_tensor<__half>(eng, meta, data_base, "vision_backbone.trunk.pos_embed");
    eng->ln_pre_w = upload_tensor<__half>(eng, meta, data_base, "vision_backbone.trunk.ln_pre.weight");
    eng->ln_pre_b = upload_tensor<__half>(eng, meta, data_base, "vision_backbone.trunk.ln_pre.bias");

    int quant_blocks = 0;
    for (int i = 0; i < 32; ++i) {
        BlockWeights& bw = eng->blocks[i];
        bw.is_global = (i == 7 || i == 15 || i == 23 || i == 31);
        std::string pfx = "vision_backbone.trunk.blocks." + std::to_string(i);
        bw.norm1_w = upload_tensor<__half>(eng, meta, data_base, pfx + ".norm1.weight");
        bw.norm1_b = upload_tensor<__half>(eng, meta, data_base, pfx + ".norm1.bias");
        bw.norm2_w = upload_tensor<__half>(eng, meta, data_base, pfx + ".norm2.weight");
        bw.norm2_b = upload_tensor<__half>(eng, meta, data_base, pfx + ".norm2.bias");
        bw.freqs_cis = upload_tensor<float>(eng, meta, data_base, pfx + ".attn.freqs_cis");

        load_linear(eng, meta, data_base, pfx + ".attn.qkv", 3072, 1024, bw.qkv);
        load_linear(eng, meta, data_base, pfx + ".attn.proj", 1024, 1024, bw.proj);
        load_linear(eng, meta, data_base, pfx + ".mlp.fc1", 4736, 1024, bw.fc1);
        load_linear(eng, meta, data_base, pfx + ".mlp.fc2", 1024, 4736, bw.fc2);
        bw.is_quant = bw.qkv.is_quant;
        if (bw.is_quant) ++quant_blocks;
    }
    eng->is_hybrid = (quant_blocks < 32);

    load_neck(eng, meta, data_base, "vision_backbone.convs", eng->pcs_neck);
    load_neck(eng, meta, data_base, "vision_backbone.interactive_convs", eng->pvs_neck);

    munmap(mapped, file_sz);

    // Pre-allocate static GPU workspace
    eng->img_chw   = eng->gpu_alloc<__half>(3ULL * 1008 * 1008);
    eng->patch_col = eng->gpu_alloc<__half>(5184ULL * 588);
    eng->x_tokens  = eng->gpu_alloc<__half>(5184ULL * 1024);
    eng->norm_fp16 = eng->gpu_alloc<__half>(5184ULL * 1024);
    eng->qkv_buf   = eng->gpu_alloc<__half>(5184ULL * 3072);
    eng->attn_out  = eng->gpu_alloc<__half>(5184ULL * 1024);
    eng->fc1_buf   = eng->gpu_alloc<__half>(5184ULL * 4736);
    eng->qa_buf    = eng->gpu_alloc<uint8_t>(5184ULL * (4736 / 2));
    eng->sa_buf    = eng->gpu_alloc<__half>(5184ULL * (4736 / 64));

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

    // 3. 32 ViT-H/14 blocks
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
            halo_rope_flash_attn_f16(
                eng->qkv_buf, bw.freqs_cis, eng->attn_out, 72, 72, 16, 64, win_sz, stream);
            halo_fused_wht64_q4(
                eng->attn_out, eng->qa_buf, eng->sa_buf, 5184, 1024, stream);
            // proj + residual into x_tokens (safe because qa_buf is already separate from x_tokens!)
            halo_w4a4_convrot_gemm_f16(
                eng->qa_buf, eng->sa_buf, bw.proj.qw_swiz, bw.proj.sw,
                bw.proj.bias, eng->x_tokens, eng->x_tokens, 5184, 1024, 1024, stream);

            halo_fused_layernorm_wht64_q4(
                eng->x_tokens, bw.norm2_w, bw.norm2_b,
                eng->qa_buf, eng->sa_buf, 5184, 1024, 1e-5f, stream);
            halo_w4a4_convrot_gemm_f16(
                eng->qa_buf, eng->sa_buf, bw.fc1.qw_swiz, bw.fc1.sw,
                bw.fc1.bias, nullptr, eng->fc1_buf, 5184, 4736, 1024, stream);
            halo_fused_gelu_wht64_q4(
                eng->fc1_buf, eng->qa_buf, eng->sa_buf, 5184, 4736, stream);
            halo_w4a4_convrot_gemm_f16(
                eng->qa_buf, eng->sa_buf, bw.fc2.qw_swiz, bw.fc2.sw,
                bw.fc2.bias, eng->x_tokens, eng->x_tokens, 5184, 1024, 4736, stream);
        } else {
            halo_layernorm_fp16(
                eng->x_tokens, bw.norm1_w, bw.norm1_b,
                eng->norm_fp16, 5184, 1024, 1e-5f, stream);
            halo_fp16_gemm_bias_res(
                eng->norm_fp16, bw.qkv.w_fp16, bw.qkv.bias, nullptr,
                eng->qkv_buf, 5184, 3072, 1024, stream);
            halo_rope_flash_attn_f16(
                eng->qkv_buf, bw.freqs_cis, eng->attn_out, 72, 72, 16, 64, win_sz, stream);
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

    // 4. [72, 72, 1024] -> [1024, 72, 72]
    halo_transpose_hwc_to_chw_f16(eng->x_tokens, eng->trunk_chw, 5184, 1024, stream);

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
