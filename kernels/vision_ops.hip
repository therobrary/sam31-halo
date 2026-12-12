#include "halo_sam.h"
#include <hipblaslt/hipblaslt.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <unordered_map>

namespace {

struct VisLtKey {
    hipblasOperation_t opA, opB;
    int M, N, K;
    bool operator==(const VisLtKey& o) const {
        return opA == o.opA && opB == o.opB && M == o.M && N == o.N && K == o.K;
    }
};
struct VisLtHash {
    size_t operator()(const VisLtKey& k) const {
        return (static_cast<size_t>(k.M) * 73856093u) ^
               (static_cast<size_t>(k.N) * 19349663u) ^
               (static_cast<size_t>(k.K) * 83492791u) ^
               (static_cast<size_t>(k.opA) << 1) ^ static_cast<size_t>(k.opB);
    }
};
struct VisLtPlan {
    hipblasLtMatmulAlgo_t algo;
    hipblasLtMatmulDesc_t desc;
    hipblasLtMatrixLayout_t layA, layB, layC;
};

static hipblasLtHandle_t g_vis_lt = nullptr;
static void* g_vis_ws = nullptr;
static constexpr size_t VIS_WS_BYTES = 32 * 1024 * 1024;
static std::unordered_map<VisLtKey, VisLtPlan, VisLtHash> g_vis_cache;
static std::mutex g_vis_mu;

void ensure_vis_lt() {
    if (!g_vis_lt) {
        hipblasLtCreate(&g_vis_lt);
        if (hipMalloc(&g_vis_ws, VIS_WS_BYTES) != hipSuccess) {
            fprintf(stderr, "vision_ops: hipMalloc ws failed\n");
            std::exit(1);
        }
    }
}

// Column-major GEMM: C_cm[M, N] = opA(A_cm) * opB(B_cm)
void lt_gemm_f16(
    hipblasOperation_t opA, hipblasOperation_t opB,
    int M, int N, int K,
    const __half* A, int lda,
    const __half* B, int ldb,
    __half* C, int ldc,
    hipStream_t stream) {
    std::lock_guard<std::mutex> lock(g_vis_mu);
    ensure_vis_lt();
    VisLtKey key{opA, opB, M, N, K};
    auto it = g_vis_cache.find(key);
    if (it == g_vis_cache.end()) {
        VisLtPlan plan{};
        hipblasLtMatmulDescCreate(&plan.desc, HIPBLAS_COMPUTE_32F, HIP_R_32F);
        hipblasLtMatmulDescSetAttribute(plan.desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
        hipblasLtMatmulDescSetAttribute(plan.desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));

        int rowsA = (opA == HIPBLAS_OP_N) ? M : K;
        int colsA = (opA == HIPBLAS_OP_N) ? K : M;
        int rowsB = (opB == HIPBLAS_OP_N) ? K : N;
        int colsB = (opB == HIPBLAS_OP_N) ? N : K;

        hipblasLtMatrixLayoutCreate(&plan.layA, HIP_R_16F, rowsA, colsA, lda);
        hipblasLtMatrixLayoutCreate(&plan.layB, HIP_R_16F, rowsB, colsB, ldb);
        hipblasLtMatrixLayoutCreate(&plan.layC, HIP_R_16F, M, N, ldc);

        hipblasLtMatmulPreference_t pref;
        hipblasLtMatmulPreferenceCreate(&pref);
        size_t ws_sz = VIS_WS_BYTES;
        hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_sz, sizeof(ws_sz));
        hipblasLtMatmulHeuristicResult_t heur;
        int ret = 0;
        hipblasLtMatmulAlgoGetHeuristic(g_vis_lt, plan.desc, plan.layA, plan.layB, plan.layC, plan.layC, pref, 1, &heur, &ret);
        hipblasLtMatmulPreferenceDestroy(pref);
        if (ret <= 0) {
            fprintf(stderr, "vision_ops lt_gemm_f16 heuristic failed M=%d N=%d K=%d\n", M, N, K);
            std::exit(1);
        }
        plan.algo = heur.algo;
        it = g_vis_cache.emplace(key, plan).first;
    }

    VisLtPlan& p = it->second;
    float alpha = 1.0f, beta = 0.0f;
    hipblasLtMatmul(g_vis_lt, p.desc, &alpha, A, p.layA, B, p.layB, &beta, C, p.layC, C, p.layC,
                    &p.algo, g_vis_ws, VIS_WS_BYTES, stream);
}

__global__ void crop_resize_norm_rgb_u8_kernel(
    const uint8_t* __restrict__ src, int src_w, int src_h,
    int cx0, int cy0, int crop_w, int crop_h,
    __half* __restrict__ dst_chw, int dst_w, int dst_h) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = dst_w * dst_h;
    if (idx >= total) return;

    int dx = idx % dst_w;
    int dy = idx / dst_w;

    float scale_x = static_cast<float>(crop_w) / dst_w;
    float scale_y = static_cast<float>(crop_h) / dst_h;

    if (scale_x <= 1.0f && scale_y <= 1.0f) {
        // Fast 2x2 bilinear sampling (align_corners=False) when upsampling or 1:1
        float sy = (dy + 0.5f) * scale_y - 0.5f;
        float sx = (dx + 0.5f) * scale_x - 0.5f;
        sy = fminf(fmaxf(sy, 0.0f), static_cast<float>(crop_h - 1));
        sx = fminf(fmaxf(sx, 0.0f), static_cast<float>(crop_w - 1));

        int y0 = static_cast<int>(floorf(sy));
        int x0 = static_cast<int>(floorf(sx));
        int y1 = min(y0 + 1, crop_h - 1);
        int x1 = min(x0 + 1, crop_w - 1);
        float wy = sy - y0;
        float wx = sx - x0;

        int gy0 = min(cy0 + y0, src_h - 1), gy1 = min(cy0 + y1, src_h - 1);
        int gx0 = min(cx0 + x0, src_w - 1), gx1 = min(cx0 + x1, src_w - 1);

        const uint8_t* p00 = src + (static_cast<size_t>(gy0) * src_w + gx0) * 3;
        const uint8_t* p01 = src + (static_cast<size_t>(gy0) * src_w + gx1) * 3;
        const uint8_t* p10 = src + (static_cast<size_t>(gy1) * src_w + gx0) * 3;
        const uint8_t* p11 = src + (static_cast<size_t>(gy1) * src_w + gx1) * 3;

        float w00 = (1.0f - wy) * (1.0f - wx);
        float w01 = (1.0f - wy) * wx;
        float w10 = wy * (1.0f - wx);
        float w11 = wy * wx;

        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            float val = w00 * p00[c] + w01 * p01[c] + w10 * p10[c] + w11 * p11[c];
            float norm_v = val * (2.0f / 255.0f) - 1.0f;
            dst_chw[static_cast<size_t>(c) * total + idx] = __float2half(norm_v);
        }
        return;
    }

    // Antialiased bilinear (triangle) downsampling matching torchvision v2.Resize(antialias=True)
    float support_x = fmaxf(scale_x, 1.0f);
    float support_y = fmaxf(scale_y, 1.0f);
    float inv_sx = 1.0f / support_x;
    float inv_sy = 1.0f / support_y;

    float cx = (dx + 0.5f) * scale_x;
    float cy = (dy + 0.5f) * scale_y;

    int ix0 = max(0, static_cast<int>(floorf(cx - support_x - 0.5f)));
    int ix1 = min(crop_w - 1, static_cast<int>(ceilf(cx + support_x - 0.5f)));
    int iy0 = max(0, static_cast<int>(floorf(cy - support_y - 0.5f)));
    int iy1 = min(crop_h - 1, static_cast<int>(ceilf(cy + support_y - 0.5f)));

    float sum_r = 0.0f, sum_g = 0.0f, sum_b = 0.0f, sum_w = 0.0f;
    for (int iy = iy0; iy <= iy1; ++iy) {
        float wy = 1.0f - fabsf((iy + 0.5f) - cy) * inv_sy;
        if (wy <= 0.0f) continue;
        int gy = min(cy0 + iy, src_h - 1);
        const uint8_t* row_ptr = src + static_cast<size_t>(gy) * src_w * 3;
        for (int ix = ix0; ix <= ix1; ++ix) {
            float wx = 1.0f - fabsf((ix + 0.5f) - cx) * inv_sx;
            if (wx <= 0.0f) continue;
            float w = wy * wx;
            int gx = min(cx0 + ix, src_w - 1);
            const uint8_t* px = row_ptr + static_cast<size_t>(gx) * 3;
            sum_r += w * px[0];
            sum_g += w * px[1];
            sum_b += w * px[2];
            sum_w += w;
        }
    }

    float inv_w = 1.0f / fmaxf(sum_w, 1e-8f);
    dst_chw[static_cast<size_t>(0) * total + idx] = __float2half((sum_r * inv_w) * (2.0f / 255.0f) - 1.0f);
    dst_chw[static_cast<size_t>(1) * total + idx] = __float2half((sum_g * inv_w) * (2.0f / 255.0f) - 1.0f);
    dst_chw[static_cast<size_t>(2) * total + idx] = __float2half((sum_b * inv_w) * (2.0f / 255.0f) - 1.0f);
}

__global__ void im2col_patch14_f16_kernel(
    const __half* __restrict__ src_chw, int H, int W, __half* __restrict__ col_out) {
    int grid_w = W / 14;
    int grid_h = H / 14;
    int num_tok = grid_h * grid_w;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = num_tok * 588;  // 3 * 14 * 14 = 588
    if (idx >= total) return;

    int tok = idx / 588;
    int rem = idx % 588;
    int c = rem / 196;
    int p = rem % 196;
    int py = p / 14;
    int px = p % 14;

    int ty = tok / grid_w;
    int tx = tok % grid_w;
    int y = ty * 14 + py;
    int x = tx * 14 + px;

    col_out[idx] = src_chw[(static_cast<size_t>(c) * H + y) * W + x];
}

__global__ void add_tiled_pos_embed_f16_kernel(
    __half* __restrict__ x, const __half* __restrict__ pos_embed,
    int H, int W, int C, int pretrain_grid, int has_cls_token) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = H * W * C;
    if (idx >= total) return;

    int c = idx % C;
    int tok = idx / C;
    int y = tok / W;
    int x_coord = tok % W;

    int py = y % pretrain_grid;
    int px = x_coord % pretrain_grid;
    int p_idx = (has_cls_token ? 1 : 0) + py * pretrain_grid + px;

    float v = __half2float(x[idx]) + __half2float(pos_embed[static_cast<size_t>(p_idx) * C + c]);
    x[idx] = __float2half(v);
}

__global__ void add_bias_chw_f16_kernel(
    __half* __restrict__ y_chw, const __half* __restrict__ bias, int C, int HW) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = C * HW;
    if (idx >= total) return;
    int c = idx / HW;
    y_chw[idx] = __float2half(__half2float(y_chw[idx]) + __half2float(bias[c]));
}

__global__ void transpose_hwc_to_chw_f16_kernel(
    const __half* __restrict__ src_hwc, __half* __restrict__ dst_chw, int HW, int C) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = HW * C;
    if (idx >= total) return;
    int c = idx % C;
    int hw = idx / C;
    dst_chw[static_cast<size_t>(c) * HW + hw] = src_hwc[idx];
}

// Reorder dconv_2x2 weights [C_in, C_out, 2, 2] -> [4*C_out, C_in]
__global__ void transpose_dconv2x2_w_kernel(
    const __half* __restrict__ w_src, __half* __restrict__ w_dst, int C_in, int C_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = C_in * C_out * 4;
    if (idx >= total) return;
    int k = idx % 4;
    int co = (idx / 4) % C_out;
    int ci = idx / (4 * C_out);
    int out_row = k * C_out + co;  // [4*C_out, C_in] row-major
    w_dst[static_cast<size_t>(out_row) * C_in + ci] = w_src[idx];
}

// Unshuffle GEMM output [4*C_out, H_in*W_in] -> [C_out, 2*H_in, 2*W_in] + bias + optional GELU
__global__ void unshuffle_dconv2x2_kernel(
    const __half* __restrict__ gemm_out,  // [4*C_out, H_in*W_in]
    const __half* __restrict__ bias,      // [C_out]
    __half* __restrict__ y_chw,           // [C_out, 2*H_in, 2*W_in]
    int C_out, int H_in, int W_in, int apply_gelu) {
    int H_out = H_in * 2;
    int W_out = W_in * 2;
    int HW_out = H_out * W_out;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = C_out * HW_out;
    if (idx >= total) return;

    int co = idx / HW_out;
    int rem = idx % HW_out;
    int oy = rem / W_out;
    int ox = rem % W_out;
    int iy = oy >> 1;
    int ix = ox >> 1;
    int ky = oy & 1;
    int kx = ox & 1;
    int k = ky * 2 + kx;

    size_t src_idx = static_cast<size_t>(k * C_out + co) * (H_in * W_in) + iy * W_in + ix;
    float v = __half2float(gemm_out[src_idx]);
    if (bias != nullptr) v += __half2float(bias[co]);
    if (apply_gelu) {
        v = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
    }
    y_chw[idx] = __float2half(v);
}

// im2col 3x3 pad=1 for a strip of H_chunk rows starting at y_start (3D grid, zero integer div/mod)
__global__ void im2col_3x3_strip_kernel(
    const __half* __restrict__ x_chw, __half* __restrict__ col_chw,
    int C_in, int H, int W, int y_start, int H_chunk) {
    int dx = blockIdx.x * 32 + threadIdx.x;
    int ly = blockIdx.y;
    int ci = blockIdx.z;
    if (dx >= W || ly >= H_chunk || ci >= C_in) return;

    int dy = y_start + ly;
    int HW_strip = H_chunk * W;
    int col_sp = ly * W + dx;
    const __half* x_ch = x_chw + static_cast<size_t>(ci) * H * W;
    const __half zero_h = __float2half(0.0f);

    #pragma unroll
    for (int ky = -1; ky <= 1; ++ky) {
        int sy = dy + ky;
        bool y_ok = (sy >= 0 && sy < H);
        const __half* row = y_ok ? (x_ch + static_cast<size_t>(sy) * W) : nullptr;
        #pragma unroll
        for (int kx = -1; kx <= 1; ++kx) {
            int sx = dx + kx;
            __half v = (y_ok && sx >= 0 && sx < W) ? row[sx] : zero_h;
            int k_rem = (ky + 1) * 3 + (kx + 1);
            col_chw[static_cast<size_t>(ci * 9 + k_rem) * HW_strip + col_sp] = v;
        }
    }
}

__global__ void scatter_strip_bias_kernel(
    const __half* __restrict__ strip_chw, const __half* __restrict__ bias,
    __half* __restrict__ out_chw, int C_out, int H, int W, int y_start, int H_chunk) {
    int dx = blockIdx.x * 32 + threadIdx.x;
    int ly = blockIdx.y;
    int co = blockIdx.z;
    if (dx >= W || ly >= H_chunk || co >= C_out) return;
    int HW_strip = H_chunk * W;
    float v = __half2float(strip_chw[static_cast<size_t>(co) * HW_strip + ly * W + dx])
            + (bias ? __half2float(bias[co]) : 0.f);
    out_chw[(static_cast<size_t>(co) * H + (y_start + ly)) * W + dx] = __float2half(v);
}

__global__ void layernorm2d_f16_kernel(
    const __half* __restrict__ x_chw, const __half* __restrict__ gamma, const __half* __restrict__ beta,
    __half* __restrict__ y_chw, int C, int HW, float eps) {
    int sp = blockIdx.x * blockDim.x + threadIdx.x;
    if (sp >= HW) return;
    float sum = 0.f, sum_sq = 0.f;
    for (int c = 0; c < C; ++c) {
        float v = __half2float(x_chw[static_cast<size_t>(c) * HW + sp]);
        sum += v;
        sum_sq += v * v;
    }
    float mean = sum / C;
    float inv_std = rsqrtf(fmaxf(0.f, sum_sq / C - mean * mean) + eps);
    for (int c = 0; c < C; ++c) {
        size_t idx = static_cast<size_t>(c) * HW + sp;
        float v = (__half2float(x_chw[idx]) - mean) * inv_std;
        y_chw[idx] = __float2half(v * __half2float(gamma[c]) + __half2float(beta[c]));
    }
}

// Fast Guided Filter helpers
__global__ void rgb_u8_to_luma_and_prods_kernel(
    const uint8_t* __restrict__ rgb, const float* __restrict__ p,
    float* __restrict__ I, float* __restrict__ II, float* __restrict__ Ip, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    const uint8_t* px = rgb + static_cast<size_t>(idx) * 3;
    float luma = (0.299f * px[0] + 0.587f * px[1] + 0.114f * px[2]) * (1.0f / 255.0f);
    float pv = p[idx];
    I[idx] = luma;
    II[idx] = luma * luma;
    Ip[idx] = luma * pv;
}

__global__ void box_horiz_kernel(const float* __restrict__ in, float* __restrict__ out, int W, int H, int r) {
    int y = blockIdx.y;
    int tx = threadIdx.x;
    int bx = blockIdx.x * 256;
    int x = bx + tx;
    if (y >= H) return;

    const float* row = in + static_cast<size_t>(y) * W;
    if (r <= 64) {
        __shared__ float s_row[256 + 128];
        if (x < W) s_row[64 + tx] = row[x];
        if (tx < r) {
            int lx = bx - r + tx;
            s_row[64 - r + tx] = (lx >= 0 && lx < W) ? row[lx] : 0.f;
            int rx = bx + 256 + tx;
            s_row[64 + 256 + tx] = (rx < W) ? row[rx] : 0.f;
        }
        __syncthreads();
        if (x >= W) return;
        int sx0 = max(0, x - r) - bx;
        int sx1 = min(W - 1, x + r) - bx;
        float sum = 0.f;
        for (int xi = sx0; xi <= sx1; ++xi) sum += s_row[64 + xi];
        out[static_cast<size_t>(y) * W + x] = sum / static_cast<float>(sx1 - sx0 + 1);
    } else {
        if (x >= W) return;
        int x0 = max(0, x - r), x1 = min(W - 1, x + r);
        float sum = 0.f;
        for (int xi = x0; xi <= x1; ++xi) sum += row[xi];
        out[static_cast<size_t>(y) * W + x] = sum / static_cast<float>(x1 - x0 + 1);
    }
}

constexpr int GF_VERT_STRIP = 32;

__global__ void box_vert_kernel(const float* __restrict__ in, float* __restrict__ out, int W, int H, int r) {
    int x = blockIdx.x * 256 + threadIdx.x;
    if (x >= W) return;
    int y_start = blockIdx.y * GF_VERT_STRIP;
    if (y_start >= H) return;

    int y0 = max(0, y_start - r);
    int y1 = min(H - 1, y_start + r);
    float sum = 0.f;
    for (int yi = y0; yi <= y1; ++yi) sum += in[static_cast<size_t>(yi) * W + x];
    out[static_cast<size_t>(y_start) * W + x] = sum / static_cast<float>(y1 - y0 + 1);

    int y_end = min(H, y_start + GF_VERT_STRIP);
    for (int y = y_start + 1; y < y_end; ++y) {
        int add_y = y + r;
        int sub_y = y - r - 1;
        if (add_y < H) sum += in[static_cast<size_t>(add_y) * W + x];
        if (sub_y >= 0) sum -= in[static_cast<size_t>(sub_y) * W + x];
        int cnt = min(H - 1, y + r) - max(0, y - r) + 1;
        out[static_cast<size_t>(y) * W + x] = sum / static_cast<float>(cnt);
    }
}

__global__ void gf_ab_kernel(
    const float* __restrict__ mI, const float* __restrict__ mp,
    const float* __restrict__ mII, const float* __restrict__ mIp,
    float* __restrict__ a_out, float* __restrict__ b_out, int N, float eps) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    float mi = mI[idx], mpv = mp[idx];
    float var_i = fmaxf(0.f, mII[idx] - mi * mi);
    float cov_ip = mIp[idx] - mi * mpv;
    float a = cov_ip / (var_i + eps);
    a_out[idx] = a;
    b_out[idx] = mpv - a * mi;
}

__global__ void gf_final_kernel(
    const float* __restrict__ ma, const float* __restrict__ mb, const float* __restrict__ I,
    float* __restrict__ out, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    out[idx] = ma[idx] * I[idx] + mb[idx];
}

__global__ void rgb_u8_luma_sq_kernel(
    const uint8_t* __restrict__ rgb, float* __restrict__ I, float* __restrict__ II, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    const uint8_t* px = rgb + static_cast<size_t>(idx) * 3;
    float luma = (0.299f * px[0] + 0.587f * px[1] + 0.114f * px[2]) * (1.0f / 255.0f);
    I[idx] = luma;
    II[idx] = luma * luma;
}

__global__ void gf_var_kernel(
    const float* __restrict__ mI, const float* __restrict__ mII, float* __restrict__ varI, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    float mi = mI[idx];
    varI[idx] = fmaxf(0.f, mII[idx] - mi * mi);
}

__global__ void find_bbox_288_kernel(
    const float* __restrict__ mask_288, float scan_thresh,
    int orig_w, int orig_h, int pad_px, int* __restrict__ out_box) {
    __shared__ int s_min_x[256], s_min_y[256], s_max_x[256], s_max_y[256];
    int tid = threadIdx.x;
    int lx0 = 288, ly0 = 288, lx1 = -1, ly1 = -1;
    constexpr int TOTAL = 288 * 288;
    for (int i = tid; i < TOTAL; i += 256) {
        if (mask_288[i] > scan_thresh) {
            int y = i / 288;
            int x = i % 288;
            lx0 = min(lx0, x);
            ly0 = min(ly0, y);
            lx1 = max(lx1, x);
            ly1 = max(ly1, y);
        }
    }
    s_min_x[tid] = lx0;
    s_min_y[tid] = ly0;
    s_max_x[tid] = lx1;
    s_max_y[tid] = ly1;
    __syncthreads();

    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            s_min_x[tid] = min(s_min_x[tid], s_min_x[tid + s]);
            s_min_y[tid] = min(s_min_y[tid], s_min_y[tid + s]);
            s_max_x[tid] = max(s_max_x[tid], s_max_x[tid + s]);
            s_max_y[tid] = max(s_max_y[tid], s_max_y[tid + s]);
        }
        __syncthreads();
    }

    if (tid == 0) {
        int tx0 = s_min_x[0], ty0 = s_min_y[0], tx1 = s_max_x[0], ty1 = s_max_y[0];
        if (tx1 < tx0 || ty1 < ty0) {
            out_box[0] = 0; out_box[1] = 0; out_box[2] = 0; out_box[3] = 0;
        } else {
            int bx0 = max(0, static_cast<int>(floorf(static_cast<float>(tx0 - 1) * orig_w / 288.0f)) - pad_px);
            int by0 = max(0, static_cast<int>(floorf(static_cast<float>(ty0 - 1) * orig_h / 288.0f)) - pad_px);
            int bx1 = min(orig_w, static_cast<int>(ceilf(static_cast<float>(tx1 + 2) * orig_w / 288.0f)) + pad_px);
            int by1 = min(orig_h, static_cast<int>(ceilf(static_cast<float>(ty1 + 2) * orig_h / 288.0f)) + pad_px);
            out_box[0] = bx0; out_box[1] = by0; out_box[2] = bx1; out_box[3] = by1;
        }
    }
}

__device__ __forceinline__ float sample_bilinear_288(
    const float* __restrict__ src, int full_x, int full_y, int orig_w, int orig_h) {
    float sy = (full_y + 0.5f) * (288.0f / static_cast<float>(orig_h)) - 0.5f;
    float sx = (full_x + 0.5f) * (288.0f / static_cast<float>(orig_w)) - 0.5f;
    sy = fminf(fmaxf(sy, 0.0f), 287.0f);
    sx = fminf(fmaxf(sx, 0.0f), 287.0f);
    int y0 = static_cast<int>(floorf(sy));
    int x0 = static_cast<int>(floorf(sx));
    int y1 = min(y0 + 1, 287);
    int x1 = min(x0 + 1, 287);
    float wy = sy - y0;
    float wx = sx - x0;
    float v00 = src[y0 * 288 + x0];
    float v01 = src[y0 * 288 + x1];
    float v10 = src[y1 * 288 + x0];
    float v11 = src[y1 * 288 + x1];
    return (1.0f - wy) * ((1.0f - wx) * v00 + wx * v01) + wy * ((1.0f - wx) * v10 + wx * v11);
}

__global__ void bilinear_resize_crop_288_to_u8_kernel(
    const float* __restrict__ src_288,
    int bx0, int by0, int bw, int bh, int orig_w, int orig_h,
    float threshold, uint8_t* __restrict__ out_u8) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(bw) * bh;
    if (idx >= total) return;
    int cx = static_cast<int>(idx % bw);
    int cy = static_cast<int>(idx / bw);
    float v = sample_bilinear_288(src_288, bx0 + cx, by0 + cy, orig_w, orig_h);
    out_u8[idx] = (v > threshold) ? 1 : 0;
}

__global__ void bilinear_resize_crop_288_to_f32_kernel(
    const float* __restrict__ src_288,
    int bx0, int by0, int bw, int bh, int orig_w, int orig_h,
    float* __restrict__ out_f32) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(bw) * bh;
    if (idx >= total) return;
    int cx = static_cast<int>(idx % bw);
    int cy = static_cast<int>(idx / bw);
    out_f32[idx] = sample_bilinear_288(src_288, bx0 + cx, by0 + cy, orig_w, orig_h);
}

__global__ void gf_crop_ip_from_cached_kernel(
    const float* __restrict__ I_full, const float* __restrict__ p_crop,
    float* __restrict__ Ip_crop, int bx0, int by0, int bw, int bh, int orig_w) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(bw) * bh;
    if (idx >= total) return;
    int cx = static_cast<int>(idx % bw);
    int cy = static_cast<int>(idx / bw);
    float iv = I_full[static_cast<size_t>(by0 + cy) * orig_w + (bx0 + cx)];
    Ip_crop[idx] = iv * p_crop[idx];
}

__global__ void gf_crop_rgb_to_luma_prods_kernel(
    const uint8_t* __restrict__ rgb_full, const float* __restrict__ p_crop,
    float* __restrict__ I_crop, float* __restrict__ II_crop, float* __restrict__ Ip_crop,
    int bx0, int by0, int bw, int bh, int orig_w) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(bw) * bh;
    if (idx >= total) return;
    int cx = static_cast<int>(idx % bw);
    int cy = static_cast<int>(idx / bw);
    const uint8_t* px = rgb_full + (static_cast<size_t>(by0 + cy) * orig_w + (bx0 + cx)) * 3;
    float iv = (0.299f * px[0] + 0.587f * px[1] + 0.114f * px[2]) * (1.0f / 255.0f);
    I_crop[idx] = iv;
    II_crop[idx] = iv * iv;
    Ip_crop[idx] = iv * p_crop[idx];
}

__global__ void gf_ab_cached_crop_kernel(
    const float* __restrict__ mI_full, const float* __restrict__ varI_full,
    const float* __restrict__ mp_crop, const float* __restrict__ mIp_crop,
    float* __restrict__ a_crop, float* __restrict__ b_crop,
    int bx0, int by0, int bw, int bh, int orig_w, float eps) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(bw) * bh;
    if (idx >= total) return;
    int cx = static_cast<int>(idx % bw);
    int cy = static_cast<int>(idx / bw);
    size_t fidx = static_cast<size_t>(by0 + cy) * orig_w + (bx0 + cx);
    float mi = mI_full[fidx];
    float vari = varI_full[fidx];
    float mpv = mp_crop[idx];
    float a = (mIp_crop[idx] - mi * mpv) / (vari + eps);
    a_crop[idx] = a;
    b_crop[idx] = mpv - a * mi;
}

__global__ void gf_final_threshold_cached_crop_kernel(
    const float* __restrict__ ma_crop, const float* __restrict__ mb_crop,
    const float* __restrict__ I_full,
    int bx0, int by0, int bw, int bh, int orig_w, float threshold, uint8_t* __restrict__ out_u8) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(bw) * bh;
    if (idx >= total) return;
    int cx = static_cast<int>(idx % bw);
    int cy = static_cast<int>(idx / bw);
    float iv = I_full[static_cast<size_t>(by0 + cy) * orig_w + (bx0 + cx)];
    out_u8[idx] = ((ma_crop[idx] * iv + mb_crop[idx]) > threshold) ? 1 : 0;
}

__global__ void gf_final_threshold_crop_kernel(
    const float* __restrict__ ma_crop, const float* __restrict__ mb_crop,
    const float* __restrict__ I_crop, int N, float threshold, uint8_t* __restrict__ out_u8) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<size_t>(N)) return;
    out_u8[idx] = ((ma_crop[idx] * I_crop[idx] + mb_crop[idx]) > threshold) ? 1 : 0;
}

static void run_box_filter_2d(
    const float* src, float* tmp, float* dst, int W, int H, int radius, hipStream_t stream) {
    dim3 bh_grid((W + 255) / 256, H);
    dim3 bv_grid((W + 255) / 256, (H + GF_VERT_STRIP - 1) / GF_VERT_STRIP);
    hipLaunchKernelGGL(box_horiz_kernel, bh_grid, dim3(256), 0, stream, src, tmp, W, H, radius);
    hipLaunchKernelGGL(box_vert_kernel, bv_grid, dim3(256), 0, stream, tmp, dst, W, H, radius);
}

struct PostprocCropWs {
    std::mutex mu;
    int* box_dev = nullptr;
    float* p_crop = nullptr;
    float* tmp_crop = nullptr;
    float* buf[7] = {};  // mI/Ip/mIp/II/mII/a/b (up to 7 crop buffers)
    uint8_t* u8_crop = nullptr;
    size_t cap_pixels = 0;

    void ensure(size_t pixels) {
        if (!box_dev) (void)hipMalloc(&box_dev, 4 * sizeof(int));
        if (pixels > cap_pixels) {
            if (p_crop) (void)hipFree(p_crop);
            if (tmp_crop) (void)hipFree(tmp_crop);
            for (int i = 0; i < 7; ++i) {
                if (buf[i]) (void)hipFree(buf[i]);
            }
            if (u8_crop) (void)hipFree(u8_crop);
            (void)hipMalloc(&p_crop, pixels * sizeof(float));
            (void)hipMalloc(&tmp_crop, pixels * sizeof(float));
            for (int i = 0; i < 7; ++i) (void)hipMalloc(&buf[i], pixels * sizeof(float));
            (void)hipMalloc(&u8_crop, pixels);
            cap_pixels = pixels;
        }
    }

    ~PostprocCropWs() {
        if (box_dev) (void)hipFree(box_dev);
        if (p_crop) (void)hipFree(p_crop);
        if (tmp_crop) (void)hipFree(tmp_crop);
        for (int i = 0; i < 7; ++i) {
            if (buf[i]) (void)hipFree(buf[i]);
        }
        if (u8_crop) (void)hipFree(u8_crop);
    }
};

static PostprocCropWs g_crop_pp;

}  // namespace

struct HaloGfCache {
    int W = 0, H = 0, radius = 0;
    float* I = nullptr;
    float* mI = nullptr;
    float* varI = nullptr;
    float* tmp = nullptr;
    float* II = nullptr;
    size_t cap = 0;

    void ensure(const uint8_t* rgb_dev, int w, int h, int rad, hipStream_t stream) {
        if (W == w && H == h && radius == rad && I != nullptr) return;
        size_t N = static_cast<size_t>(w) * h;
        if (N > cap) {
            if (I) (void)hipFree(I);
            if (mI) (void)hipFree(mI);
            if (varI) (void)hipFree(varI);
            if (tmp) (void)hipFree(tmp);
            if (II) (void)hipFree(II);
            (void)hipMalloc(&I, N * sizeof(float));
            (void)hipMalloc(&mI, N * sizeof(float));
            (void)hipMalloc(&varI, N * sizeof(float));
            (void)hipMalloc(&tmp, N * sizeof(float));
            (void)hipMalloc(&II, N * sizeof(float));
            cap = N;
        }
        W = w; H = h; radius = rad;
        int grd = static_cast<int>((N + 255) / 256);
        hipLaunchKernelGGL(rgb_u8_luma_sq_kernel, dim3(grd), dim3(256), 0, stream, rgb_dev, I, II, static_cast<int>(N));
        run_box_filter_2d(I, tmp, mI, w, h, rad, stream);
        run_box_filter_2d(II, tmp, varI, w, h, rad, stream);  // temporarily mII
        hipLaunchKernelGGL(gf_var_kernel, dim3(grd), dim3(256), 0, stream, mI, varI, varI, static_cast<int>(N));
    }

    ~HaloGfCache() {
        if (I) (void)hipFree(I);
        if (mI) (void)hipFree(mI);
        if (varI) (void)hipFree(varI);
        if (tmp) (void)hipFree(tmp);
        if (II) (void)hipFree(II);
    }
};

extern "C" {

void halo_crop_resize_norm_rgb_u8(
    const uint8_t* src_rgb, int src_w, int src_h,
    int crop_x0, int crop_y0, int crop_x1, int crop_y1,
    __half* dst_chw, int dst_w, int dst_h, hipStream_t stream) {
    int crop_w = crop_x1 - crop_x0;
    int crop_h = crop_y1 - crop_y0;
    int total = dst_w * dst_h;
    int blk = 256;
    hipLaunchKernelGGL(
        crop_resize_norm_rgb_u8_kernel,
        dim3((total + blk - 1) / blk), dim3(blk), 0, stream,
        src_rgb, src_w, src_h, crop_x0, crop_y0, crop_w, crop_h, dst_chw, dst_w, dst_h);
}

void halo_im2col_patch14_f16(
    const __half* src_chw, int H, int W, __half* col_out, hipStream_t stream) {
    int total = (H / 14) * (W / 14) * 588;
    int blk = 256;
    hipLaunchKernelGGL(
        im2col_patch14_f16_kernel,
        dim3((total + blk - 1) / blk), dim3(blk), 0, stream,
        src_chw, H, W, col_out);
}

void halo_add_tiled_pos_embed_f16(
    __half* x, const __half* pos_embed,
    int H, int W, int C, int pretrain_grid, int has_cls_token, hipStream_t stream) {
    int total = H * W * C;
    int blk = 256;
    hipLaunchKernelGGL(
        add_tiled_pos_embed_f16_kernel,
        dim3((total + blk - 1) / blk), dim3(blk), 0, stream,
        x, pos_embed, H, W, C, pretrain_grid, has_cls_token);
}

void halo_transpose_hwc_to_chw_f16(
    const __half* src_hwc, __half* dst_chw, int HW, int C, hipStream_t stream) {
    int total = HW * C;
    hipLaunchKernelGGL(transpose_hwc_to_chw_f16_kernel, dim3((total + 255) / 256), dim3(256), 0, stream,
                       src_hwc, dst_chw, HW, C);
}

void halo_dconv_2x2_prepack_w_f16(
    const __half* w_src, __half* w_re, int C_in, int C_out, hipStream_t stream) {
    int total_w = C_in * C_out * 4;
    hipLaunchKernelGGL(transpose_dconv2x2_w_kernel, dim3((total_w + 255) / 256), dim3(256), 0, stream,
                       w_src, w_re, C_in, C_out);
}

void halo_dconv_2x2_gelu_ws_f16(
    const __half* x_chw, const __half* w_re, const __half* b,
    __half* y_chw, __half* gemm_ws,
    int C_in, int H_in, int W_in, int C_out, int apply_gelu, hipStream_t stream) {
    int HW_in = H_in * W_in;
    lt_gemm_f16(HIPBLAS_OP_N, HIPBLAS_OP_N, HW_in, 4 * C_out, C_in,
                x_chw, HW_in, w_re, C_in, gemm_ws, HW_in, stream);
    int total_y = C_out * (H_in * 2) * (W_in * 2);
    hipLaunchKernelGGL(unshuffle_dconv2x2_kernel, dim3((total_y + 255) / 256), dim3(256), 0, stream,
                       gemm_ws, b, y_chw, C_out, H_in, W_in, apply_gelu);
}

void halo_dconv_2x2_gelu_f16(
    const __half* x_chw, const __half* w, const __half* b,
    __half* y_chw, int C_in, int H_in, int W_in, int C_out, int apply_gelu, hipStream_t stream) {
    __half *w_re, *gemm_out;
    size_t w_sz = static_cast<size_t>(4 * C_out) * C_in * sizeof(__half);
    size_t g_sz = static_cast<size_t>(4 * C_out) * H_in * W_in * sizeof(__half);
    (void)hipMalloc(&w_re, w_sz);
    (void)hipMalloc(&gemm_out, g_sz);
    halo_dconv_2x2_prepack_w_f16(w, w_re, C_in, C_out, stream);
    halo_dconv_2x2_gelu_ws_f16(x_chw, w_re, b, y_chw, gemm_out, C_in, H_in, W_in, C_out, apply_gelu, stream);
    (void)hipFree(gemm_out);
    (void)hipFree(w_re);
}

void halo_layernorm2d_f16(
    const __half* x_chw, const __half* gamma, const __half* beta,
    __half* y_chw, int C, int H, int W, float eps, hipStream_t stream) {
    int HW = H * W;
    hipLaunchKernelGGL(layernorm2d_f16_kernel, dim3((HW + 255) / 256), dim3(256), 0, stream,
                       x_chw, gamma, beta, y_chw, C, HW, eps);
}

void halo_conv2d_1x1_chw_f16(
    const __half* x_chw, const __half* w_oi, const __half* b,
    __half* y_chw, int C_in, int C_out, int H, int W, hipStream_t stream) {
    int HW = H * W;
    // Column-major: y_chw[HW, C_out] = x_chw[HW, C_in] * w_oi[C_in, C_out]
    lt_gemm_f16(HIPBLAS_OP_N, HIPBLAS_OP_N, HW, C_out, C_in,
                x_chw, HW, w_oi, C_in, y_chw, HW, stream);
    if (b != nullptr) {
        int total = C_out * HW;
        hipLaunchKernelGGL(add_bias_chw_f16_kernel, dim3((total + 255) / 256), dim3(256), 0, stream,
                           y_chw, b, C_out, HW);
    }
}

void halo_conv2d_3x3_chw_f16(
    const __half* x_chw, const __half* w_oihw, const __half* b,
    __half* y_chw, __half* col_workspace, int C_in, int C_out, int H, int W, hipStream_t stream) {
    // Strip along H so im2col workspace stays bounded (H_strip <= 72 rows)
    int H_strip_max = 72;
    int K_col = C_in * 9;
    for (int y0 = 0; y0 < H; y0 += H_strip_max) {
        int h_c = std::min(H_strip_max, H - y0);
        int hw_s = h_c * W;
        __half* col_buf = col_workspace;

        hipLaunchKernelGGL(im2col_3x3_strip_kernel,
                           dim3((W + 31) / 32, h_c, C_in), dim3(32), 0, stream,
                           x_chw, col_buf, C_in, H, W, y0, h_c);

        if (y0 == 0 && h_c == H) {
            lt_gemm_f16(HIPBLAS_OP_N, HIPBLAS_OP_N, hw_s, C_out, K_col,
                        col_buf, hw_s, w_oihw, K_col, y_chw, hw_s, stream);
            if (b != nullptr) {
                int total = C_out * hw_s;
                hipLaunchKernelGGL(add_bias_chw_f16_kernel, dim3((total + 255) / 256), dim3(256), 0, stream,
                                   y_chw, b, C_out, hw_s);
            }
        } else {
            __half* out_buf = col_workspace + static_cast<size_t>(K_col) * hw_s;
            lt_gemm_f16(HIPBLAS_OP_N, HIPBLAS_OP_N, hw_s, C_out, K_col,
                        col_buf, hw_s, w_oihw, K_col, out_buf, hw_s, stream);
            hipLaunchKernelGGL(scatter_strip_bias_kernel,
                               dim3((W + 31) / 32, h_c, C_out), dim3(32), 0, stream,
                               out_buf, b, y_chw, C_out, H, W, y0, h_c);
        }
    }
}

void halo_fast_guided_filter_u8(
    const uint8_t* guide_rgb, const float* mask_logits,
    float* refined_logits, float* workspace,
    int W, int H, int radius, float eps, hipStream_t stream) {
    size_t N = static_cast<size_t>(W) * H;
    float* I    = workspace + 0 * N;
    float* II   = workspace + 1 * N;
    float* Ip   = workspace + 2 * N;
    float* tmp  = workspace + 3 * N;
    float* mI   = workspace + 4 * N;
    float* mp   = workspace + 5 * N;
    float* mII  = workspace + 6 * N;
    float* mIp  = workspace + 7 * N;
    float* a    = workspace + 8 * N;
    float* b    = workspace + 9 * N;

    int blk = 256;
    int grd = static_cast<int>((N + blk - 1) / blk);
    hipLaunchKernelGGL(rgb_u8_to_luma_and_prods_kernel, dim3(grd), dim3(blk), 0, stream,
                       guide_rgb, mask_logits, I, II, Ip, static_cast<int>(N));

    auto box_filter = [&](const float* src, float* dst) {
        run_box_filter_2d(src, tmp, dst, W, H, radius, stream);
    };

    box_filter(I, mI);
    box_filter(mask_logits, mp);
    box_filter(II, mII);
    box_filter(Ip, mIp);

    hipLaunchKernelGGL(gf_ab_kernel, dim3(grd), dim3(blk), 0, stream,
                       mI, mp, mII, mIp, a, b, static_cast<int>(N), eps);
    box_filter(a, mI);  // reuse mI as ma
    box_filter(b, mp);  // reuse mp as mb

    hipLaunchKernelGGL(gf_final_kernel, dim3(grd), dim3(blk), 0, stream,
                       mI, mp, I, refined_logits, static_cast<int>(N));
}

HaloGfCache* halo_gf_cache_create(void) {
    return new HaloGfCache();
}

void halo_gf_cache_destroy(HaloGfCache* cache) {
    delete cache;
}

void halo_postprocess_mask_dev_crop(
    const float* mask_288_dev,
    HaloGfCache* gf_cache_opt,
    const uint8_t* rgb_dev,
    int orig_w, int orig_h,
    int use_guided_filter, int gf_radius, float gf_eps,
    float threshold,
    uint8_t* out_crop_u8_host,
    int* out_box_xyxy,
    hipStream_t stream) {
    std::lock_guard<std::mutex> lock(g_crop_pp.mu);
    g_crop_pp.ensure(1);  // ensures box_dev allocated
    bool do_gf = (use_guided_filter != 0 && rgb_dev != nullptr);
    float scan_t = do_gf ? (threshold - 1.5f) : threshold;
    int pad_px = do_gf ? (2 * gf_radius + 4) : 2;

    hipLaunchKernelGGL(find_bbox_288_kernel, dim3(1), dim3(256), 0, stream,
                       mask_288_dev, scan_t, orig_w, orig_h, pad_px, g_crop_pp.box_dev);
    (void)hipMemcpyAsync(out_box_xyxy, g_crop_pp.box_dev, 4 * sizeof(int), hipMemcpyDeviceToHost, stream);
    (void)hipStreamSynchronize(stream);

    int bx0 = out_box_xyxy[0], by0 = out_box_xyxy[1], bx1 = out_box_xyxy[2], by1 = out_box_xyxy[3];
    if (bx1 <= bx0 || by1 <= by0) {
        return;
    }

    int bw = bx1 - bx0;
    int bh = by1 - by0;
    size_t crop_pix = static_cast<size_t>(bw) * bh;
    g_crop_pp.ensure(crop_pix);
    int grd = static_cast<int>((crop_pix + 255) / 256);

    if (!do_gf) {
        hipLaunchKernelGGL(bilinear_resize_crop_288_to_u8_kernel, dim3(grd), dim3(256), 0, stream,
                           mask_288_dev, bx0, by0, bw, bh, orig_w, orig_h, threshold, g_crop_pp.u8_crop);
    } else {
        hipLaunchKernelGGL(bilinear_resize_crop_288_to_f32_kernel, dim3(grd), dim3(256), 0, stream,
                           mask_288_dev, bx0, by0, bw, bh, orig_w, orig_h, g_crop_pp.p_crop);
        float* mp  = g_crop_pp.buf[0];
        float* Ip  = g_crop_pp.buf[1];
        float* mIp = g_crop_pp.buf[2];
        float* a   = g_crop_pp.buf[3];
        float* b   = g_crop_pp.buf[4];

        if (gf_cache_opt != nullptr) {
            gf_cache_opt->ensure(rgb_dev, orig_w, orig_h, gf_radius, stream);
            hipLaunchKernelGGL(gf_crop_ip_from_cached_kernel, dim3(grd), dim3(256), 0, stream,
                               gf_cache_opt->I, g_crop_pp.p_crop, Ip, bx0, by0, bw, bh, orig_w);
            run_box_filter_2d(g_crop_pp.p_crop, g_crop_pp.tmp_crop, mp, bw, bh, gf_radius, stream);
            run_box_filter_2d(Ip, g_crop_pp.tmp_crop, mIp, bw, bh, gf_radius, stream);
            hipLaunchKernelGGL(gf_ab_cached_crop_kernel, dim3(grd), dim3(256), 0, stream,
                               gf_cache_opt->mI, gf_cache_opt->varI, mp, mIp, a, b,
                               bx0, by0, bw, bh, orig_w, gf_eps);
            run_box_filter_2d(a, g_crop_pp.tmp_crop, mp, bw, bh, gf_radius, stream);
            run_box_filter_2d(b, g_crop_pp.tmp_crop, mIp, bw, bh, gf_radius, stream);
            hipLaunchKernelGGL(gf_final_threshold_cached_crop_kernel, dim3(grd), dim3(256), 0, stream,
                               mp, mIp, gf_cache_opt->I, bx0, by0, bw, bh, orig_w, threshold, g_crop_pp.u8_crop);
        } else {
            float* I_c  = g_crop_pp.buf[5];
            float* II_c = g_crop_pp.buf[6];
            hipLaunchKernelGGL(gf_crop_rgb_to_luma_prods_kernel, dim3(grd), dim3(256), 0, stream,
                               rgb_dev, g_crop_pp.p_crop, I_c, II_c, Ip, bx0, by0, bw, bh, orig_w);
            run_box_filter_2d(g_crop_pp.p_crop, g_crop_pp.tmp_crop, mp, bw, bh, gf_radius, stream);
            run_box_filter_2d(Ip, g_crop_pp.tmp_crop, mIp, bw, bh, gf_radius, stream);
            run_box_filter_2d(I_c, g_crop_pp.tmp_crop, a, bw, bh, gf_radius, stream);   // mI in a
            run_box_filter_2d(II_c, g_crop_pp.tmp_crop, b, bw, bh, gf_radius, stream);  // mII in b
            hipLaunchKernelGGL(gf_ab_kernel, dim3(grd), dim3(256), 0, stream,
                               a, mp, b, mIp, a, b, static_cast<int>(crop_pix), gf_eps);
            run_box_filter_2d(a, g_crop_pp.tmp_crop, mp, bw, bh, gf_radius, stream);
            run_box_filter_2d(b, g_crop_pp.tmp_crop, mIp, bw, bh, gf_radius, stream);
            hipLaunchKernelGGL(gf_final_threshold_crop_kernel, dim3(grd), dim3(256), 0, stream,
                               mp, mIp, I_c, static_cast<int>(crop_pix), threshold, g_crop_pp.u8_crop);
        }
    }

    (void)hipMemcpyAsync(out_crop_u8_host, g_crop_pp.u8_crop, crop_pix, hipMemcpyDeviceToHost, stream);
    (void)hipStreamSynchronize(stream);
}

void halo_upsample_288_threshold_dev_crop(
    const float* mask_288_dev,
    int crop_w, int crop_h,
    float threshold,
    uint8_t* out_crop_u8_host,
    hipStream_t stream) {
    if (!mask_288_dev || !out_crop_u8_host || crop_w <= 0 || crop_h <= 0) return;
    std::lock_guard<std::mutex> lock(g_crop_pp.mu);
    size_t crop_pix = static_cast<size_t>(crop_w) * crop_h;
    g_crop_pp.ensure(crop_pix);
    int grd = static_cast<int>((crop_pix + 255) / 256);
    hipLaunchKernelGGL(bilinear_resize_crop_288_to_u8_kernel, dim3(grd), dim3(256), 0, stream,
                       mask_288_dev, 0, 0, crop_w, crop_h, crop_w, crop_h, threshold, g_crop_pp.u8_crop);
    (void)hipMemcpyAsync(out_crop_u8_host, g_crop_pp.u8_crop, crop_pix, hipMemcpyDeviceToHost, stream);
    (void)hipStreamSynchronize(stream);
}

}  // extern "C"
