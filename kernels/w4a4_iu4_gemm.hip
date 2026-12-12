#include "halo_sam.h"
#include <hipblaslt/hipblaslt.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>

using i32x2 = int __attribute__((ext_vector_type(2)));
using i32x8 = int __attribute__((ext_vector_type(8)));
using f32x8 = float __attribute__((ext_vector_type(8)));

namespace {

constexpr int LDS_ROW_BYTES = 40;  // 32B data + 8B padding -> zero LDS bank conflicts, 8B aligned
constexpr int LDS_ROW_U32 = LDS_ROW_BYTES / 4;

__global__ void swizzle_w4_weights_kernel(
    const uint8_t* __restrict__ src_rm,
    uint8_t* __restrict__ dst_swiz,
    int N, int K) {
    int num_groups = K >> 6;
    int n_tile = blockIdx.y;
    int g = blockIdx.x;
    int tid = threadIdx.x;
    int row_local = tid >> 4;   // 0..15
    int col2 = (tid & 15) * 2;  // 0, 2, ..., 30

    int n_row = n_tile * 16 + row_local;
    size_t dst_off = ((static_cast<size_t>(n_tile) * num_groups + g) * 16 + row_local) * 32 + col2;
    if (n_row < N) {
        size_t src_off = static_cast<size_t>(n_row) * (K >> 1) + g * 32 + col2;
        *reinterpret_cast<uint16_t*>(dst_swiz + dst_off) =
            *reinterpret_cast<const uint16_t*>(src_rm + src_off);
    } else {
        *reinterpret_cast<uint16_t*>(dst_swiz + dst_off) = 0;
    }
}

template <int BM, int BN, int WM_WARPS, int WN_WARPS>
__global__ __launch_bounds__(WM_WARPS * WN_WARPS * 32)
void w4a4_convrot_gemm_kernel(
    const uint8_t* __restrict__ qa_rm,
    const __half* __restrict__ sa,
    const uint8_t* __restrict__ qw_swiz,
    const __half* __restrict__ sw,
    const __half* __restrict__ bias,
    const __half* __restrict__ residual,
    __half* __restrict__ y_out,
    int M, int N, int K) {
    constexpr int NUM_WARPS = WM_WARPS * WN_WARPS;
    constexpr int THREADS = NUM_WARPS * 32;
    constexpr int WARP_M = BM / WM_WARPS;
    constexpr int WARP_N = BN / WN_WARPS;
    constexpr int TM = WARP_M / 16;
    constexpr int TN = WARP_N / 16;
    constexpr int A_U4_ITERS = (BM * 2 + THREADS - 1) / THREADS;
    constexpr int B_U4_ITERS = (BN * 2 + THREADS - 1) / THREADS;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp_id / WN_WARPS;
    const int warp_n = warp_id % WN_WARPS;

    const int m0 = blockIdx.y * BM;
    const int n0 = blockIdx.x * BN;
    const int num_groups = K >> 6;
    const int half_k = K >> 1;

    __shared__ uint32_t lds_A[2][BM * LDS_ROW_U32];
    __shared__ uint32_t lds_B[2][BN * LDS_ROW_U32];
    __shared__ float lds_sa[2][BM];
    __shared__ float lds_sw[2][BN];

    f32x8 acc_f32[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < TN; ++j)
            acc_f32[i][j] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    auto prefetch_global = [&](int g, uint4 (&reg_a)[A_U4_ITERS], uint4 (&reg_b)[B_U4_ITERS],
                               float& reg_sa, float& reg_sw) {
        #pragma unroll
        for (int it = 0; it < A_U4_ITERS; ++it) {
            int idx = tid + it * THREADS;
            if (idx < BM * 2) {
                int r = idx >> 1;
                int h = idx & 1;
                int gm = m0 + r;
                reg_a[it] = (gm < M)
                    ? *reinterpret_cast<const uint4*>(qa_rm + static_cast<size_t>(gm) * half_k + g * 32 + h * 16)
                    : uint4{0, 0, 0, 0};
            }
        }
        #pragma unroll
        for (int it = 0; it < B_U4_ITERS; ++it) {
            int idx = tid + it * THREADS;
            if (idx < BN * 2) {
                int r = idx >> 1;
                int h = idx & 1;
                int n_tile = (n0 + r) >> 4;
                int r_in_tile = r & 15;
                if (n0 + r < N) {
                    size_t off = ((static_cast<size_t>(n_tile) * num_groups + g) * 16 + r_in_tile) * 32 + h * 16;
                    reg_b[it] = *reinterpret_cast<const uint4*>(qw_swiz + off);
                } else {
                    reg_b[it] = uint4{0, 0, 0, 0};
                }
            }
        }
        if (tid < BM) {
            int gm = m0 + tid;
            reg_sa = (gm < M) ? __half2float(sa[static_cast<size_t>(gm) * num_groups + g]) : 0.f;
        }
        if (tid < BN) {
            int gn = n0 + tid;
            reg_sw = (gn < N) ? __half2float(sw[static_cast<size_t>(gn) * num_groups + g]) : 0.f;
        }
    };

    auto store_lds = [&](int st, const uint4 (&reg_a)[A_U4_ITERS], const uint4 (&reg_b)[B_U4_ITERS],
                         float reg_sa, float reg_sw) {
        #pragma unroll
        for (int it = 0; it < A_U4_ITERS; ++it) {
            int idx = tid + it * THREADS;
            if (idx < BM * 2) {
                int r = idx >> 1;
                int h = idx & 1;
                *reinterpret_cast<uint4*>(&lds_A[st][r * LDS_ROW_U32 + h * 4]) = reg_a[it];
            }
        }
        #pragma unroll
        for (int it = 0; it < B_U4_ITERS; ++it) {
            int idx = tid + it * THREADS;
            if (idx < BN * 2) {
                int r = idx >> 1;
                int h = idx & 1;
                *reinterpret_cast<uint4*>(&lds_B[st][r * LDS_ROW_U32 + h * 4]) = reg_b[it];
            }
        }
        if (tid < BM) lds_sa[st][tid] = reg_sa;
        if (tid < BN) lds_sw[st][tid] = reg_sw;
    };

    uint4 pf_a[A_U4_ITERS];
    uint4 pf_b[B_U4_ITERS];
    float pf_sa = 0.f, pf_sw = 0.f;

    if (num_groups > 0) {
        prefetch_global(0, pf_a, pf_b, pf_sa, pf_sw);
        store_lds(0, pf_a, pf_b, pf_sa, pf_sw);
        __syncthreads();
    }

    const int lane_m16 = lane & 15;
    const int half_id = lane >> 4;
    const int wm_base = warp_m * WARP_M;
    const int wn_base = warp_n * WARP_N;

    for (int g = 0; g < num_groups; ++g) {
        int st = g & 1;
        // Issue next group's global loads into VGPRs BEFORE WMMA compute to overlap memory latency
        if (g + 1 < num_groups) {
            prefetch_global(g + 1, pf_a, pf_b, pf_sa, pf_sw);
        }

        i32x8 acc_i32[TM][TN];
        #pragma unroll
        for (int i = 0; i < TM; ++i)
            #pragma unroll
            for (int j = 0; j < TN; ++j)
                acc_i32[i][j] = {0, 0, 0, 0, 0, 0, 0, 0};

        #pragma unroll
        for (int k_sub = 0; k_sub < 4; ++k_sub) {
            i32x2 a_frag[TM];
            i32x2 b_frag[TN];
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                int r = wm_base + i * 16 + lane_m16;
                a_frag[i] = *reinterpret_cast<const i32x2*>(&lds_A[st][r * LDS_ROW_U32 + k_sub * 2]);
            }
            #pragma unroll
            for (int j = 0; j < TN; ++j) {
                int r = wn_base + j * 16 + lane_m16;
                b_frag[j] = *reinterpret_cast<const i32x2*>(&lds_B[st][r * LDS_ROW_U32 + k_sub * 2]);
            }
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                #pragma unroll
                for (int j = 0; j < TN; ++j) {
                    acc_i32[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(
                        true, a_frag[i], true, b_frag[j], acc_i32[i][j], false);
                }
            }
        }

        float sw_val[TN];
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            sw_val[j] = lds_sw[st][wn_base + j * 16 + lane_m16];
        }
        #pragma unroll
        for (int i = 0; i < TM; ++i) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                float sa_val = lds_sa[st][wm_base + i * 16 + half_id + r * 2];
                #pragma unroll
                for (int j = 0; j < TN; ++j) {
                    acc_f32[i][j][r] += static_cast<float>(acc_i32[i][j][r]) * (sa_val * sw_val[j]);
                }
            }
        }

        if (g + 1 < num_groups) {
            store_lds(st ^ 1, pf_a, pf_b, pf_sa, pf_sw);
            __syncthreads();
        }
    }

    #pragma unroll
    for (int j = 0; j < TN; ++j) {
        int gn = n0 + wn_base + j * 16 + lane_m16;
        if (gn >= N) continue;
        float b_val = (bias != nullptr) ? __half2float(bias[gn]) : 0.f;
        #pragma unroll
        for (int i = 0; i < TM; ++i) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                int gm = m0 + wm_base + i * 16 + half_id + r * 2;
                if (gm < M) {
                    size_t out_idx = static_cast<size_t>(gm) * N + gn;
                    float v = acc_f32[i][j][r] + b_val;
                    if (residual != nullptr) {
                        v += __half2float(residual[out_idx]);
                    }
                    y_out[out_idx] = __float2half(v);
                }
            }
        }
    }
}

// --- hipBLASLt FP16 GEMM Cache ---
struct LtPlanKey {
    int M, N, K;
    bool has_bias;
    bool operator==(const LtPlanKey& o) const {
        return M == o.M && N == o.N && K == o.K && has_bias == o.has_bias;
    }
};
struct LtPlanHash {
    size_t operator()(const LtPlanKey& k) const {
        return (static_cast<size_t>(k.M) * 73856093u) ^
               (static_cast<size_t>(k.N) * 19349663u) ^
               (static_cast<size_t>(k.K) * 83492791u) ^
               (k.has_bias ? 1u : 0u);
    }
};
struct LtPlan {
    hipblasLtMatmulAlgo_t algo;
    hipblasLtMatmulDesc_t op_desc;
    hipblasLtMatrixLayout_t lay_a, lay_b, lay_c;
    bool heuristic_ok = true;
};

struct LtState {
    hipblasLtHandle_t handle = nullptr;
    void* workspace = nullptr;
    size_t workspace_size = 32 * 1024 * 1024;
    std::unordered_map<LtPlanKey, LtPlan, LtPlanHash> cache;
    std::mutex mu;
};

static LtState g_lt;

void ensure_lt_init() {
    if (g_lt.handle == nullptr) {
        if (hipblasLtCreate(&g_lt.handle) != HIPBLAS_STATUS_SUCCESS) {
            fprintf(stderr, "hipblasLtCreate failed\n");
            std::exit(1);
        }
        if (hipMalloc(&g_lt.workspace, g_lt.workspace_size) != hipSuccess) {
            fprintf(stderr, "hipMalloc lt workspace failed\n");
            std::exit(1);
        }
    }
}

}  // namespace

extern "C" {

void halo_swizzle_w4_weights(
    const uint8_t* qweight_rm, uint8_t* qweight_swizzled, int N, int K, hipStream_t stream) {
    int n_tiles = (N + 15) / 16;
    int num_groups = K >> 6;
    hipLaunchKernelGGL(
        swizzle_w4_weights_kernel,
        dim3(num_groups, n_tiles), dim3(256), 0, stream,
        qweight_rm, qweight_swizzled, N, K);
}

void halo_w4a4_convrot_gemm_f16(
    const uint8_t* qa_rm, const __half* sa,
    const uint8_t* qw_swizzled, const __half* sw,
    const __half* bias, const __half* residual,
    __half* y_out, int M, int N, int K, hipStream_t stream) {
    if (M >= 128 && N >= 2048 && (N % 128) == 0) {
        constexpr int BM = 128, BN = 128;
        dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
        hipLaunchKernelGGL(
            (w4a4_convrot_gemm_kernel<BM, BN, 4, 2>),
            grid, dim3(256), 0, stream,
            qa_rm, sa, qw_swizzled, sw, bias, residual, y_out, M, N, K);
    } else if (N >= 2048 && (N % 128) == 0) {
        constexpr int BM = 64, BN = 128;
        dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
        hipLaunchKernelGGL(
            (w4a4_convrot_gemm_kernel<BM, BN, 2, 4>),
            grid, dim3(256), 0, stream,
            qa_rm, sa, qw_swizzled, sw, bias, residual, y_out, M, N, K);
    } else {
        constexpr int BM = 64, BN = 64;
        dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
        hipLaunchKernelGGL(
            (w4a4_convrot_gemm_kernel<BM, BN, 2, 2>),
            grid, dim3(128), 0, stream,
            qa_rm, sa, qw_swizzled, sw, bias, residual, y_out, M, N, K);
    }
}

void halo_fp16_gemm_init(void) {
    std::lock_guard<std::mutex> lock(g_lt.mu);
    ensure_lt_init();
}

void halo_fp16_gemm_shutdown(void) {
    std::lock_guard<std::mutex> lock(g_lt.mu);
    for (auto& kv : g_lt.cache) {
        if (kv.second.heuristic_ok) {
            hipblasLtMatrixLayoutDestroy(kv.second.lay_c);
            hipblasLtMatrixLayoutDestroy(kv.second.lay_b);
            hipblasLtMatrixLayoutDestroy(kv.second.lay_a);
            hipblasLtMatmulDescDestroy(kv.second.op_desc);
        }
    }
    g_lt.cache.clear();
    if (g_lt.workspace) {
        (void)hipFree(g_lt.workspace);
        g_lt.workspace = nullptr;
    }
    if (g_lt.handle) {
        hipblasLtDestroy(g_lt.handle);
        g_lt.handle = nullptr;
    }
}

__global__ void small_gemm_f16_bias_res_kernel(
    const __half* __restrict__ A,
    const __half* __restrict__ B_T,
    const __half* __restrict__ bias,
    const __half* __restrict__ residual,
    __half* __restrict__ C,
    int M, int N, int K) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    int m = blockIdx.y * blockDim.y + threadIdx.y;
    if (m >= M || n >= N) return;
    const __half* a_row = A + static_cast<size_t>(m) * K;
    const __half* b_row = B_T + static_cast<size_t>(n) * K;
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        acc += __half2float(a_row[k]) * __half2float(b_row[k]);
    }
    if (bias != nullptr) acc += __half2float(bias[n]);
    if (residual != nullptr) acc += __half2float(residual[static_cast<size_t>(m) * N + n]);
    C[static_cast<size_t>(m) * N + n] = __float2half(acc);
}

void halo_fp16_gemm_bias_res(
    const __half* A, const __half* B_T,
    const __half* bias, const __half* residual,
    __half* C, int M, int N, int K, hipStream_t stream) {
    if (M < 16 || N < 16 || K < 16 || (N & 7) != 0 || (K & 7) != 0) {
        dim3 blk = (N <= 8) ? dim3(8, 32) : dim3(16, 16);
        dim3 grd((N + blk.x - 1) / blk.x, (M + blk.y - 1) / blk.y);
        hipLaunchKernelGGL(small_gemm_f16_bias_res_kernel, grd, blk, 0, stream,
                           A, B_T, bias, residual, C, M, N, K);
        return;
    }

    std::lock_guard<std::mutex> lock(g_lt.mu);
    ensure_lt_init();

    LtPlanKey key{M, N, K, bias != nullptr};
    auto it = g_lt.cache.find(key);
    if (it == g_lt.cache.end()) {
        LtPlan plan{};
        hipblasLtMatmulDescCreate(&plan.op_desc, HIPBLAS_COMPUTE_32F, HIP_R_32F);
        hipblasOperation_t op_a = HIPBLAS_OP_T;
        hipblasOperation_t op_b = HIPBLAS_OP_N;
        hipblasLtMatmulDescSetAttribute(plan.op_desc, HIPBLASLT_MATMUL_DESC_TRANSA, &op_a, sizeof(op_a));
        hipblasLtMatmulDescSetAttribute(plan.op_desc, HIPBLASLT_MATMUL_DESC_TRANSB, &op_b, sizeof(op_b));
        if (bias != nullptr) {
            hipblasLtEpilogue_t ep = HIPBLASLT_EPILOGUE_BIAS;
            hipDataType bias_dt = HIP_R_16F;
            hipblasLtMatmulDescSetAttribute(plan.op_desc, HIPBLASLT_MATMUL_DESC_EPILOGUE, &ep, sizeof(ep));
            hipblasLtMatmulDescSetAttribute(plan.op_desc, HIPBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bias_dt, sizeof(bias_dt));
            hipblasLtMatmulDescSetAttribute(plan.op_desc, HIPBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias));
        }
        hipblasLtMatrixLayoutCreate(&plan.lay_a, HIP_R_16F, K, N, K);
        hipblasLtMatrixLayoutCreate(&plan.lay_b, HIP_R_16F, K, M, K);
        hipblasLtMatrixLayoutCreate(&plan.lay_c, HIP_R_16F, N, M, N);

        hipblasLtMatmulPreference_t pref;
        hipblasLtMatmulPreferenceCreate(&pref);
        hipblasLtMatmulPreferenceSetAttribute(
            pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &g_lt.workspace_size, sizeof(g_lt.workspace_size));
        hipblasLtMatmulHeuristicResult_t heur;
        int returned = 0;
        hipblasLtMatmulAlgoGetHeuristic(
            g_lt.handle, plan.op_desc, plan.lay_a, plan.lay_b, plan.lay_c, plan.lay_c, pref, 1, &heur, &returned);
        hipblasLtMatmulPreferenceDestroy(pref);
        if (returned <= 0) {
            hipblasLtMatrixLayoutDestroy(plan.lay_c);
            hipblasLtMatrixLayoutDestroy(plan.lay_b);
            hipblasLtMatrixLayoutDestroy(plan.lay_a);
            hipblasLtMatmulDescDestroy(plan.op_desc);
            plan.heuristic_ok = false;
        } else {
            plan.heuristic_ok = true;
            plan.algo = heur.algo;
        }
        it = g_lt.cache.emplace(key, plan).first;
    }

    LtPlan& plan = it->second;
    if (!plan.heuristic_ok) {
        dim3 blk = (N <= 8) ? dim3(8, 32) : dim3(16, 16);
        dim3 grd((N + blk.x - 1) / blk.x, (M + blk.y - 1) / blk.y);
        hipLaunchKernelGGL(small_gemm_f16_bias_res_kernel, grd, blk, 0, stream,
                           A, B_T, bias, residual, C, M, N, K);
        return;
    }
    if (bias != nullptr) {
        hipblasLtMatmulDescSetAttribute(plan.op_desc, HIPBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias));
    }

    float alpha = 1.0f;
    float beta = (residual != nullptr) ? 1.0f : 0.0f;
    const __half* c_in = (residual != nullptr) ? residual : C;

    hipblasLtMatmul(
        g_lt.handle, plan.op_desc, &alpha, B_T, plan.lay_a, A, plan.lay_b, &beta,
        c_in, plan.lay_c, C, plan.lay_c, &plan.algo, g_lt.workspace, g_lt.workspace_size, stream);
}

}  // extern "C"
