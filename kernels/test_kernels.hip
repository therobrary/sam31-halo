#include "halo_sam.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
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

static int unpack_lo(uint8_t b) {
    int v = b & 0xF;
    return (v >= 8) ? (v - 16) : v;
}
static int unpack_hi(uint8_t b) {
    int v = (b >> 4) & 0xF;
    return (v >= 8) ? (v - 16) : v;
}

static float bench_hip(void (*launch)(void*), void* ctx, int warmup = 5, int iters = 20) {
    hipEvent_t e0, e1;
    HIP_CHECK(hipEventCreate(&e0));
    HIP_CHECK(hipEventCreate(&e1));
    for (int i = 0; i < warmup; ++i) launch(ctx);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipEventRecord(e0));
    for (int i = 0; i < iters; ++i) launch(ctx);
    HIP_CHECK(hipEventRecord(e1));
    HIP_CHECK(hipEventSynchronize(e1));
    float ms = 0.f;
    HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
    HIP_CHECK(hipEventDestroy(e0));
    HIP_CHECK(hipEventDestroy(e1));
    return ms / iters;
}

static void test_fused_hadamard_q4() {
    std::srand(123);
    const int M = 5184;
    for (int K : {1024, 4736}) {
        int ng = K / 64;
        std::vector<__half> h_x(static_cast<size_t>(M) * K);
        std::vector<__half> h_g(K), h_b(K);
        for (size_t i = 0; i < h_x.size(); ++i)
            h_x[i] = __float2half(((std::rand() % 400) - 200) * 0.01f);
        for (int i = 0; i < K; ++i) {
            h_g[i] = __float2half(0.8f + (i % 7) * 0.05f);
            h_b[i] = __float2half(((i % 11) - 5) * 0.02f);
        }

        __half *d_x, *d_g, *d_b, *d_s;
        uint8_t* d_q;
        HIP_CHECK(hipMalloc(&d_x, h_x.size() * sizeof(__half)));
        HIP_CHECK(hipMalloc(&d_g, K * sizeof(__half)));
        HIP_CHECK(hipMalloc(&d_b, K * sizeof(__half)));
        HIP_CHECK(hipMalloc(&d_q, static_cast<size_t>(M) * (K / 2)));
        HIP_CHECK(hipMalloc(&d_s, static_cast<size_t>(M) * ng * sizeof(__half)));
        HIP_CHECK(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__half), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_g, h_g.data(), K * sizeof(__half), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_b, h_b.data(), K * sizeof(__half), hipMemcpyHostToDevice));

        // 1. Parity check on fused_layernorm_wht64_q4 (first 4 rows)
        halo_fused_layernorm_wht64_q4(d_x, d_g, d_b, d_q, d_s, M, K, 1e-6f, 0);
        HIP_CHECK(hipDeviceSynchronize());

        std::vector<uint8_t> got_q(4 * (K / 2));
        std::vector<__half> got_s(4 * ng);
        HIP_CHECK(hipMemcpy(got_q.data(), d_q, got_q.size(), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(got_s.data(), d_s, got_s.size() * sizeof(__half), hipMemcpyDeviceToHost));

        float max_deq_err = 0.f;
        for (int r = 0; r < 4; ++r) {
            double sum = 0.0, sum_sq = 0.0;
            for (int c = 0; c < K; ++c) {
                float v = __half2float(h_x[r * K + c]);
                sum += v;
                sum_sq += v * v;
            }
            double mean = sum / K;
            double inv_std = 1.0 / std::sqrt(std::max(0.0, sum_sq / K - mean * mean) + 1e-6);
            std::vector<float> norm(K);
            for (int c = 0; c < K; ++c) {
                float v = __half2float(h_x[r * K + c]);
                norm[c] = static_cast<float>((v - mean) * inv_std) * __half2float(h_g[c]) + __half2float(h_b[c]);
            }
            for (int g = 0; g < ng; ++g) {
                std::vector<float> rot(64, 0.f);
                float amax = 0.f;
                for (int i = 0; i < 64; ++i) {
                    double acc = 0.0;
                    for (int j = 0; j < 64; ++j) {
                        int par = __builtin_popcount(static_cast<unsigned>(i & j)) & 1;
                        acc += (par ? -1.0 : 1.0) * norm[g * 64 + j];
                    }
                    rot[i] = static_cast<float>(acc * 0.125);
                    amax = std::max(amax, std::fabs(rot[i]));
                }
                float ref_sc = __half2float(__float2half(std::max(amax, 1e-8f) / 7.0f));
                float got_sc = __half2float(got_s[r * ng + g]);
                max_deq_err = std::max(max_deq_err, std::fabs(got_sc - ref_sc));
                for (int p = 0; p < 32; ++p) {
                    uint8_t b = got_q[r * (K / 2) + g * 32 + p];
                    int q0 = unpack_lo(b), q1 = unpack_hi(b);
                    int r0 = std::max(-8, std::min(7, static_cast<int>(std::lrintf(rot[2 * p] / (std::max(amax, 1e-8f) / 7.0f)))));
                    int r1 = std::max(-8, std::min(7, static_cast<int>(std::lrintf(rot[2 * p + 1] / (std::max(amax, 1e-8f) / 7.0f)))));
                    max_deq_err = std::max(max_deq_err, std::fabs(q0 * got_sc - r0 * ref_sc));
                    max_deq_err = std::max(max_deq_err, std::fabs(q1 * got_sc - r1 * ref_sc));
                }
            }
        }

        // 2. Parity check on fused_gelu_wht64_q4 (first 4 rows)
        halo_fused_gelu_wht64_q4(d_x, d_q, d_s, M, K, 0);
        HIP_CHECK(hipDeviceSynchronize());
        HIP_CHECK(hipMemcpy(got_q.data(), d_q, got_q.size(), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(got_s.data(), d_s, got_s.size() * sizeof(__half), hipMemcpyDeviceToHost));

        float max_gelu_err = 0.f;
        for (int r = 0; r < 4; ++r) {
            for (int g = 0; g < ng; ++g) {
                std::vector<float> act(64), rot(64, 0.f);
                for (int j = 0; j < 64; ++j) {
                    float v = __half2float(h_x[r * K + g * 64 + j]);
                    act[j] = 0.5f * v * (1.0f + std::erff(v * 0.7071067811865475f));
                }
                float amax = 0.f;
                for (int i = 0; i < 64; ++i) {
                    double acc = 0.0;
                    for (int j = 0; j < 64; ++j) {
                        int par = __builtin_popcount(static_cast<unsigned>(i & j)) & 1;
                        acc += (par ? -1.0 : 1.0) * act[j];
                    }
                    rot[i] = static_cast<float>(acc * 0.125);
                    amax = std::max(amax, std::fabs(rot[i]));
                }
                float ref_sc = __half2float(__float2half(std::max(amax, 1e-8f) / 7.0f));
                float got_sc = __half2float(got_s[r * ng + g]);
                for (int p = 0; p < 32; ++p) {
                    uint8_t b = got_q[r * (K / 2) + g * 32 + p];
                    int q0 = unpack_lo(b), q1 = unpack_hi(b);
                    int r0 = std::max(-8, std::min(7, static_cast<int>(std::lrintf(rot[2 * p] / (std::max(amax, 1e-8f) / 7.0f)))));
                    int r1 = std::max(-8, std::min(7, static_cast<int>(std::lrintf(rot[2 * p + 1] / (std::max(amax, 1e-8f) / 7.0f)))));
                    max_gelu_err = std::max(max_gelu_err, std::fabs(q0 * got_sc - r0 * ref_sc));
                    max_gelu_err = std::max(max_gelu_err, std::fabs(q1 * got_sc - r1 * ref_sc));
                }
            }
        }

        // Microbenchmark
        struct Ctx { const __half *x, *g, *b; uint8_t* q; __half* s; int M, K; } ctx{d_x, d_g, d_b, d_q, d_s, M, K};
        float ln_ms = bench_hip([](void* p) {
            auto* c = static_cast<Ctx*>(p);
            halo_fused_layernorm_wht64_q4(c->x, c->g, c->b, c->q, c->s, c->M, c->K, 1e-6f, 0);
        }, &ctx);
        float gelu_ms = bench_hip([](void* p) {
            auto* c = static_cast<Ctx*>(p);
            halo_fused_gelu_wht64_q4(c->x, c->q, c->s, c->M, c->K, 0);
        }, &ctx);
        float wht_ms = bench_hip([](void* p) {
            auto* c = static_cast<Ctx*>(p);
            halo_fused_wht64_q4(c->x, c->q, c->s, c->M, c->K, 0);
        }, &ctx);

        printf("fused_hadamard_q4 (M=%d, K=%d): ln_max_err=%.6e gelu_max_err=%.6e | ln=%.4f ms, gelu=%.4f ms, wht=%.4f ms\n",
               M, K, max_deq_err, max_gelu_err, ln_ms, gelu_ms, wht_ms);
        if (max_deq_err > 1e-3f || max_gelu_err > 1e-3f) {
            fprintf(stderr, "Fused Hadamard Q4 parity FAILED!\n");
            std::exit(1);
        }

        HIP_CHECK(hipFree(d_x));
        HIP_CHECK(hipFree(d_g));
        HIP_CHECK(hipFree(d_b));
        HIP_CHECK(hipFree(d_q));
        HIP_CHECK(hipFree(d_s));
    }
}

static void test_w4a4_iu4_gemm() {
    std::srand(456);
    halo_fp16_gemm_init();

    // 1. Parity test on M=128, N=256, K=256 (with bias + residual)
    {
        const int M = 128, N = 256, K = 256, G = K / 64;
        std::vector<int> h_qa(M * K), h_qw(N * K);
        std::vector<uint8_t> h_qa_pk(M * (K / 2)), h_qw_pk(N * (K / 2));
        std::vector<__half> h_sa(M * G), h_sw(N * G), h_bias(N), h_res(M * N);
        for (int i = 0; i < M * K; ++i) h_qa[i] = (std::rand() % 16) - 8;
        for (int i = 0; i < N * K; ++i) h_qw[i] = (std::rand() % 16) - 8;
        for (int i = 0; i < M * (K / 2); ++i)
            h_qa_pk[i] = static_cast<uint8_t>((h_qa[2 * i] & 0xF) | ((h_qa[2 * i + 1] & 0xF) << 4));
        for (int i = 0; i < N * (K / 2); ++i)
            h_qw_pk[i] = static_cast<uint8_t>((h_qw[2 * i] & 0xF) | ((h_qw[2 * i + 1] & 0xF) << 4));
        for (int i = 0; i < M * G; ++i) h_sa[i] = __float2half(0.02f + (i % 9) * 0.005f);
        for (int i = 0; i < N * G; ++i) h_sw[i] = __float2half(0.02f + (i % 7) * 0.004f);
        for (int i = 0; i < N; ++i) h_bias[i] = __float2half(((i % 13) - 6) * 0.03f);
        for (int i = 0; i < M * N; ++i) h_res[i] = __float2half(((i % 17) - 8) * 0.02f);

        uint8_t *d_qa, *d_qw_rm, *d_qw_sw;
        __half *d_sa, *d_sw, *d_bias, *d_res, *d_y;
        HIP_CHECK(hipMalloc(&d_qa, h_qa_pk.size()));
        HIP_CHECK(hipMalloc(&d_qw_rm, h_qw_pk.size()));
        HIP_CHECK(hipMalloc(&d_qw_sw, h_qw_pk.size()));
        HIP_CHECK(hipMalloc(&d_sa, h_sa.size() * sizeof(__half)));
        HIP_CHECK(hipMalloc(&d_sw, h_sw.size() * sizeof(__half)));
        HIP_CHECK(hipMalloc(&d_bias, h_bias.size() * sizeof(__half)));
        HIP_CHECK(hipMalloc(&d_res, h_res.size() * sizeof(__half)));
        HIP_CHECK(hipMalloc(&d_y, static_cast<size_t>(M) * N * sizeof(__half)));

        HIP_CHECK(hipMemcpy(d_qa, h_qa_pk.data(), h_qa_pk.size(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_qw_rm, h_qw_pk.data(), h_qw_pk.size(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_sa, h_sa.data(), h_sa.size() * sizeof(__half), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_sw, h_sw.data(), h_sw.size() * sizeof(__half), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_bias, h_bias.data(), h_bias.size() * sizeof(__half), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_res, h_res.data(), h_res.size() * sizeof(__half), hipMemcpyHostToDevice));

        halo_swizzle_w4_weights(d_qw_rm, d_qw_sw, N, K, 0);
        halo_w4a4_convrot_gemm_f16(d_qa, d_sa, d_qw_sw, d_sw, d_bias, d_res, d_y, M, N, K, 0);
        HIP_CHECK(hipDeviceSynchronize());

        std::vector<__half> got_y(M * N);
        HIP_CHECK(hipMemcpy(got_y.data(), d_y, got_y.size() * sizeof(__half), hipMemcpyDeviceToHost));

        double dot = 0.0, na = 0.0, nb = 0.0;
        float max_err = 0.f;
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                float ref = __half2float(h_bias[n]) + __half2float(h_res[m * N + n]);
                for (int g = 0; g < G; ++g) {
                    int acc = 0;
                    for (int k = 0; k < 64; ++k) {
                        acc += h_qa[m * K + g * 64 + k] * h_qw[n * K + g * 64 + k];
                    }
                    ref += static_cast<float>(acc) * (__half2float(h_sa[m * G + g]) * __half2float(h_sw[n * G + g]));
                }
                float ref_h = __half2float(__float2half(ref));
                float g_h = __half2float(got_y[m * N + n]);
                max_err = std::max(max_err, std::fabs(g_h - ref_h));
                dot += static_cast<double>(g_h) * ref_h;
                na += static_cast<double>(g_h) * g_h;
                nb += static_cast<double>(ref_h) * ref_h;
            }
        }
        double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb));
        printf("w4a4_iu4_gemm parity (M=%d,N=%d,K=%d): max_abs_err=%.6e, cos_sim=%.8f\n",
               M, N, K, max_err, cos_sim);
        if (max_err > 2e-2f || cos_sim < 0.99999) {
            fprintf(stderr, "w4a4_iu4_gemm parity FAILED!\n");
            std::exit(1);
        }
        HIP_CHECK(hipFree(d_qa));
        HIP_CHECK(hipFree(d_qw_rm));
        HIP_CHECK(hipFree(d_qw_sw));
        HIP_CHECK(hipFree(d_sa));
        HIP_CHECK(hipFree(d_sw));
        HIP_CHECK(hipFree(d_bias));
        HIP_CHECK(hipFree(d_res));
        HIP_CHECK(hipFree(d_y));
    }

    // 2. Benchmark all 4 ViT-H/14 shapes at M=5184 vs hipBLASLt FP16
    struct Shape { const char* name; int M, N, K; };
    Shape shapes[] = {
        {"qkv",  5184, 3072, 1024},
        {"proj", 5184, 1024, 1024},
        {"fc1",  5184, 4736, 1024},
        {"fc2",  5184, 1024, 4736},
    };
    for (const auto& s : shapes) {
        int M = s.M, N = s.N, K = s.K, G = K / 64;
        uint8_t *d_qa, *d_qw;
        __half *d_sa, *d_sw, *d_bias, *d_y, *d_A16, *d_B16;
        HIP_CHECK(hipMalloc(&d_qa, static_cast<size_t>(M) * (K / 2)));
        HIP_CHECK(hipMalloc(&d_qw, static_cast<size_t>(N) * (K / 2)));
        HIP_CHECK(hipMalloc(&d_sa, static_cast<size_t>(M) * G * sizeof(__half)));
        HIP_CHECK(hipMalloc(&d_sw, static_cast<size_t>(N) * G * sizeof(__half)));
        HIP_CHECK(hipMalloc(&d_bias, N * sizeof(__half)));
        HIP_CHECK(hipMalloc(&d_y, static_cast<size_t>(M) * N * sizeof(__half)));
        HIP_CHECK(hipMalloc(&d_A16, static_cast<size_t>(M) * K * sizeof(__half)));
        HIP_CHECK(hipMalloc(&d_B16, static_cast<size_t>(N) * K * sizeof(__half)));
        HIP_CHECK(hipMemset(d_qa, 0x11, static_cast<size_t>(M) * (K / 2)));
        HIP_CHECK(hipMemset(d_qw, 0x22, static_cast<size_t>(N) * (K / 2)));
        HIP_CHECK(hipMemset(d_sa, 0x3C, static_cast<size_t>(M) * G * sizeof(__half)));
        HIP_CHECK(hipMemset(d_sw, 0x3C, static_cast<size_t>(N) * G * sizeof(__half)));
        HIP_CHECK(hipMemset(d_bias, 0, N * sizeof(__half)));
        HIP_CHECK(hipMemset(d_A16, 0x3C, static_cast<size_t>(M) * K * sizeof(__half)));
        HIP_CHECK(hipMemset(d_B16, 0x3C, static_cast<size_t>(N) * K * sizeof(__half)));

        struct Ctx {
            const uint8_t *qa, *qw;
            const __half *sa, *sw, *bias, *A16, *B16;
            __half* y;
            int M, N, K;
        } ctx{d_qa, d_qw, d_sa, d_sw, d_bias, d_A16, d_B16, d_y, M, N, K};

        float w4_ms = bench_hip([](void* p) {
            auto* c = static_cast<Ctx*>(p);
            halo_w4a4_convrot_gemm_f16(c->qa, c->sa, c->qw, c->sw, c->bias, nullptr, c->y, c->M, c->N, c->K, 0);
        }, &ctx);
        float fp16_ms = bench_hip([](void* p) {
            auto* c = static_cast<Ctx*>(p);
            halo_fp16_gemm_bias_res(c->A16, c->B16, c->bias, nullptr, c->y, c->M, c->N, c->K, 0);
        }, &ctx);

        double ops = 2.0 * M * N * K;
        double w4_tops = (ops / (w4_ms * 1e-3)) / 1e12;
        double fp16_tflops = (ops / (fp16_ms * 1e-3)) / 1e12;
        printf("Shape %-4s [%d x %d x %d]: W4A4=%.4f ms (%.2f TOPS) | hipBLASLt_FP16=%.4f ms (%.2f TFLOPS) | speedup=%.2fx\n",
               s.name, M, N, K, w4_ms, w4_tops, fp16_ms, fp16_tflops, fp16_ms / w4_ms);

        HIP_CHECK(hipFree(d_qa));
        HIP_CHECK(hipFree(d_qw));
        HIP_CHECK(hipFree(d_sa));
        HIP_CHECK(hipFree(d_sw));
        HIP_CHECK(hipFree(d_bias));
        HIP_CHECK(hipFree(d_y));
        HIP_CHECK(hipFree(d_A16));
        HIP_CHECK(hipFree(d_B16));
    }

    halo_fp16_gemm_shutdown();
}

static void test_rope_flash_attn() {
    std::srand(789);
    const int H = 72, W = 72, HW = H * W;
    const int HEADS = 16, D = 64, E = HEADS * D;  // 1024

    std::vector<__half> h_qkv(static_cast<size_t>(HW) * 3 * E);
    for (size_t i = 0; i < h_qkv.size(); ++i) {
        h_qkv[i] = __float2half(((std::rand() % 200) - 100) * 0.01f);
    }

    __half *d_qkv, *d_out;
    HIP_CHECK(hipMalloc(&d_qkv, h_qkv.size() * sizeof(__half)));
    HIP_CHECK(hipMalloc(&d_out, static_cast<size_t>(HW) * E * sizeof(__half)));
    HIP_CHECK(hipMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(__half), hipMemcpyHostToDevice));

    for (int win_sz : {24, 0}) {
        int seq_len = (win_sz > 0) ? (win_sz * win_sz) : HW;
        std::vector<float> h_freqs(static_cast<size_t>(seq_len) * 32 * 2);
        for (int t = 0; t < seq_len; ++t) {
            for (int p = 0; p < 32; ++p) {
                float ang = (t * 0.013f) + (p * 0.17f);
                h_freqs[(t * 32 + p) * 2 + 0] = std::cos(ang);
                h_freqs[(t * 32 + p) * 2 + 1] = std::sin(ang);
            }
        }
        float* d_freqs;
        HIP_CHECK(hipMalloc(&d_freqs, h_freqs.size() * sizeof(float)));
        HIP_CHECK(hipMemcpy(d_freqs, h_freqs.data(), h_freqs.size() * sizeof(float), hipMemcpyHostToDevice));

        halo_rope_flash_attn_f16(d_qkv, d_freqs, d_out, H, W, HEADS, D, win_sz, 0);
        HIP_CHECK(hipDeviceSynchronize());

        std::vector<__half> got_out(static_cast<size_t>(HW) * E);
        HIP_CHECK(hipMemcpy(got_out.data(), d_out, got_out.size() * sizeof(__half), hipMemcpyDeviceToHost));

        // CPU parity check on 16 sampled queries across heads/windows
        float max_err = 0.f;
        double dot = 0.0, na = 0.0, nb = 0.0;
        int n_win_x = (win_sz > 0) ? (W / win_sz) : 1;
        for (int head : {0, 7, 15}) {
            for (int win_idx : {0, (win_sz > 0 ? 4 : 0), (win_sz > 0 ? 8 : 0)}) {
                if (win_sz == 0 && win_idx > 0) continue;
                int wy = (win_sz > 0) ? (win_idx / n_win_x) : 0;
                int wx = (win_sz > 0) ? (win_idx % n_win_x) : 0;
                for (int q_local : {0, 17, 63, seq_len - 1}) {
                    int q_tok = (win_sz > 0)
                        ? ((wy * win_sz + q_local / win_sz) * W + (wx * win_sz + q_local % win_sz))
                        : q_local;
                    std::vector<float> q_rot(D);
                    for (int p = 0; p < 32; ++p) {
                        float q0 = __half2float(h_qkv[q_tok * 3 * E + head * D + 2 * p]);
                        float q1 = __half2float(h_qkv[q_tok * 3 * E + head * D + 2 * p + 1]);
                        float cr = h_freqs[(q_local * 32 + p) * 2 + 0];
                        float ci = h_freqs[(q_local * 32 + p) * 2 + 1];
                        q_rot[2 * p] = q0 * cr - q1 * ci;
                        q_rot[2 * p + 1] = q0 * ci + q1 * cr;
                    }
                    std::vector<float> logits(seq_len);
                    float max_l = -1e30f;
                    for (int k_local = 0; k_local < seq_len; ++k_local) {
                        int k_tok = (win_sz > 0)
                            ? ((wy * win_sz + k_local / win_sz) * W + (wx * win_sz + k_local % win_sz))
                            : k_local;
                        float s = 0.f;
                        for (int p = 0; p < 32; ++p) {
                            float k0 = __half2float(h_qkv[k_tok * 3 * E + E + head * D + 2 * p]);
                            float k1 = __half2float(h_qkv[k_tok * 3 * E + E + head * D + 2 * p + 1]);
                            float cr = h_freqs[(k_local * 32 + p) * 2 + 0];
                            float ci = h_freqs[(k_local * 32 + p) * 2 + 1];
                            float kr0 = k0 * cr - k1 * ci;
                            float kr1 = k0 * ci + k1 * cr;
                            s += q_rot[2 * p] * kr0 + q_rot[2 * p + 1] * kr1;
                        }
                        logits[k_local] = s * 0.125f;
                        max_l = std::max(max_l, logits[k_local]);
                    }
                    double sum_e = 0.0;
                    for (int k_local = 0; k_local < seq_len; ++k_local) {
                        logits[k_local] = std::exp(logits[k_local] - max_l);
                        sum_e += logits[k_local];
                    }
                    std::vector<double> acc(D, 0.0);
                    for (int k_local = 0; k_local < seq_len; ++k_local) {
                        int k_tok = (win_sz > 0)
                            ? ((wy * win_sz + k_local / win_sz) * W + (wx * win_sz + k_local % win_sz))
                            : k_local;
                        double w_p = logits[k_local] / sum_e;
                        for (int d = 0; d < D; ++d) {
                            acc[d] += w_p * __half2float(h_qkv[k_tok * 3 * E + 2 * E + head * D + d]);
                        }
                    }
                    for (int d = 0; d < D; ++d) {
                        float ref = static_cast<float>(acc[d]);
                        float got = __half2float(got_out[q_tok * E + head * D + d]);
                        max_err = std::max(max_err, std::fabs(got - ref));
                        dot += static_cast<double>(got) * ref;
                        na += static_cast<double>(got) * got;
                        nb += static_cast<double>(ref) * ref;
                    }
                }
            }
        }
        double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb));

        struct AttnCtx { const __half* qkv; const float* freqs; __half* out; int H, W, HEADS, D, win_sz; }
            actx{d_qkv, d_freqs, d_out, H, W, HEADS, D, win_sz};
        float ms = bench_hip([](void* p) {
            auto* c = static_cast<AttnCtx*>(p);
            halo_rope_flash_attn_f16(c->qkv, c->freqs, c->out, c->H, c->W, c->HEADS, c->D, c->win_sz, 0);
        }, &actx);

        printf("rope_flash_attn (win=%d, seq=%d): max_err=%.6e, cos_sim=%.8f | %.4f ms\n",
               win_sz, seq_len, max_err, cos_sim, ms);
        if (max_err > 5e-3f || cos_sim < 0.9999) {
            fprintf(stderr, "rope_flash_attn parity FAILED!\n");
            std::exit(1);
        }
        HIP_CHECK(hipFree(d_freqs));
    }

    HIP_CHECK(hipFree(d_qkv));
    HIP_CHECK(hipFree(d_out));
}

static void test_fused_vit_phase4b() {
    std::srand(321);
    const int M = 5184, K = 1024, N = 4736;
    const int G_in = K / 64, G_out = N / 64;

    std::vector<uint8_t> h_qa(static_cast<size_t>(M) * (K / 2)), h_qw(static_cast<size_t>(N) * (K / 2));
    std::vector<__half> h_sa(static_cast<size_t>(M) * G_in), h_sw(static_cast<size_t>(N) * G_in), h_bias(N);
    for (size_t i = 0; i < h_qa.size(); ++i) h_qa[i] = static_cast<uint8_t>(std::rand() & 0xFF);
    for (size_t i = 0; i < h_qw.size(); ++i) h_qw[i] = static_cast<uint8_t>(std::rand() & 0xFF);
    for (size_t i = 0; i < h_sa.size(); ++i) h_sa[i] = __float2half(0.02f + (std::rand() % 10) * 0.005f);
    for (size_t i = 0; i < h_sw.size(); ++i) h_sw[i] = __float2half(0.02f + (std::rand() % 10) * 0.005f);
    for (int i = 0; i < N; ++i) h_bias[i] = __float2half(((std::rand() % 40) - 20) * 0.01f);

    uint8_t *d_qa, *d_qw_rm, *d_qw_sw, *d_q_ref, *d_q_fused;
    __half *d_sa, *d_sw, *d_bias, *d_fc1_tmp, *d_s_ref, *d_s_fused;
    HIP_CHECK(hipMalloc(&d_qa, h_qa.size()));
    HIP_CHECK(hipMalloc(&d_qw_rm, h_qw.size()));
    HIP_CHECK(hipMalloc(&d_qw_sw, h_qw.size()));
    HIP_CHECK(hipMalloc(&d_sa, h_sa.size() * sizeof(__half)));
    HIP_CHECK(hipMalloc(&d_sw, h_sw.size() * sizeof(__half)));
    HIP_CHECK(hipMalloc(&d_bias, N * sizeof(__half)));
    HIP_CHECK(hipMalloc(&d_fc1_tmp, static_cast<size_t>(M) * N * sizeof(__half)));
    HIP_CHECK(hipMalloc(&d_q_ref, static_cast<size_t>(M) * (N / 2)));
    HIP_CHECK(hipMalloc(&d_s_ref, static_cast<size_t>(M) * G_out * sizeof(__half)));
    HIP_CHECK(hipMalloc(&d_q_fused, static_cast<size_t>(M) * (N / 2)));
    HIP_CHECK(hipMalloc(&d_s_fused, static_cast<size_t>(M) * G_out * sizeof(__half)));

    HIP_CHECK(hipMemcpy(d_qa, h_qa.data(), h_qa.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_qw_rm, h_qw.data(), h_qw.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_sa, h_sa.data(), h_sa.size() * sizeof(__half), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_sw, h_sw.data(), h_sw.size() * sizeof(__half), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_bias, h_bias.data(), N * sizeof(__half), hipMemcpyHostToDevice));
    halo_swizzle_w4_weights(d_qw_rm, d_qw_sw, N, K, 0);

    halo_w4a4_convrot_gemm_f16(d_qa, d_sa, d_qw_sw, d_sw, d_bias, nullptr, d_fc1_tmp, M, N, K, 0);
    halo_fused_gelu_wht64_q4(d_fc1_tmp, d_q_ref, d_s_ref, M, N, 0);
    halo_w4a4_convrot_gemm_gelu_wht64_q4(d_qa, d_sa, d_qw_sw, d_sw, d_bias, d_q_fused, d_s_fused, M, N, K, 0);
    HIP_CHECK(hipDeviceSynchronize());

    const int ROWS = M;
    std::vector<uint8_t> qr(static_cast<size_t>(ROWS) * (N / 2)), qf(static_cast<size_t>(ROWS) * (N / 2));
    std::vector<__half> sr(static_cast<size_t>(ROWS) * G_out), sf(static_cast<size_t>(ROWS) * G_out);
    HIP_CHECK(hipMemcpy(qr.data(), d_q_ref, qr.size(), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(qf.data(), d_q_fused, qf.size(), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(sr.data(), d_s_ref, sr.size() * sizeof(__half), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(sf.data(), d_s_fused, sf.size() * sizeof(__half), hipMemcpyDeviceToHost));

    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int r = 0; r < ROWS; ++r) {
        for (int g = 0; g < G_out; ++g) {
            float sc_r = __half2float(sr[static_cast<size_t>(r) * G_out + g]);
            float sc_f = __half2float(sf[static_cast<size_t>(r) * G_out + g]);
            for (int p = 0; p < 32; ++p) {
                uint8_t br = qr[static_cast<size_t>(r) * (N / 2) + g * 32 + p];
                uint8_t bf = qf[static_cast<size_t>(r) * (N / 2) + g * 32 + p];
                float r0 = unpack_lo(br) * sc_r, f0 = unpack_lo(bf) * sc_f;
                float r1 = unpack_hi(br) * sc_r, f1 = unpack_hi(bf) * sc_f;
                dot += r0 * f0 + r1 * f1;
                na += r0 * r0 + r1 * r1;
                nb += f0 * f0 + f1 * f1;
            }
        }
    }
    double fc1_cos = dot / (std::sqrt(na) * std::sqrt(nb));

    struct Fc1Ctx { const uint8_t *qa, *qw; const __half *sa, *sw, *bias; uint8_t* q_out; __half *s_out, *tmp; int M, N, K; }
        fctx{d_qa, d_qw_sw, d_sa, d_sw, d_bias, d_q_fused, d_s_fused, d_fc1_tmp, M, N, K};
    float ms_unfused = bench_hip([](void* p) {
        auto* c = static_cast<Fc1Ctx*>(p);
        halo_w4a4_convrot_gemm_f16(c->qa, c->sa, c->qw, c->sw, c->bias, nullptr, c->tmp, c->M, c->N, c->K, 0);
        halo_fused_gelu_wht64_q4(c->tmp, c->q_out, c->s_out, c->M, c->N, 0);
    }, &fctx);
    float ms_fused = bench_hip([](void* p) {
        auto* c = static_cast<Fc1Ctx*>(p);
        halo_w4a4_convrot_gemm_gelu_wht64_q4(c->qa, c->sa, c->qw, c->sw, c->bias, c->q_out, c->s_out, c->M, c->N, c->K, 0);
    }, &fctx);
    printf("fc1+gelu+wht64+q4 fused (all %d rows): cos_sim=%.8f | unfused=%.4f ms vs fused=%.4f ms (%.2fx)\n",
           ROWS, fc1_cos, ms_unfused, ms_fused, ms_unfused / ms_fused);
    if (fc1_cos < 0.99999) {
        fprintf(stderr, "Fused FC1 parity FAILED!\n");
        std::exit(1);
    }

    HIP_CHECK(hipFree(d_qa)); HIP_CHECK(hipFree(d_qw_rm)); HIP_CHECK(hipFree(d_qw_sw));
    HIP_CHECK(hipFree(d_sa)); HIP_CHECK(hipFree(d_sw)); HIP_CHECK(hipFree(d_bias));
    HIP_CHECK(hipFree(d_fc1_tmp));
    HIP_CHECK(hipFree(d_q_ref)); HIP_CHECK(hipFree(d_s_ref));
    HIP_CHECK(hipFree(d_q_fused)); HIP_CHECK(hipFree(d_s_fused));

    // Parity & speed for apply_rope + flash_attn_preroped_wht64_q4
    const int H = 72, W = 72, HW = H * W, HEADS = 16, D = 64, E = HEADS * D;
    std::vector<__half> h_qkv(static_cast<size_t>(HW) * 3 * E);
    for (size_t i = 0; i < h_qkv.size(); ++i) h_qkv[i] = __float2half(((std::rand() % 200) - 100) * 0.01f);
    __half *d_qkv, *d_qkv_roped, *d_out, *d_sa_r, *d_sa_f;
    uint8_t *d_qa_r, *d_qa_f;
    float* d_freqs;
    HIP_CHECK(hipMalloc(&d_qkv, h_qkv.size() * sizeof(__half)));
    HIP_CHECK(hipMalloc(&d_qkv_roped, h_qkv.size() * sizeof(__half)));
    HIP_CHECK(hipMalloc(&d_out, static_cast<size_t>(HW) * E * sizeof(__half)));
    HIP_CHECK(hipMalloc(&d_qa_r, static_cast<size_t>(HW) * (E / 2)));
    HIP_CHECK(hipMalloc(&d_sa_r, static_cast<size_t>(HW) * HEADS * sizeof(__half)));
    HIP_CHECK(hipMalloc(&d_qa_f, static_cast<size_t>(HW) * (E / 2)));
    HIP_CHECK(hipMalloc(&d_sa_f, static_cast<size_t>(HW) * HEADS * sizeof(__half)));
    HIP_CHECK(hipMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(__half), hipMemcpyHostToDevice));

    for (int win_sz : {24, 0}) {
        int seq_len = (win_sz > 0) ? (win_sz * win_sz) : HW;
        std::vector<float> h_freqs(static_cast<size_t>(seq_len) * 32 * 2);
        for (int t = 0; t < seq_len; ++t) {
            for (int p = 0; p < 32; ++p) {
                float ang = (t * 0.013f) + (p * 0.17f);
                h_freqs[(t * 32 + p) * 2 + 0] = std::cos(ang);
                h_freqs[(t * 32 + p) * 2 + 1] = std::sin(ang);
            }
        }
        HIP_CHECK(hipMalloc(&d_freqs, h_freqs.size() * sizeof(float)));
        HIP_CHECK(hipMemcpy(d_freqs, h_freqs.data(), h_freqs.size() * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_qkv_roped, d_qkv, h_qkv.size() * sizeof(__half), hipMemcpyDeviceToDevice));

        halo_rope_flash_attn_f16(d_qkv, d_freqs, d_out, H, W, HEADS, D, win_sz, 0);
        halo_fused_wht64_q4(d_out, d_qa_r, d_sa_r, HW, E, 0);
        halo_apply_rope_qk_inplace_f16(d_qkv_roped, d_freqs, H, W, HEADS, D, win_sz, 0);
        halo_flash_attn_preroped_wht64_q4_f16(d_qkv_roped, d_qa_f, d_sa_f, H, W, HEADS, D, win_sz, 0);
        HIP_CHECK(hipDeviceSynchronize());

        std::vector<uint8_t> qar(static_cast<size_t>(HW) * (E / 2)), qaf(static_cast<size_t>(HW) * (E / 2));
        std::vector<__half> sar(static_cast<size_t>(HW) * HEADS), saf(static_cast<size_t>(HW) * HEADS);
        HIP_CHECK(hipMemcpy(qar.data(), d_qa_r, qar.size(), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(qaf.data(), d_qa_f, qaf.size(), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(sar.data(), d_sa_r, sar.size() * sizeof(__half), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(saf.data(), d_sa_f, saf.size() * sizeof(__half), hipMemcpyDeviceToHost));

        double ad = 0.0, aa = 0.0, ab = 0.0;
        for (int r = 0; r < HW; ++r) {
            for (int h = 0; h < HEADS; ++h) {
                float sr_v = __half2float(sar[static_cast<size_t>(r) * HEADS + h]);
                float sf_v = __half2float(saf[static_cast<size_t>(r) * HEADS + h]);
                for (int p = 0; p < 32; ++p) {
                    uint8_t br = qar[static_cast<size_t>(r) * (E / 2) + h * 32 + p];
                    uint8_t bf = qaf[static_cast<size_t>(r) * (E / 2) + h * 32 + p];
                    float v0r = unpack_lo(br) * sr_v, v0f = unpack_lo(bf) * sf_v;
                    float v1r = unpack_hi(br) * sr_v, v1f = unpack_hi(bf) * sf_v;
                    ad += v0r * v0f + v1r * v1f;
                    aa += v0r * v0r + v1r * v1r;
                    ab += v0f * v0f + v1f * v1f;
                }
            }
        }
        double acos = ad / (std::sqrt(aa) * std::sqrt(ab));

        struct RActx { __half* qkv; const float* freqs; uint8_t* qa; __half* sa; int H, W, HEADS, D, win; }
            ractx{d_qkv_roped, d_freqs, d_qa_f, d_sa_f, H, W, HEADS, D, win_sz};
        float ms_r = bench_hip([](void* p) {
            auto* c = static_cast<RActx*>(p);
            halo_apply_rope_qk_inplace_f16(c->qkv, c->freqs, c->H, c->W, c->HEADS, c->D, c->win, 0);
            halo_flash_attn_preroped_wht64_q4_f16(c->qkv, c->qa, c->sa, c->H, c->W, c->HEADS, c->D, c->win, 0);
        }, &ractx);
        printf("rope+attn+wht64+q4 fused (win=%d, all %d rows): cos_sim=%.8f | %.4f ms\n", win_sz, HW, acos, ms_r);
        if (acos < 0.99999) {
            fprintf(stderr, "Fused RoPE Attn parity FAILED!\n");
            std::exit(1);
        }
        HIP_CHECK(hipFree(d_freqs));
    }

    HIP_CHECK(hipFree(d_qkv)); HIP_CHECK(hipFree(d_qkv_roped)); HIP_CHECK(hipFree(d_out));
    HIP_CHECK(hipFree(d_qa_r)); HIP_CHECK(hipFree(d_sa_r));
    HIP_CHECK(hipFree(d_qa_f)); HIP_CHECK(hipFree(d_sa_f));
}

int main() {
    test_fused_hadamard_q4();
    test_w4a4_iu4_gemm();
    test_rope_flash_attn();
    test_fused_vit_phase4b();
    printf("STEP 2, 3, 4 KERNEL TESTS PASSED!\n");
    return 0;
}
