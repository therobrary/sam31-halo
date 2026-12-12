#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

using i32x2 = int __attribute__((ext_vector_type(2)));
using i32x8 = int __attribute__((ext_vector_type(8)));
using f16x16 = _Float16 __attribute__((ext_vector_type(16)));
using f32x8 = float __attribute__((ext_vector_type(8)));

#define HIP_CHECK(call)                                                        \
    do {                                                                       \
        hipError_t err = (call);                                               \
        if (err != hipSuccess) {                                               \
            fprintf(stderr, "HIP error %s:%d: %s\n", __FILE__, __LINE__,       \
                    hipGetErrorString(err));                                   \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

// Test 1: v_wmma_i32_16x16x16_iu4_w32
// A: [16, 16] int4 row-major (packed uint8 [16, 8], low=even col, high=odd col)
// B: [16, 16] int4 row-major (representing N x K, so D = A * B^T)
// D: [16, 16] int32 row-major
__global__ void test_wmma_iu4_kernel(const uint8_t* __restrict__ A_packed,
                                     const uint8_t* __restrict__ B_packed,
                                     int32_t* __restrict__ D_out) {
    int lane = threadIdx.x & 31;
    int m = lane & 15;
    int n = lane & 15;
    int half_id = lane >> 4;  // 0 or 1

    const uint32_t* a_u32 = reinterpret_cast<const uint32_t*>(A_packed + m * 8);
    const uint32_t* b_u32 = reinterpret_cast<const uint32_t*>(B_packed + n * 8);

    i32x2 a_frag = {static_cast<int>(a_u32[0]), static_cast<int>(a_u32[1])};
    i32x2 b_frag = {static_cast<int>(b_u32[0]), static_cast<int>(b_u32[1])};
    i32x8 c_frag = {0, 0, 0, 0, 0, 0, 0, 0};

    i32x8 d_frag = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(
        true, a_frag, true, b_frag, c_frag, false);

    // Output layout for gfx11 wave32: d_frag[r] -> row = half_id + r*2, col = lane & 15
    for (int r = 0; r < 8; ++r) {
        int row = half_id + r * 2;
        int col = lane & 15;
        D_out[row * 16 + col] = d_frag[r];
    }
}

// Test 2: v_wmma_f32_16x16x16_f16_w32
// A: [16, 16] fp16 row-major, B: [16, 16] fp16 row-major (N x K -> D = A * B^T)
__global__ void test_wmma_f16_kernel(const __half* __restrict__ A,
                                     const __half* __restrict__ B,
                                     float* __restrict__ D_out) {
    int lane = threadIdx.x & 31;
    int m = lane & 15;
    int n = lane & 15;
    int half_id = lane >> 4;

    f16x16 a_frag;
    f16x16 b_frag;
    for (int k = 0; k < 16; ++k) {
        a_frag[k] = static_cast<_Float16>(A[m * 16 + k]);
        b_frag[k] = static_cast<_Float16>(B[n * 16 + k]);
    }
    f32x8 c_frag = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32x8 d_frag = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c_frag);

    for (int r = 0; r < 8; ++r) {
        int row = half_id + r * 2;
        int col = lane & 15;
        D_out[row * 16 + col] = d_frag[r];
    }
}

// Test 3: In-register wave32 64-point Sylvester Regular Hadamard Transform
// Lane l holds elements 2*l and 2*l + 1.
__device__ __forceinline__ void wht64_wave32(float& v0, float& v1) {
    // Stage 0 (distance 1, in-register pair)
    float a = v0 + v1;
    float b = v0 - v1;
    v0 = a;
    v1 = b;

    // Stages 1..5 (distances 2, 4, 8, 16, 32 -> lane xor 1, 2, 4, 8, 16)
    #pragma unroll
    for (int delta = 1; delta <= 16; delta <<= 1) {
        float o0 = __shfl_xor(v0, delta, 32);
        float o1 = __shfl_xor(v1, delta, 32);
        bool upper = (threadIdx.x & delta) != 0;
        v0 = upper ? (o0 - v0) : (v0 + o0);
        v1 = upper ? (o1 - v1) : (v1 + o1);
    }
    v0 *= 0.125f;  // 1 / sqrt(64)
    v1 *= 0.125f;
}

__global__ void test_wht64_kernel(const float* __restrict__ in, float* __restrict__ out) {
    int lane = threadIdx.x & 31;
    float v0 = in[2 * lane];
    float v1 = in[2 * lane + 1];
    wht64_wave32(v0, v1);
    out[2 * lane] = v0;
    out[2 * lane + 1] = v1;
}

static uint8_t pack_two_i4(int a, int b) {
    return static_cast<uint8_t>((a & 0xF) | ((b & 0xF) << 4));
}

int main() {
    std::srand(42);

    // --- Test 1: iu4 WMMA ---
    std::vector<int> A_i4(256), B_i4(256);
    std::vector<uint8_t> A_pk(128), B_pk(128);
    for (int i = 0; i < 256; ++i) {
        A_i4[i] = (std::rand() % 16) - 8;  // [-8, 7]
        B_i4[i] = (std::rand() % 16) - 8;
    }
    for (int i = 0; i < 128; ++i) {
        A_pk[i] = pack_two_i4(A_i4[2 * i], A_i4[2 * i + 1]);
        B_pk[i] = pack_two_i4(B_i4[2 * i], B_i4[2 * i + 1]);
    }
    uint8_t *d_Apk, *d_Bpk;
    int32_t* d_Di32;
    HIP_CHECK(hipMalloc(&d_Apk, 128));
    HIP_CHECK(hipMalloc(&d_Bpk, 128));
    HIP_CHECK(hipMalloc(&d_Di32, 256 * sizeof(int32_t)));
    HIP_CHECK(hipMemcpy(d_Apk, A_pk.data(), 128, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_Bpk, B_pk.data(), 128, hipMemcpyHostToDevice));
    hipLaunchKernelGGL(test_wmma_iu4_kernel, dim3(1), dim3(32), 0, 0, d_Apk, d_Bpk, d_Di32);
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<int32_t> D_i32(256);
    HIP_CHECK(hipMemcpy(D_i32.data(), d_Di32, 256 * sizeof(int32_t), hipMemcpyDeviceToHost));

    int iu4_mismatches = 0;
    for (int m = 0; m < 16; ++m) {
        for (int n = 0; n < 16; ++n) {
            int32_t ref = 0;
            for (int k = 0; k < 16; ++k) ref += A_i4[m * 16 + k] * B_i4[n * 16 + k];
            int32_t got = D_i32[m * 16 + n];
            if (got != ref) {
                if (iu4_mismatches < 5) {
                    printf("iu4 mismatch (%d,%d): got=%d ref=%d\n", m, n, got, ref);
                }
                ++iu4_mismatches;
            }
        }
    }
    printf("Test 1 (wmma_i32_16x16x16_iu4_w32): mismatches=%d / 256\n", iu4_mismatches);

    // --- Test 2: f16 WMMA ---
    std::vector<__half> A_h(256), B_h(256);
    for (int i = 0; i < 256; ++i) {
        A_h[i] = __float2half(((std::rand() % 200) - 100) * 0.01f);
        B_h[i] = __float2half(((std::rand() % 200) - 100) * 0.01f);
    }
    __half *d_Ah, *d_Bh;
    float* d_Df32;
    HIP_CHECK(hipMalloc(&d_Ah, 256 * sizeof(__half)));
    HIP_CHECK(hipMalloc(&d_Bh, 256 * sizeof(__half)));
    HIP_CHECK(hipMalloc(&d_Df32, 256 * sizeof(float)));
    HIP_CHECK(hipMemcpy(d_Ah, A_h.data(), 256 * sizeof(__half), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_Bh, B_h.data(), 256 * sizeof(__half), hipMemcpyHostToDevice));
    hipLaunchKernelGGL(test_wmma_f16_kernel, dim3(1), dim3(32), 0, 0, d_Ah, d_Bh, d_Df32);
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<float> D_f32(256);
    HIP_CHECK(hipMemcpy(D_f32.data(), d_Df32, 256 * sizeof(float), hipMemcpyDeviceToHost));

    float f16_max_err = 0.f;
    for (int m = 0; m < 16; ++m) {
        for (int n = 0; n < 16; ++n) {
            float ref = 0.f;
            for (int k = 0; k < 16; ++k) {
                ref += __half2float(A_h[m * 16 + k]) * __half2float(B_h[n * 16 + k]);
            }
            float err = std::fabs(D_f32[m * 16 + n] - ref);
            if (err > f16_max_err) f16_max_err = err;
        }
    }
    printf("Test 2 (wmma_f32_16x16x16_f16_w32): max_err=%.6e\n", f16_max_err);

    // --- Test 3: WHT64 wave32 ---
    std::vector<float> h_in(64), h_out(64), h_ref(64, 0.f);
    for (int i = 0; i < 64; ++i) h_in[i] = ((std::rand() % 1000) - 500) * 0.01f;
    for (int r = 0; r < 64; ++r) {
        double acc = 0.0;
        for (int c = 0; c < 64; ++c) {
            int parity = __builtin_popcount(static_cast<unsigned>(r & c)) & 1;
            acc += (parity ? -1.0 : 1.0) * h_in[c];
        }
        h_ref[r] = static_cast<float>(acc * 0.125);
    }
    float *d_in, *d_out;
    HIP_CHECK(hipMalloc(&d_in, 64 * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_out, 64 * sizeof(float)));
    HIP_CHECK(hipMemcpy(d_in, h_in.data(), 64 * sizeof(float), hipMemcpyHostToDevice));
    hipLaunchKernelGGL(test_wht64_kernel, dim3(1), dim3(32), 0, 0, d_in, d_out);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(h_out.data(), d_out, 64 * sizeof(float), hipMemcpyDeviceToHost));

    float wht_max_err = 0.f;
    for (int i = 0; i < 64; ++i) {
        float err = std::fabs(h_out[i] - h_ref[i]);
        if (err > wht_max_err) wht_max_err = err;
    }
    printf("Test 3 (wht64_wave32): max_err=%.6e\n", wht_max_err);

    HIP_CHECK(hipFree(d_Apk));
    HIP_CHECK(hipFree(d_Bpk));
    HIP_CHECK(hipFree(d_Di32));
    HIP_CHECK(hipFree(d_Ah));
    HIP_CHECK(hipFree(d_Bh));
    HIP_CHECK(hipFree(d_Df32));
    HIP_CHECK(hipFree(d_in));
    HIP_CHECK(hipFree(d_out));

    if (iu4_mismatches != 0 || f16_max_err > 1e-3f || wht_max_err > 1e-5f) {
        fprintf(stderr, "ISA test FAILED!\n");
        return 1;
    }
    printf("ALL 3 ISA TESTS PASSED!\n");
    return 0;
}
