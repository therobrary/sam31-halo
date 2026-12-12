#include "halo_sam.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

static float median_vec(std::vector<float> v) {
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return (n % 2 == 1) ? v[n / 2] : 0.5f * (v[n / 2 - 1] + v[n / 2]);
}

static void dump_tensor(FILE* f, const __half* d_ptr, size_t count) {
    std::vector<__half> host(count);
    HIP_CHECK(hipMemcpy(host.data(), d_ptr, count * sizeof(__half), hipMemcpyDeviceToHost));
    fwrite(host.data(), sizeof(__half), count, f);
}

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <vision.safetensors> [--rgb <in.raw> <W> <H> --dump <out.bin>] [--bench-gf]\n", argv[0]);
        return 1;
    }

    const char* model_path = argv[1];
    const char* rgb_path = nullptr;
    const char* dump_path = nullptr;
    int img_w = 3840, img_h = 2563;
    bool bench_gf = false;

    for (int i = 2; i < argc; ++i) {
        if (std::strcmp(argv[i], "--rgb") == 0 && i + 3 < argc) {
            rgb_path = argv[++i];
            img_w = std::atoi(argv[++i]);
            img_h = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--dump") == 0 && i + 1 < argc) {
            dump_path = argv[++i];
        } else if (std::strcmp(argv[i], "--bench-gf") == 0) {
            bench_gf = true;
        }
    }

    HaloSamVisionEngine* eng = halo_vision_create(model_path, 1);
    if (!eng) return 1;

    size_t rgb_bytes = static_cast<size_t>(img_w) * img_h * 3;
    std::vector<uint8_t> h_rgb(rgb_bytes, 128);
    if (rgb_path) {
        FILE* f = fopen(rgb_path, "rb");
        if (!f) { perror("fopen rgb"); return 1; }
        size_t got = fread(h_rgb.data(), 1, rgb_bytes, f);
        fclose(f);
        if (got != rgb_bytes) {
            fprintf(stderr, "RGB read mismatch: got %zu expected %zu\n", got, rgb_bytes);
            return 1;
        }
    }

    uint8_t* d_rgb = nullptr;
    HIP_CHECK(hipMalloc(&d_rgb, rgb_bytes));
    HIP_CHECK(hipMemcpy(d_rgb, h_rgb.data(), rgb_bytes, hipMemcpyHostToDevice));

    HaloVisionOutputs out{};
    auto run_bench = [&](int need_pcs, int need_pvs, const char* label) {
        for (int i = 0; i < 3; ++i) {
            halo_vision_encode_rgb_u8(eng, d_rgb, img_w, img_h, 0, 0, img_w, img_h, need_pcs, need_pvs, &out, 0);
        }
        HIP_CHECK(hipDeviceSynchronize());

        std::vector<float> times;
        hipEvent_t e0, e1;
        HIP_CHECK(hipEventCreate(&e0));
        HIP_CHECK(hipEventCreate(&e1));
        for (int i = 0; i < 10; ++i) {
            HIP_CHECK(hipEventRecord(e0));
            halo_vision_encode_rgb_u8(eng, d_rgb, img_w, img_h, 0, 0, img_w, img_h, need_pcs, need_pvs, &out, 0);
            HIP_CHECK(hipEventRecord(e1));
            HIP_CHECK(hipEventSynchronize(e1));
            float ms = 0.f;
            HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
            times.push_back(ms);
        }
        HIP_CHECK(hipEventDestroy(e0));
        HIP_CHECK(hipEventDestroy(e1));
        float med = median_vec(times);
        float min_t = *std::min_element(times.begin(), times.end());
        printf("BENCH %-28s: median=%.3f ms, min=%.3f ms\n", label, med, min_t);
    };

    if (!dump_path) {
        run_bench(0, 0, "vit_trunk_only");
        run_bench(0, 1, "vit_plus_pvs_neck");
        run_bench(1, 1, "vit_plus_dual_fpn");
    } else {
        halo_vision_encode_rgb_u8(eng, d_rgb, img_w, img_h, 0, 0, img_w, img_h, 1, 1, &out, 0);
        HIP_CHECK(hipDeviceSynchronize());
        FILE* fout = fopen(dump_path, "wb");
        if (!fout) { perror("fopen dump"); return 1; }
        dump_tensor(fout, out.pcs_fpn[0], 256ULL * 288 * 288);
        dump_tensor(fout, out.pcs_fpn[1], 256ULL * 144 * 144);
        dump_tensor(fout, out.pcs_fpn[2], 256ULL * 72 * 72);
        dump_tensor(fout, out.pvs_fpn[0], 256ULL * 288 * 288);
        dump_tensor(fout, out.pvs_fpn[1], 256ULL * 144 * 144);
        dump_tensor(fout, out.pvs_fpn[2], 256ULL * 72 * 72);
        fclose(fout);
        printf("Dumped FPN features to %s\n", dump_path);
    }

    if (bench_gf) {
        size_t N = static_cast<size_t>(img_w) * img_h;
        float *d_mask, *d_ref, *d_ws;
        HIP_CHECK(hipMalloc(&d_mask, N * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_ref, N * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_ws, N * 10 * sizeof(float)));
        HIP_CHECK(hipMemset(d_mask, 0, N * sizeof(float)));

        for (int i = 0; i < 3; ++i) {
            halo_fast_guided_filter_u8(d_rgb, d_mask, d_ref, d_ws, img_w, img_h, 4, 1e-3f, 0);
        }
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<float> gf_times;
        hipEvent_t e0, e1;
        HIP_CHECK(hipEventCreate(&e0));
        HIP_CHECK(hipEventCreate(&e1));
        for (int i = 0; i < 10; ++i) {
            HIP_CHECK(hipEventRecord(e0));
            halo_fast_guided_filter_u8(d_rgb, d_mask, d_ref, d_ws, img_w, img_h, 4, 1e-3f, 0);
            HIP_CHECK(hipEventRecord(e1));
            HIP_CHECK(hipEventSynchronize(e1));
            float ms = 0.f;
            HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
            gf_times.push_back(ms);
        }
        HIP_CHECK(hipEventDestroy(e0));
        HIP_CHECK(hipEventDestroy(e1));
        printf("BENCH guided_filter_%dx%d   : median=%.3f ms, min=%.3f ms\n",
               img_w, img_h, median_vec(gf_times), *std::min_element(gf_times.begin(), gf_times.end()));
        HIP_CHECK(hipFree(d_mask));
        HIP_CHECK(hipFree(d_ref));
        HIP_CHECK(hipFree(d_ws));
    }

    HIP_CHECK(hipFree(d_rgb));
    halo_vision_destroy(eng);
    halo_fp16_gemm_shutdown();
    return 0;
}
