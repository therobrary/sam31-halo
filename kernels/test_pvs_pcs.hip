#include "halo_sam.h"
#include "safetensors_io.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define HIP_CHECK HALO_HIP_CHECK

static float median_vec(std::vector<float> v) {
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return (n % 2 == 1) ? v[n / 2] : 0.5f * (v[n / 2 - 1] + v[n / 2]);
}

template <typename Fn>
static float bench_hip(Fn&& fn, int warmup = 3, int iters = 10) {
    for (int i = 0; i < warmup; ++i) fn();
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<float> times;
    hipEvent_t e0, e1;
    HIP_CHECK(hipEventCreate(&e0));
    HIP_CHECK(hipEventCreate(&e1));
    for (int i = 0; i < iters; ++i) {
        HIP_CHECK(hipEventRecord(e0));
        fn();
        HIP_CHECK(hipEventRecord(e1));
        HIP_CHECK(hipEventSynchronize(e1));
        float ms = 0.f;
        HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
        times.push_back(ms);
    }
    HIP_CHECK(hipEventDestroy(e0));
    HIP_CHECK(hipEventDestroy(e1));
    return median_vec(times);
}

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr,
                "Usage:\n"
                "  %s <vis.st> <pvs.st> <pcs.st> --bench\n"
                "  %s <vis.st> <pvs.st> <pcs.st> --rgb <in.raw> <W> <H> --pvs <pts_csv> <lbls_csv> <box_csv_or_none> <multimask> --dump-pvs <out.bin> [--roi-refine <out_roi.bin> <origW> <origH>]\n"
                "  %s <vis.st> <pvs.st> <pcs.st> --rgb <in.raw> <W> <H> --pcs <tok32_csv> <thresh> --dump-pcs <out.bin>\n",
                argv[0], argv[0], argv[0]);
        return 1;
    }

    const char* vis_path = argv[1];
    const char* pvs_path = argv[2];
    const char* pcs_path = argv[3];

    HaloSamVisionEngine* vis = halo_vision_create(vis_path, 1);
    HaloSamPvsEngine* pvs = halo_pvs_create(pvs_path, 1);
    HaloSamPcsEngine* pcs = halo_pcs_create(pcs_path, 1);
    if (!vis || !pvs || !pcs) return 1;

    HaloPvsImageCache* pvs_cache = halo_pvs_cache_create();

    bool do_bench = false;
    const char* rgb_path = nullptr;
    int img_w = 1008, img_h = 1008;
    bool do_pvs = false, do_pcs = false;
    std::vector<float> pts, box;
    std::vector<int> lbls, crop_box;
    int multimask = 0;
    const char* dump_pvs = nullptr;
    const char* mask_in_path = nullptr;
    const char* dump_pcs = nullptr;
    std::vector<int32_t> tok_ids(32, 0);
    float pcs_thresh = 0.35f;

    auto parse_floats = [](const char* s, std::vector<float>& out) {
        out.clear();
        if (!s || std::strcmp(s, "none") == 0) return;
        const char* p = s;
        while (*p) {
            out.push_back(std::strtof(p, const_cast<char**>(&p)));
            if (*p == ',') ++p;
        }
    };
    auto parse_ints = [](const char* s, std::vector<int>& out) {
        out.clear();
        if (!s || std::strcmp(s, "none") == 0) return;
        const char* p = s;
        while (*p) {
            out.push_back(static_cast<int>(std::strtol(p, const_cast<char**>(&p), 10)));
            if (*p == ',') ++p;
        }
    };

    for (int i = 4; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) {
            do_bench = true;
        } else if (std::strcmp(argv[i], "--rgb") == 0 && i + 3 < argc) {
            rgb_path = argv[++i];
            img_w = std::atoi(argv[++i]);
            img_h = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--pvs") == 0 && i + 4 < argc) {
            do_pvs = true;
            parse_floats(argv[++i], pts);
            parse_ints(argv[++i], lbls);
            parse_floats(argv[++i], box);
            multimask = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--dump-pvs") == 0 && i + 1 < argc) {
            dump_pvs = argv[++i];
        } else if (std::strcmp(argv[i], "--crop") == 0 && i + 1 < argc) {
            parse_ints(argv[++i], crop_box);
        } else if (std::strcmp(argv[i], "--mask-in") == 0 && i + 1 < argc) {
            mask_in_path = argv[++i];
        } else if (std::strcmp(argv[i], "--pcs") == 0 && i + 2 < argc) {
            do_pcs = true;
            std::vector<int> tmp;
            parse_ints(argv[++i], tmp);
            for (size_t k = 0; k < std::min<size_t>(32, tmp.size()); ++k) tok_ids[k] = tmp[k];
            pcs_thresh = std::strtof(argv[++i], nullptr);
        } else if (std::strcmp(argv[i], "--dump-pcs") == 0 && i + 1 < argc) {
            dump_pcs = argv[++i];
        }
    }

    size_t rgb_bytes = static_cast<size_t>(img_w) * img_h * 3;
    std::vector<uint8_t> h_rgb(rgb_bytes, 128);
    if (rgb_path) {
        FILE* f = fopen(rgb_path, "rb");
        if (!f) { perror("fopen rgb"); return 1; }
        size_t got = fread(h_rgb.data(), 1, rgb_bytes, f);
        fclose(f);
        if (got != rgb_bytes) {
            fprintf(stderr, "RGB read mismatch %zu vs %zu\n", got, rgb_bytes);
            return 1;
        }
    }

    uint8_t* d_rgb = static_cast<uint8_t*>(halo_dev_malloc(rgb_bytes));
    halo_memcpy_h2d(d_rgb, h_rgb.data(), rgb_bytes, 0);
    halo_stream_sync(0);

    HaloVisionOutputs vis_out{};
    __half* d_txt = static_cast<__half*>(halo_dev_malloc(32 * 256 * sizeof(__half)));
    uint8_t* d_pad = static_cast<uint8_t*>(halo_dev_malloc(32));

    if (do_bench) {
        halo_vision_encode_rgb_u8(vis, d_rgb, img_w, img_h, 0, 0, img_w, img_h, 1, 1, &vis_out, 0);
        halo_stream_sync(0);

        float pvs_prep_ms = bench_hip([&]() {
            halo_pvs_prepare_image(pvs, &vis_out, pvs_cache, 0);
        });

        float pt[2] = {0.5f, 0.5f};
        int lb[1] = {1};
        std::vector<float> m_buf(3ULL * 288 * 288);
        float iou_buf[3];
        int nm = 0;
        float pvs_1pt_ms = bench_hip([&]() {
            halo_pvs_decode(pvs, pvs_cache, pt, lb, 1, nullptr, nullptr, 1, m_buf.data(), iou_buf, &nm, 0);
        });

        float pts3[6] = {0.5f, 0.5f, 0.3f, 0.4f, 0.1f, 0.1f};
        int lbs3[3] = {1, 1, 0};
        float pvs_3pt_ms = bench_hip([&]() {
            halo_pvs_decode(pvs, pvs_cache, pts3, lbs3, 3, nullptr, nullptr, 0, m_buf.data(), iou_buf, &nm, 0);
        });

        int32_t sample_tok[32] = {49406, 4629, 49407};
        float pcs_txt_ms = bench_hip([&]() {
            halo_pcs_encode_text(pcs, sample_tok, d_txt, d_pad, 0);
        });

        std::vector<float> boxes_h(200 * 4), scores_h(200), masks_h(200ULL * 288 * 288);
        int nd = 0;
        float pcs_dec_ms = bench_hip([&]() {
            halo_pcs_decode(pcs, &vis_out, d_txt, d_pad, -10.0f, 5, boxes_h.data(), scores_h.data(), masks_h.data(), &nd, 0);
        });

        printf("BENCH pvs_prepare         : median=%.3f ms\n", pvs_prep_ms);
        printf("BENCH pvs_decode_1pt_mm   : median=%.3f ms\n", pvs_1pt_ms);
        printf("BENCH pvs_decode_3pt      : median=%.3f ms\n", pvs_3pt_ms);
        printf("BENCH pcs_encode_text     : median=%.3f ms\n", pcs_txt_ms);
        printf("BENCH pcs_decode_5masks   : median=%.3f ms\n", pcs_dec_ms);
    }

    if (do_pvs && dump_pvs) {
        int cx0 = 0, cy0 = 0, cx1 = img_w, cy1 = img_h;
        if (crop_box.size() == 4) {
            cx0 = crop_box[0]; cy0 = crop_box[1]; cx1 = crop_box[2]; cy1 = crop_box[3];
        }
        halo_vision_encode_rgb_u8(vis, d_rgb, img_w, img_h, cx0, cy0, cx1, cy1, 0, 1, &vis_out, 0);
        halo_pvs_prepare_image(pvs, &vis_out, pvs_cache, 0);

        std::vector<float> mask_in_buf;
        if (mask_in_path) {
            mask_in_buf.resize(288ULL * 288);
            FILE* fm = fopen(mask_in_path, "rb");
            if (!fm) { perror("fopen mask_in"); return 1; }
            size_t got = fread(mask_in_buf.data(), sizeof(float), 288ULL * 288, fm);
            fclose(fm);
            if (got != 288ULL * 288) { fprintf(stderr, "mask_in short read\n"); return 1; }
        }

        std::vector<float> m_buf(3ULL * 288 * 288);
        float iou_buf[3] = {0.f, 0.f, 0.f};
        int nm = 0;
        halo_pvs_decode(
            pvs, pvs_cache,
            pts.empty() ? nullptr : pts.data(),
            lbls.empty() ? nullptr : lbls.data(),
            static_cast<int>(lbls.size()),
            box.size() == 4 ? box.data() : nullptr,
            mask_in_path ? mask_in_buf.data() : nullptr,
            multimask, m_buf.data(), iou_buf, &nm, 0);

        FILE* fout = fopen(dump_pvs, "wb");
        if (!fout) { perror("fopen dump_pvs"); return 1; }
        fwrite(&nm, sizeof(int), 1, fout);
        fwrite(iou_buf, sizeof(float), nm, fout);
        fwrite(m_buf.data(), sizeof(float), static_cast<size_t>(nm) * 288 * 288, fout);
        fclose(fout);
    }

    if (do_pcs && dump_pcs) {
        halo_vision_encode_rgb_u8(vis, d_rgb, img_w, img_h, 0, 0, img_w, img_h, 1, 0, &vis_out, 0);
        halo_pcs_encode_text(pcs, tok_ids.data(), d_txt, d_pad, 0);
        std::vector<float> boxes_h(200 * 4), scores_h(200), masks_h(200ULL * 288 * 288);
        int nd = 0;
        halo_pcs_decode(pcs, &vis_out, d_txt, d_pad, pcs_thresh, 200,
                        boxes_h.data(), scores_h.data(), masks_h.data(), &nd, 0);

        FILE* fout = fopen(dump_pcs, "wb");
        if (!fout) { perror("fopen dump_pcs"); return 1; }
        fwrite(&nd, sizeof(int), 1, fout);
        if (nd > 0) {
            fwrite(scores_h.data(), sizeof(float), nd, fout);
            fwrite(boxes_h.data(), sizeof(float), nd * 4, fout);
            fwrite(masks_h.data(), sizeof(float), static_cast<size_t>(nd) * 288 * 288, fout);
        }
        fclose(fout);
    }

    halo_dev_free(d_pad);
    halo_dev_free(d_txt);
    halo_dev_free(d_rgb);
    halo_pvs_cache_destroy(pvs_cache);
    halo_pcs_destroy(pcs);
    halo_pvs_destroy(pvs);
    halo_vision_destroy(vis);
    return 0;
}
