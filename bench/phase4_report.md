# Phase 4 Report — Zero-Loss Kernel Fusions, 4K Crop Post-Processing & HIP Graphs

Target: AMD Ryzen AI MAX+ 395 / Radeon 8060S (`gfx1151`, 40 CUs, 64 GB unified LPDDR5X), ROCm 10.2 / HIP 7.17.
Vision model: `sam3.1_vision_w4a4_convrot.safetensors` (ConvRot W4A4, group size 64). PVS/PCS heads: FP16.

## 1. Optimizations Implemented (Zero Quality Loss)

1. **GPU-side 4K Crop Post-Processing + Per-Session Guided Filter Cache (`vision_ops.hip`, `pvs_engine.hip`, `pcs_engine.hip`, `session.rs`):**
   - `find_bbox_288_kernel` locates the coarse `[288, 288]` mask bounding box on GPU (`halo_postprocess_mask_dev_crop`), restricting bilinear upsampling, guided filtering, thresholding, and D2H copy strictly to the padded object crop rather than full 4K (`3840×2563`) buffers.
   - `HaloGfCache` caches full-image luma (`I`), box-mean luma (`mI`), and luma variance (`varI`) once per session so subsequent clicks skip redundant 4K box filters.
   - Added `halo_pvs_decode_dev` and `halo_pcs_decode_dev` to keep `288×288` mask logits GPU-resident through post-processing.
2. **LDS-Tiled & Sliding-Window 2D Box Filter (`vision_ops.hip`):**
   - `box_horiz_kernel` stages 256-pixel rows + `2r` halos in LDS (`r <= 64`).
   - `box_vert_kernel` processes 256-wide × 32-row coalesced vertical sliding-window strips, reducing `guided_filter_3840x2563` from `10.679 ms` to **`7.194 ms`** (median).
3. **Host-Side RLE & Concurrency (`server/src/rle.rs`, `server/src/session.rs`, `Dockerfile`):**
   - `encode_rle_crop` skips empty crop margins analytically and packs contiguous runs at `u64` (8 pixels/word) speed; validated bit-identically against full-frame naive RLE via `rle::tests::test_rle_crop_equivalence`.
   - Split request execution (`*_unlocked`) so CPU RLE/PNG encoding runs after releasing the GPU mutex.
   - Enabled `RUSTFLAGS="-C target-cpu=znver5"` in `Dockerfile`.
4. **Fused ViT Epilogues & Pre-RoPE Splitting (`w4a4_iu4_gemm.hip`, `rope_flash_attn.hip`, `vit_engine.hip`):**
   - `halo_w4a4_convrot_gemm_gelu_wht64_q4`: fuses `FC1 + bias + FP16-round + GELU + WHT64 + INT4` half-warp shuffle quantization in registers (`1.708 ms` unfused -> **`1.428 ms`**, `cos_sim = 0.99999997` across all 5,184 rows).
   - `halo_apply_rope_qk_inplace_f16` + `halo_flash_attn_preroped_wht64_q4_f16`: applies 2D RoPE once per Q/K head and loads K/V with vectorized `uint4` reads + `exp2f` online softmax + register `WHT64 + Q4` epilogue (`1.039 ms` window, `7.093 ms` global; `cos_sim = 0.99999982` / `0.99999894` across all 5,184 rows).
   - Added `GROUP_M = 8` MALL/L2 block swizzling in `w4a4_convrot_gemm_kernel` and kept `acc_i32[TM][TN]` `b_frag` reuse across `TM` row tiles.
5. **FPN Conv3x3 Direct-Write & Head Attention Optimizations (`vision_ops.hip`, `head_ops.hip`, `pcs_engine.hip`):**
   - `im2col_3x3_strip_kernel` and `scatter_strip_bias_kernel` use zero-div/mod 3D grids `(W+31)/32, h_c, C` and write directly to `y_chw` when `y0 == 0 && h_c == H`, halving FPN neck overhead (`~24 ms -> ~12 ms`).
   - `mha_wmma_f16_kernel` upgraded to `exp2f()` + `uint4` K/V loads + on-the-fly separable `rpb_y + rpb_x` (`halo_mha_f16_sep_rpb`), eliminating the `33.3 MB` `rpb_bias_f32` buffer and assembly kernel.
6. **HIP Graph Capture (`vit_engine.hip`, `pcs_engine.hip`):**
   - After 1 eager warmup pass (initializing `hipBLASLt` plans), `run_vit_trunk` and `run_clip_layers` capture into `hipGraphExec_t` on a non-blocking stream, eliminating per-kernel launch overhead across 32 ViT blocks and 24 CLIP blocks.

## 2. Microbenchmark & Kernel Results (`rocm102-min:gfx1151`)

| Kernel / Benchmark | Phase 3 | Phase 4 | Speedup |
|---|---:|---:|---:|
| `fc1+gelu+wht64+q4` (`[5184×4736×1024]`) | `1.708 ms` (unfused) | **`1.428 ms`** (fused) | **1.20×** |
| `rope_flash_attn` (win=24 / global) | `1.095` / `8.673 ms` | **`0.896`** / **`7.528 ms`** (`7.093 ms` fused Q4) | **1.22×** / **1.15×** |
| `vit_trunk_only` (`bench_vit_e2e`) | `208.178 ms` | **`198.276 ms`** (min `196.598 ms`) | **1.05×** |
| `vit_plus_pvs_neck` (`bench_vit_e2e`) | `232.376 ms` | **`210.318 ms`** (min `209.362 ms`) | **1.10×** |
| `vit_plus_dual_fpn` (`bench_vit_e2e`) | `253.514 ms` | **`224.045 ms`** (min `222.918 ms`) | **1.13×** |
| `guided_filter_3840x2563` | `10.679 ms` | **`7.194 ms`** (min `7.190 ms`) | **1.48×** |
| `pcs_encode_text` (uncached, `test_pvs_pcs`) | `13.727 ms` | **`11.030 ms`** | **1.24×** |
| `pcs_decode_5masks` (`test_pvs_pcs`) | `64.431 ms` | **`47.298 ms`** | **1.36×** |

Note: `pcs_decode_5masks` at **`47.298 ms`** is now faster than the in-process ROCm PyTorch FP16 (`50.36 ms`) and BF16 (`53.16 ms`) baselines.

## 3. Parity Verification vs FP16 PyTorch Golden

### Pure C++/HIP Parity (`bench/phase4_hip_parity.json`)

| Task | Phase 3 Mean (Min) | Phase 4 Mean (Min) |
|---|---|---|
| PVS (9 prompts) | `0.99254` (`0.98058`) | **`0.99276`** (`0.98319`) |
| ROI refine (3 prompts) | `0.99013` (`0.97631`) | **`0.99167`** (`0.98062`) |
| PCS text (9 prompts) | `0.98169` (`0.91898`) | **`0.98747`** (`0.96234`, `tree = 0.97061`) |

### Full HTTP + WebSocket Stack Parity (`bench/phase4_results.json`)

| Task | Phase 3 Mean (Min) | Phase 4 Mean (Min) |
|---|---|---|
| PVS | `0.98821` (`0.97752`) | **`0.98876`** (`0.97857`) |
| ROI refine | `0.99078` (`0.97907`) | **`0.99296`** (`0.98528`) |
| PCS text | `0.98568` (`0.94953`) | **`0.98725`** (`0.96219`, `tree = 0.96719`) |
| WebSocket vs REST (same prompt) | `1.0` | **`1.0`** |

Rust unit tests (`cargo test --release`): `rle::tests::test_rle_crop_equivalence` and `tokenizer::tests::test_clip_reference_tokens` both passed (`2 passed; 0 failed`).

## 4. End-to-End REST & WebSocket Speedups (`bench/phase4_results.json`)

Images: `truck.jpg` (`1800×1200`), `cat_unsplash_2k.jpg` (`2560×1707`), `landscape_4k.jpg` (`3840×2563`).

| Operation | Phase 3 | Phase 4 | Speedup |
|---|---:|---:|---:|
| Multipart create session RTT | `232.809 ms` | **`229.856 ms`** | `1.01×` |
| PVS segment, no guided filter (mean of 9) | `10.860 ms` | **`3.914 ms`** | **2.77×** |
| PVS segment, with guided filter (mean of 9) | `22.816 ms` | **`10.884 ms`** | **2.10×** |
| 4K 1-pt multimask raw (`landscape_4k`) | `36.570 ms` | **`3.926 ms`** | **9.31×** |
| 4K 1-pt multimask w/ GF (`landscape_4k`) | `72.680 ms` | **`36.182 ms`** | **2.01×** |
| 4K 3-pt single mask w/ GF (`landscape_4k`) | `25.992 ms` | **`4.555 ms`** | **5.71×** |
| PVS ROI refine (mean of 3) | `287.328 ms` | **`278.370 ms`** | `1.03×` |
| PCS detect, cold text (mean of 9) | `124.830 ms` | **`81.841 ms`** | **1.53×** |
| PCS detect, warm text (mean of 9) | `104.513 ms` | **`69.646 ms`** | **1.50×** |
| 4K `tree` detect (43 dets warm, 44 in P3) | `275.936 ms` | **`108.526 ms`** | **2.54×** (`3.10×` cold) |
| WebSocket 2K segment RTT (raw / GF) | `8.771` / `24.179 ms` | **`5.025`** / **`11.443 ms`** | **1.75×** / **2.11×** |
| WebSocket 2K detect RTT | `66.692 ms` | **`49.352 ms`** | **1.35×** |
