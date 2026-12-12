# How `sam31-halo` Works & How We Got the Speedups

`sam31-halo` is a custom **HIP + Rust** inference engine built specifically for Meta's **SAM 3.1** (`sam3.1_multiplex.pt`) on AMD **Strix Halo** (Ryzen AI MAX+ 395 / Radeon 8060S, `gfx1151`). Rather than wrapping PyTorch and Python in an HTTP container, it compiles custom RDNA 3.5 GPU kernels (`kernels/`) directly into a single static C ABI (`libhalo_sam.a`) linked into a `5.9 MB` Rust `axum` binary (`server/`), running inside a `1.01 GB` runtime Docker image with **zero Python, PyTorch, Triton, or MIOpen**.

---

## Architecture Overview

```text
  2K / 4K Image ──► GPU Antialiased Resize (1008×1008)
                         │
                         ▼
               ViT-H/14 Trunk (32 blocks, ConvRot W4A4, HIP Graph)
                         │
            ┌────────────┴────────────┐
            ▼                         ▼
     PVS FPN Neck (FP16)       PCS FPN Neck (FP16)
     [288, 144, 72] cached     [288, 144, 72] cached
            │                         │
            ▼                         ▼
     PVS Mask Decoder (FP16)   CLIP Text (HIP Graph, cached)
     Clicks / Boxes            + DETR Decoder + Pixel Decoder (FP16)
            │                         │
            └────────────┬────────────┘
                         ▼
      GPU BBox Crop + Cached 4K Guided Filter ──► Rust Crop RLE (u64 SIMD-style) / PNG
```

The core idea is simple: run the heavy 32-layer ViT-H/14 image encoder **once** per session in compressed **W4A4 ConvRot**, keep precision-sensitive FPN necks and task heads in **FP16 HIP**, and eliminate 4K CPU bottlenecks by moving mask cropping, edge-aware filtering, and fast RLE encoding onto the GPU/Rust hot path.

---

## Hardware Context: Why Strix Halo (`gfx1151`) Needs a Custom Engine

Measured on `library` (AMD Ryzen AI MAX+ 395 / Radeon 8060S `gfx1151`, 40 CUs, 64 GB LPDDR5X-8000 unified memory, ROCm `10.2.0` / HIP `7.17`):

- **INT4 WMMA peak is 2× FP16 peak:** RDNA 3.5 wave32 `v_wmma_i32_16x16x16_iu4` reaches **118.8 TOPS** (`1024 ops/clk/CU`) vs. **59.4 TFLOPS** FP16 peak, and cuts memory traffic across shared LPDDR5X-8000.
- **Stock PyTorch (`2.15.0`) bottlenecks:** Eager PyTorch reaches ~17 TFLOPS (~29% of peak) on the ViT trunk (`310–336 ms` trunk, `341–370 ms` with dual FPNs), requires `MIOPEN_DEBUG_CONV_WINOGRAD=0` to avoid `HSA_STATUS_ERROR_INVALID_DISPATCH_PARAMETERS` crashes in MIOpen on `288×288` FPN convs, and leaves 4K image preprocessing/upsampling/RLE on Python + CPU.

---

## The 6 Optimization Pillars

### 1. Per-Group ConvRot W4A4 Quantization (`g=64`)
- **What we did ([`quantize/`](../quantize/)):** Applied a normalized Sylvester Regular Hadamard Transform (`W_rot = W @ H_64`) across every `in_features` group of 64, followed by MSE-calibrated (`0.75..1.00` grid search) signed INT4 quantization (`[-8, 7]`, packed 2 nibbles/byte) with `float16` per-group scales across all 128 linear layers in the 32 ViT blocks.
- **Why per-group (`g=64`) matters:** Our Phase 1 ablation showed that a single per-row scale across `K=1024/4736` allowed outlier channels to crush precision (`0.848` PVS / `0.870` PCS IoU on `g=128`). Aligning the Hadamard block and scale factor to `g=64` (exactly 2 elements per lane in a wave32 warp) lifted Mask IoU above `0.992`.
- **Precision boundaries:** Stem/PatchEmbed, both FPN necks, the PVS prompt/mask decoder, and the PCS CLIP + DETR + pixel decoder stay in `float16` to preserve fine 4K edges and multi-object detection recall.
- **Footprint gain:** Runtime weights drop from `3.50 GB` (`sam3.1_multiplex.pt`) to **`272 MB`** (PVS-only) or **`1.01 GB`** (PVS+PCS), and the container shrinks from `26.7 GB` to **`1.01 GB`**.

### 2. Custom `gfx1151` Wave32 `iu4` WMMA GEMM Kernels
- **What we did ([`kernels/w4a4_iu4_gemm.hip`](../kernels/w4a4_iu4_gemm.hip)):**
  - Startup weight swizzling (`swizzle_w4_weights_kernel`) packs `[N, K/2]` into tile-friendly `[N/16, K/64, 16, 32]` layout.
  - Main kernel (`w4a4_convrot_gemm_kernel`) issues `__builtin_amdgcn_wmma_i32_16x16x16_iu4_w32` with double-buffered VGPR prefetching overlapped before WMMA math, padded LDS (`LDS_ROW_BYTES=40`) for zero bank conflicts, `GROUP_M = 8` MALL/L2 block swizzling, and per-shape tile dispatch (`128×128` for QKV/FC1, `64×64` for Proj/FC2).
  - Keeping `acc_i32[TM][TN]` accumulators shares each loaded `b_frag` across `TM` row-tiles; an ablation that sliced `acc_i32[TN]` per row-tile halved LDS reuse and regressed ViT trunk latency (`194 → 234 ms`), so `acc_i32[TM][TN]` was kept.
- **Measured speedup (`5184` tokens vs. `hipBLASLt` FP16):**
  - QKV `[5184 × 3072 × 1024]`: `0.618 ms` (**52.74 TOPS**) vs. `0.899 ms` (**1.45×**)
  - Proj `[5184 × 1024 × 1024]`: `0.210 ms` (**51.89 TOPS**) vs. `0.349 ms` (**1.66×**)
  - FC1 `[5184 × 4736 × 1024]`: `0.997 ms` (**50.46 TOPS**) vs. `1.376 ms` (**1.38×**)
  - FC2 `[5184 × 1024 × 4736]`: `1.120 ms` (**44.88 TOPS**) vs. `1.644 ms` (**1.47×**)

### 3. Register-Level Fused Epilogues & Pre-RoPE FlashAttention
- **Fused FC1 (`w4a4_iu4_gemm.hip`, `vit_engine.hip`):** `halo_w4a4_convrot_gemm_gelu_wht64_q4` keeps `[5184, 4736]` MLP intermediate activations inside registers—computing `bias + GELU + 64-pt Walsh-Hadamard (half-warp __shfl_xor) + dynamic INT4` and writing packed INT4 (`qa_fc1_buf`) directly for FC2, eliminating a ~`49 MB` FP16 write+read round-trip per block (`1.708 ms` unfused → **`1.428 ms`** fused, `cos_sim = 0.99999997` across all `5,184` rows).
- **Pre-RoPE + Vectorized FlashAttention + Fused WHT64 (`rope_flash_attn.hip`):**
  - Instead of scalar `half2` RoPE math inside the FlashAttention KV loop, `halo_apply_rope_qk_inplace_f16` rotates Q/K once up front so the WMMA attention loop (`mha_wmma_f16` / `rope_flash_attn_kernel`) loads K/V via `uint4` (`128-bit`) transactions and uses base-2 `exp2f()` softmax (`SCALE_LOG2 = 0.125 * log2(e)` -> `v_exp_f32`).
  - Attention outputs are transformed and quantized straight from registers via `halo_flash_attn_preroped_wht64_q4_f16` for `proj` (`1.095 → 1.039 ms` window fused, `8.673 → 7.093 ms` global fused, `cos_sim = 0.99999894`).
- **Precision detail that mattered:** Rounding the 4 epilogue accumulators via `__half2float(__float2half(...))` right before GELU/WHT64 preserves exact parity with the unfused FP16 pipeline (restoring borderline confidence detections such as 4K `tree` IoU from `0.790` back to `0.971`).

### 4. MIOpen-Free FPN Necks & Head Attention Optimizations
- **FPN Conv3x3 ([`vision_ops.hip`](../kernels/vision_ops.hip)):** Replaced MIOpen completely with `dconv_2x2` (pre-packed `hipBLASLt` GEMM + unshuffle), `1×1` `hipBLASLt` GEMMs, and striped `3×3` `im2col + hipBLASLt`. Using zero-division 3D grids `(W+31)/32, h_c, C` and writing single-strip layers (`y0 == 0 && h_c == H`, such as `72×72`) directly to `y_chw` halved FPN neck overhead (`~45 ms` in Phase 2/3 → **`~25.8 ms`** dual FPN / **`~12.0 ms`** PVS-only neck).
- **Three-Way `halo_mha_f16` & Separable Box-RPB ([`head_ops.hip`](../kernels/head_ops.hip), [`pcs_engine.hip`](../kernels/pcs_engine.hip)):**
  - Dispatches WMMA FlashAttention-2 (`exp2f` + `uint4`) for long sequences (`Sq >= 64, Sk >= 64`), Split-K cooperative reduction for short queries (`Sq <= 32`), and low-register scalar fallback otherwise.
  - Cross-attention in the 6 DETR decoder layers adds separable `rpb_y + rpb_x` relative positional biases on the fly inside the attention kernel (`halo_mha_f16_sep_rpb`), deleting the `33.3 MB` `rpb_bias_f32` materialization kernel and cutting `pcs_decode_5masks` from `64.431 ms` to **`47.298 ms`** (faster than PyTorch FP16's `50.356 ms`).

### 5. HIP Graph Capture (`vit_engine.hip`, `pcs_engine.hip`)
- After 1 eager warmup pass (which initializes `hipBLASLt` heuristics), both `run_vit_trunk` (all 32 ViT blocks + HWC→CHW transpose) and `run_clip_layers` (24 CLIP text encoder blocks) are captured on a private `hipStreamNonBlocking` stream into `hipGraphExec_t`.
- Eliminates hundreds of per-layer kernel launch overheads per inference (`vit_trunk_only`: `208.178 → 198.276 ms`; `pcs_encode_text`: `13.727 → 11.030 ms`).

### 6. 4K Crop Post-Processing, Cached Guided Filter & Rust Lock-Splitting
- **GPU BBox Crop (`vision_ops.hip`, `pvs_engine.hip`, `pcs_engine.hip`):** `halo_pvs_decode_dev` and `halo_pcs_decode_dev` keep `288×288` mask logits on the GPU. `find_bbox_288_kernel` computes each object's bounding box on device so bilinear upsampling, guided filtering, thresholding, and D2H copy operate only on that padded object crop instead of full 4K (`3840×2563`) arrays.
- **Per-Session Guided Filter Cache + Box Filter (`vision_ops.hip`):** `HaloGfCache` computes and caches full-image luma (`I`), box-mean (`mI`), and variance (`varI`) once per session, while `box_horiz_kernel` (LDS halo staging) and `box_vert_kernel` (32-row coalesced sliding window) cut full-4K guided filtering from `10.679 ms` to **`7.194 ms`** (median).
- **Word-at-a-Time Crop RLE & Mutex Release (`rle.rs`, `session.rs`):** `encode_rle_crop` jumps over blank crop margins analytically and packs runs 8 pixels (`u64`) at a time, executing in Rust **after** releasing the GPU mutex (`*_unlocked`) with `target-cpu=znver5`.
- **Measured 4K HTTP impact (Phase 3 → Phase 4):**
  - 4K 1-pt multimask (3 full-res masks, raw): `36.570 ms` → **`3.926 ms`** (**9.31× faster**)
  - 4K 3-pt single mask (with guided filter): `25.992 ms` → **`4.555 ms`** (**5.71× faster**)
  - 4K `"tree"` text detect (`43` objects + guided filter + RLE): `275.936 ms` → **`108.526 ms`** warm / **`108.603 ms`** cold (**2.54×–3.10× faster**)

---

## Overall Progression & Quality Parity Summary

### End-to-End Speedup Summary (Strix Halo, `w4a4_convrot` g64)

| Benchmark | ROCm PyTorch `2.15.0` (in-process) | `sam31-halo` Phase 3 | `sam31-halo` Phase 4 | Total Gain vs. PyTorch |
|---|---:|---:|---:|---|
| ViT trunk (`1008×1008`) | `303.78 – 336.16 ms` | `208.18 ms` | **`198.28 ms`** | **1.53× – 1.70×** |
| ViT + Dual FPN necks | `340.93 – 369.97 ms` | `253.51 ms` | **`224.05 ms`** | **1.52× – 1.65×** |
| PVS 1-pt mm decode (kernel) | `5.87 – 6.30 ms` | `2.17 ms` | **`2.19 ms`** | **2.7× – 2.9×** |
| PCS DETR + seg (`5` masks, kernel) | `50.36 – 53.16 ms` | `64.43 ms` | **`47.30 ms`** | **1.06× – 1.12×** |
| HTTP click → full-res mask, raw (mean) | — | `10.86 ms` | **`3.91 ms`** | **2.77×** vs. Phase 3 |
| HTTP click → full-res mask, GF (mean) | — | `22.82 ms` | **`10.88 ms`** | **2.10×** vs. Phase 3 |
| 2K/4K ROI refine | `427 – 434 ms` | `287.33 ms` (HTTP) | **`278.37 ms`** (HTTP) | **~1.54×** |
| HTTP text detect, cached (mean) | — | `104.51 ms` | **`69.65 ms`** | **1.50×** vs. Phase 3 |

### Verified Mask IoU Parity vs. FP16 PyTorch Golden

Evaluated across `1800×1200`, 2K (`2560×1707`), and 4K (`3840×2563`) images (`bench/phase4_hip_parity.json`, `bench/phase4_results.json`):

| Evaluation Layer | PVS Mean (Min) | ROI Refine Mean (Min) | PCS Mean (Min) | WS vs. REST |
|---|---|---|---|---|
| Pure C++/HIP (`test_pvs_pcs`) | `0.99276` (`0.98319`) | `0.99167` (`0.98062`) | `0.98747` (`0.96234`) | — |
| Full HTTP + WebSocket Stack | `0.98876` (`0.97857`) | `0.99296` (`0.98528`) | `0.98725` (`0.96219`) | **`1.0`** |

Detailed phase logs and raw benchmark JSONs live in [`bench/`](../bench/):
[Phase 1 Report](../bench/phase1_report.md) · [Phase 2 Report](../bench/phase2_report.md) · [Phase 3 Report](../bench/phase3_report.md) · [Phase 4 Report](../bench/phase4_report.md)
