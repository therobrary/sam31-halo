# SAM 3.1 on Strix Halo (`gfx1151`) — Phase 2 Report

Verified end-to-end C++/HIP ViT-H/14 + Dual-FPN vision engine (`libhalo_sam.a`) running natively inside `rocm102-min:gfx1151` (minimal ROCm container without PyTorch, Triton, or MIOpen) on `AMD Radeon 8060S Graphics` (`gfx1151`, 40 CUs, 64 GB LPDDR5X).

---

## 1. Deliverables Built & Verified (`kernels/`)

- [`halo_sam.h`](../kernels/halo_sam.h) — Public C ABI for all custom kernels, `HaloSamVisionEngine`, and zero-allocation per-frame inference (`halo_vision_create`, `halo_vision_encode_rgb_u8`, `halo_fast_guided_filter_u8`).
- [`fused_hadamard_q4.hip`](../kernels/fused_hadamard_q4.hip) — Kernel 1: Wave32-shuffle 64-point Walsh-Hadamard transform (`H_64`) fused with `LayerNorm (eps=1e-5)` or `GELU` plus per-group (`g=64`) dynamic symmetric INT4 activation quantization & nibble packing.
- [`w4a4_iu4_gemm.hip`](../kernels/w4a4_iu4_gemm.hip) — Kernel 2: Custom RDNA 3.5 `__builtin_amdgcn_wmma_i32_16x16x16_iu4_w32` double-buffered VGPR-prefetched GEMM with padded LDS (`LDS_ROW_BYTES=40`), per-group (`g=64`) dequant scaling, bias, and residual add, plus cached `hipBLASLt` FP16 wrapper for hybrid FP16 blocks and patch embed.
- [`rope_flash_attn.hip`](../kernels/rope_flash_attn.hip) — Kernel 3: Single-pass window-partition (`win=24`) / global (`win=0`) fused 2D-RoPE + `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32` FlashAttention-2 without materializing padded Q/K/V/attention matrices.
- [`vision_ops.hip`](../kernels/vision_ops.hip) — Kernel 4: Antialiased bilinear crop+resize+normalize from device `uint8` RGB (`2K`/`4K` to `1008×1008`), patch im2col, tiled `pos_embed`, transposed-conv2d (`dconv_2x2` via `hipBLASLt` + unshuffle + GELU), `conv_1x1`, striped `conv_3x3` (`im2col` + `hipBLASLt`), and `halo_fast_guided_filter_u8` for 4K edge-preserving mask refinement.
- [`vit_engine.hip`](../kernels/vit_engine.hip) — Standalone `safetensors` mmap loader + weight swizzler + full 32-block ViT-H/14 + Dual-FPN (`convs` PCS + `interactive_convs` PVS) execution engine with pre-allocated static device workspace.
- [`test_wmma_isa.hip`](../kernels/test_wmma_isa.hip), [`test_kernels.hip`](../kernels/test_kernels.hip), [`bench_vit_e2e.hip`](../kernels/bench_vit_e2e.hip) — ISA probe, standalone kernel parity/microbenchmark harnesses, and end-to-end CLI/feature dumper.

---

## 2. ISA & Kernel Microbenchmarks (`rocm102-min:gfx1151`)

| Verification Target | Metric / Parity | Latency (vs Reference) |
|---|---|---|
| `test_wmma_isa` (`iu4_w32`, `f16_w32`, `wht64_wave32`) | `0/256` INT4 mismatches; `max_err = 4.77e-7` | All 3 ISA tests passed |
| `fused_hadamard_q4` (`5184×1024`) | `ln_max_err = 0.0`, `gelu_max_err = 0.0` | `ln = 0.1026 ms`, `gelu = 0.0851 ms`, `wht = 0.0692 ms` |
| `fused_hadamard_q4` (`5184×4736`) | `ln_max_err = 0.0`, `gelu_max_err = 0.0` | `ln = 0.4327 ms`, `gelu = 0.6891 ms`, `wht = 0.4772 ms` |
| `w4a4_iu4_gemm` parity (`128×256×256`) | `max_abs_err = 4.88e-4`, `cos_sim = 1.00000000` | — |
| `w4a4_iu4_gemm` QKV `[5184×3072×1024]` | `50.14 TOPS` | `0.6504 ms` vs `0.8825 ms` `hipBLASLt` FP16 (**1.36×**) |
| `w4a4_iu4_gemm` Proj `[5184×1024×1024]` | `53.87 TOPS` | `0.2018 ms` vs `0.3650 ms` `hipBLASLt` FP16 (**1.81×**) |
| `w4a4_iu4_gemm` FC1 `[5184×4736×1024]` | `50.76 TOPS` | `0.9906 ms` vs `1.3766 ms` `hipBLASLt` FP16 (**1.39×**) |
| `w4a4_iu4_gemm` FC2 `[5184×1024×4736]` | `46.77 TOPS` | `1.0750 ms` vs `1.6975 ms` `hipBLASLt` FP16 (**1.58×**) |
| `rope_flash_attn` Window (`win=24`, `seq=576`) | `cos_sim = 0.99999995`, `max_err = 3.49e-5` | `1.0953 ms` (fused 2D-RoPE + window + attn) |
| `rope_flash_attn` Global (`win=0`, `seq=5184`) | `cos_sim = 0.99999996`, `max_err = 9.73e-6` | `8.6734 ms` (vs `9.285 ms` flash SDPA w/o RoPE) |

---

## 3. End-to-End Vision Latency inside `rocm102-min:gfx1151`

Comparison against Phase 1 warm PyTorch baselines (`310.26 ms` FP16 / `303.78 ms` BF16 ViT trunk; `369.97 ms` FP16 / `340.93 ms` BF16 ViT + Dual-FPN):

| Pipeline Stage | PyTorch FP16 (Phase 1) | HIP `w4a4_convrot` (`g=64`) | HIP `hybrid_w4a4_fp16global` (`g=64`) |
|---|---|---|---|
| **ViT Trunk Only** (incl. 4K resize) | `310.26 ms` | **`208.178 ms`** (min `192.545 ms`) — **1.49×** | **`208.514 ms`** (min `200.342 ms`) — **1.49×** |
| **ViT + PVS Neck** (3 scales) | — | **`232.376 ms`** (min `208.782 ms`) | **`228.530 ms`** (min `221.000 ms`) |
| **ViT + Dual FPN** (PVS + PCS, 6 tensors) | `369.97 ms` | **`253.514 ms`** (min `240.385 ms`) — **1.46×** | **`248.785 ms`** (min `242.624 ms`) — **1.49×** |
| **Fast Guided Filter (`3840×2563`)** | — | **`10.679 ms`** (min `10.311 ms`) | (same kernel) |

---

## 4. End-to-End Parity vs Phase 1 & FP16 Golden (`bench/phase2_results.json`)

Evaluated across all 3 high-res test images (`truck.jpg` 1800×1200, `cat_unsplash_2k.jpg` 2560×1707, `landscape_4k.jpg` 3840×2563):

### Feature Cosine Similarity (All 6 Dual-FPN Tensors)

| FPN Tensor | `w4a4_convrot` (`hip` vs `FP16`) | `w4a4_convrot` (`pyQ` vs `FP16`) | `hybrid` (`hip` vs `FP16`) | `hybrid` (`pyQ` vs `FP16`) |
|---|---|---|---|---|
| `pcs_fpn_0` (`288×288`) | `0.987665` | `0.987796` | `0.989156` | `0.989306` |
| `pcs_fpn_1` (`144×144`) | `0.952698` | `0.953099` | `0.956778` | `0.957373` |
| `pcs_fpn_2` (`72×72`) | `0.948330` | `0.949543` | `0.951091` | `0.951375` |
| `pvs_fpn_0` (`288×288`) | `0.970714` | `0.971208` | `0.973613` | `0.973959` |
| `pvs_fpn_1` (`144×144`) | `0.933258` | `0.934347` | `0.938336` | `0.939628` |
| `pvs_fpn_2` (`72×72`) | `0.948225` | `0.949467` | `0.951517` | `0.952927` |
| **Max lag vs PyTorch W4A4** | **`0.002359`** | — | **`0.003608`** | — |

### End-to-End Mask IoU (C++/HIP FPN Features Injected into PVS + PCS Heads)

| Variant | PVS Mean IoU (Min) | Full-Canvas ROI Mean IoU (Min) | PCS Union Mean IoU (Min) |
|---|---|---|---|
| **`w4a4_convrot` (`g=64`)** | **`0.99209`** (`0.98479`) | **`0.99337`** (`0.98588`) | **`0.98743`** (`0.96490`) |
| **`hybrid_w4a4_fp16global` (`g=64`)** | **`0.99226`** (`0.98070`) | **`0.99108`** (`0.97877`) | **`0.96836`** (`0.78967`) |

> **Key alignment notes:**
> 1. Adding antialiased triangle downsampling (`support = max(scale, 1.0)`) to `crop_resize_norm_rgb_u8_kernel` and aligning `LayerNorm eps=1e-5` eliminated a `-0.02` FPN cosine drop on 2K/4K images vs `torchvision.transforms.v2.Resize(antialias=True)`.
> 2. Small `0.93–0.989` differences between `hip` and `pyQ` match PyTorch's own sensitivity when casting per-group `scale_a` to FP16 across 128 chained INT4 layers; `hip` tracks FP16 golden within `<= 0.0036` cosine of PyTorch W4A4 on every feature scale.
