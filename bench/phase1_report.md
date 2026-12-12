# Phase 1 Report: SAM 3.1 on AMD Strix Halo (`gfx1151`)

Target host: `library` (AMD Ryzen AI Max+ 395 / Radeon 8060S `gfx1151`, 40 CUs, 2.9 GHz peak, 64 GB LPDDR5X-8000 unified memory, TrueNAS Linux `6.18.52`, ROCm `10.2.0` / HIP `7.17` / PyTorch `2.15.0` / Triton `3.9.0`).

---

## 1. Checkpoint Inventory & Architecture Mapping (`facebook/sam3.1`)

Inspected from `sam3.1_multiplex.pt` (`3,502,755,717` bytes, `874,365,676` parameters across `1,623` tensors):

| Module Bucket | Params (M) | Tensors | FP16 Size (MB) | Role in `sam31-halo` |
| --- | ---: | ---: | ---: | --- |
| `vision_vit_blocks` (32L ViT-H/14) | 446.222 | 416 | 851.10 | **Shared Vision Backbone** (`W4A4 ConvRot` / `Hybrid`) |
| `vision_backbone_stem_pos` | 15.094 | 40 | 28.79 | PatchEmbed + PosEmbed (**FP16**) |
| `vision_fpn_neck` (`convs` + `interactive_convs`) | 6.950 | 18 | 13.26 | PCS + PVS FPN necks (**FP16**; `propagation_convs` dropped) |
| `pvs_prompt_encoder` + `pvs_mask_decoder` | 8.315 | 273 | 15.86 | **PVS clickable head** (`interactive_sam_*`, **FP16**) |
| `pcs_clip_text_encoder` | 353.725 | 295 | 674.68 | **PCS text encoder** (**FP16**, prompt-cached) |
| `pcs_geometry` + `detr` + `seg_head` + `scoring` | 32.746 | 397 | 62.46 | **PCS DETR + mask head** (**FP16**) |
| Video-only (`memory_modules`, `obj_ptr`, `tracker_other`) | 11.314 | 184 | 21.58 | Dropped for single-image engine |

Key `sam3.1_multiplex.pt` wiring discoveries verified against `facebookresearch/sam3`:
- **Dual-neck single-image mapping:** `detector.backbone.vision_backbone.interactive_convs.*` feeds PVS (`sam2_convs`), `tracker.model.interactive_sam_prompt_encoder.*` + `tracker.model.interactive_sam_mask_decoder.*` implement clickable PVS, and `tracker.model.interactivity_no_mem_embed` maps to `no_mem_embed`.
- **PVS dense `mask_input_size`:** `288×288` (4× the `72×72` ViT feature grid for `1008 / 14 = 72`), **not** `256×256` as in SAM 1/2.
- **ViT-H/14 linear geometry:** `128` linear weights (`32` blocks × `{qkv [3072,1024], proj [1024,1024], fc1 [4736,1024], fc2 [1024,4736]}`). Every `in_features` is divisible by `64` and `128`, and all dimensions are 16-aligned for wave32 WMMA.
- **`complex64` RoPE buffers:** `freqs_cis` buffers are stored as `float32` real-view `[..., 2]` via `torch.view_as_real` for `.safetensors` compatibility.

---

## 2. Tuned ROCm 10.2 Reference Baseline (`library` GPU)

Environment: `ROCBLAS_USE_HIPBLASLT=1`, `HSA_USE_SVM=0`, `MIOPEN_DEBUG_CONV_WINOGRAD=0`.

### ROCm / PyTorch Runtime Findings on `gfx1151`
1. **MIOpen Winograd bug:** Stock `F.conv2d` in FP16/BF16 on FPN `288×288` feature maps crashed with `HSA_STATUS_ERROR_INVALID_DISPATCH_PARAMETERS` in `miopenSp3AsmConvFury_v2_4_1_gfx11_1536vgprs_fp16_fp16acc_f2x3_c32_stride1` (`workgroup=[384,1,1], group_seg_size=65536`). Setting `MIOPEN_DEBUG_CONV_WINOGRAD=0` avoids the invalid solver (our Phase 2 HIP engine replaces MIOpen convs entirely).
2. **SDPA backends:** Both `FLASH_ATTENTION` and `EFFICIENT_ATTENTION` are natively supported and **~8× faster** than `MATH`:
   - Windowed `S=576, H=16, D=64` (FP16): `0.134 ms` (efficient) / `0.225 ms` (flash) vs `0.995 ms` (math).
   - Global `S=5184, H=16, D=64` (FP16): `9.285 ms` (flash) / `9.430 ms` (efficient) vs `74.194 ms` (math).
3. **`hipBLASLt` toggle:** `ROCBLAS_USE_HIPBLASLT=1` improved pure-cast FP16 ViT trunk latency by ~4.6% (`310.26 ms` vs `325.34 ms` without the flag).
4. **Hardcoded `bfloat16` in `addmm_act`:** `sam3/perflib/fused.py` casts `fc1` inputs/weights to `bfloat16` even in FP16 runs, and `decoder.py`'s `forward_ffn` disables autocast.

### Component Latencies (`1008×1008` input, median of 10 runs after 3 warmups)

| Component | FP16 (ms) | BF16 (ms) | Notes |
| --- | ---: | ---: | --- |
| ViT-H/14 Trunk (autocast FP32→dtype) | 336.16 | 311.09 | Official Meta autocast path |
| ViT-H/14 Trunk (pure cast, no FP32 cast) | **310.26** | **303.78** | ~17 TFLOPS effective (~29% of 59.4 TFLOPS FP16 peak) |
| ViT Trunk + FPN Necks (`convs` + `sam2_convs`) | 369.97 | 340.93 | Includes dual FPN neck overhead |
| PVS Decode (`1-pt` / `3-pt` / `box`) | **5.87 / 4.27 / 4.21** | 6.30 / 4.53 / 4.65 | Cached FPN features |
| PCS CLIP Text Encoder (uncached) | 8.56 | 9.93 | Zero if prompt-cached |
| PCS DETR + Seg Head (cached text) | 50.36 | 53.16 | — |
| 2K/4K Two-Stage ROI Crop (end-to-end PyTorch) | 427–434 | — | Dominated by second `forward_image` pass |

---

## 3. ConvRot W4A4 Ablation & Verified Export Parity

### Key Finding: Per-Row vs. Per-Group Scaling
Applying a block Hadamard transform ($g \in \{64, 128\}$) with a **single per-row scale** across `K=1024/4736` allowed outlier groups to crush other groups' INT4 precision (`0.848` PVS / `0.870` PCS on `g=128`). Switching to **per-group scales** (`[out_features, in_features // group_size]` in `float16`) aligned 1:1 with the Hadamard block size lifted well-posed Mask IoU above **0.992–0.994**.

### Exported Modular `.safetensors` Artifacts (`format_version: "1.0"`)

| Artifact | Size (MB) | Quantized Linears | Group Size | Notes |
| --- | ---: | :---: | :---: | --- |
| `sam3.1_vision_w4a4_convrot.safetensors` | **263.89** | 128 | 64 | All 32 ViT blocks W4A4 + FP16 stem/necks |
| `sam3.1_vision_w4a4_convrot_g128.safetensors` | **257.27** | 128 | 128 | All 32 ViT blocks W4A4 (`g=128`) |
| `sam3.1_vision_hybrid_w4a4_fp16global.safetensors` | **341.74** | 112 | 64 | 28 windowed W4A4 + blocks `[7,15,23,31]` FP16 |
| `sam3.1_vision_hybrid_w4a4_fp16global_g128.safetensors` | **335.94** | 112 | 128 | 28 windowed W4A4 (`g=128`) + 4 global FP16 |
| `sam3.1_pvs_fp16.safetensors` | **8.05** | 0 | — | PVS `PromptEncoder` + `MaskDecoder` + `no_mem_embed` |
| `sam3.1_pcs_fp16.safetensors` | **737.13** | 0 | — | CLIP + `GeometryEncoder` + DETR + SegHead |

- **PVS-only runtime weights:** **~272 MB** (`w4a4_convrot` + `pvs_fp16`) or **~350 MB** (`hybrid` + `pvs_fp16`).
- **PVS + PCS runtime weights:** **~1,009 MB** (`w4a4_convrot`) or **~1,087 MB** (`hybrid`).

### Verified Mask IoU vs. FP16 Golden (`eval_quant_parity.py`)
Evaluated across `truck.jpg` (`1800×1200`), `cat_unsplash_2k.jpg` (`2560×1707`), and `landscape_4k.jpg` (`3840×2563`): 9 high-confidence PVS prompts (`1pt`, `3pt`, `box`), 3 native-resolution ROI crop passes, and 9 PCS text prompts (`truck`, `tire`, `person`, `cat`, `eye`, `nose`, `mountain`, `lake`, `tree`).

| Variant | PVS Mean / Min IoU | 4K ROI Mean / Min IoU | PCS Mean / Min IoU |
| --- | :---: | :---: | :---: |
| **`w4a4_convrot_g64`** *(all 32 blocks, `g=64`)* | **0.99339** / **0.98791** | **0.99003** / **0.97934** | 0.97205 / 0.82478 |
| `w4a4_convrot_g128` *(all 32 blocks, `g=128`)* | 0.99244 / 0.98384 | 0.95695 / 0.87675 | 0.97994 / 0.91513 |
| **`hybrid_w4a4_fp16global_g64`** *(28 W4A4 + 4 global FP16)* | **0.99337** / 0.98364 | 0.95369 / 0.86607 | **0.98782** / **0.95832** |
| `hybrid_w4a4_fp16global_g128` *(28 W4A4 + 4 global FP16)* | **0.99373** / 0.98627 | 0.95750 / 0.87772 | 0.98469 / 0.95473 |

---

## 4. Phase 2 Kernel & Engine Contract

Based on the verified parity and `gfx1151` measurements:
1. **Default Vision Quant:** `g=64` Per-Group ConvRot W4A4 (`w4a4_convrot_g64` for maximum PVS + 4K ROI speed & **0.9934 PVS / 0.9900 ROI** IoU; `hybrid_w4a4_fp16global_g64` when prioritizing dense multi-instance PCS text prompts at **0.9878 PCS** IoU). Both share the exact same runtime kernel ABI (`quant_config.json` v1.0).
2. **`gfx1151` Hardware Alignment (`g=64`):** `64` elements per wave32 = `2` elements/lane, meaning the online Regular Hadamard Transform executes in **registers via 6 `__shfl_xor` steps** (zero LDS bank conflicts), followed by `4` `v_wmma_i32_16x16x16_iu4` instructions per group (`1024 ops/clk/CU` = **118.8 TOPS** peak) with 1 FP32 FMA rescale per group.
3. **Phase 2 Kernel Targets (to beat the `310 ms` PyTorch ViT baseline):**
   - `w4a4_iu4_gemm.hip`: Wave32 `v_wmma_i32_16x16x16_iu4` GEMM with startup-swizzled nibbles and per-group `[N, K//64]` rescaling.
   - `fused_hadamard_q4.hip`: Fused `LayerNorm + WHT64 + INT4 quant` and `Bias + GELU + WHT64 + INT4 quant`.
   - `rope_flash_attn.hip`: Fused `2D-RoPE + FlashAttention` (`v_wmma_f32_16x16x16_f16`) for windowed (`576`) and global (`5184`) layers.
   - `vision_ops.hip`: GPU image resize/ROI crop, FPN/MaskDecoder ops (no MIOpen Winograd dependency), guided edge snap, and HIP Graph capture for PVS click decode (`<3 ms` target).
