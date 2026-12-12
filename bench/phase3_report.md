# Phase 3 Report — Native HIP Heads + Rust REST/WebSocket Service

Target: AMD Ryzen AI MAX+ 395 / Radeon 8060S (`gfx1151`, 40 CUs, 64 GB unified LPDDR5X), ROCm 10.2 / HIP 7.17.
Vision model: `sam3.1_vision_w4a4_convrot.safetensors` (ConvRot W4A4, group size 64). PVS/PCS heads: FP16.

## 1. Native HIP PVS / PCS heads (`test_pvs_pcs --bench`, `rocm102-min:gfx1151`)

| Stage | Latency |
|---|---|
| `pvs_prepare` (per image) | 0.399 ms |
| `pvs_decode_1pt_mm` (1 click, 3 masks) | 2.171 ms |
| `pvs_decode_3pt` | 2.232 ms |
| `pcs_encode_text` (CLIP text, cacheable) | 13.727 ms |
| `pcs_decode_5masks` (DETR decoder + pixel decoder) | 64.431 ms |

Kernel-level fixes in this phase: `rpb_in` buffer sized for both `dy`/`dx` box-RPB terms, removal of all in-place
`A == C` GEMM aliasing, on-GPU reference box update, and a three-way `halo_mha_f16`
(WMMA FlashAttention-2 for long sequences, split-K for short queries, low-register scalar fallback).

## 2. Pure C++/HIP parity vs FP16 PyTorch golden (`bench/phase3_hip_parity.json`)

| Task | Mean IoU | Min IoU |
|---|---|---|
| PVS (9 prompts: 1-pt, 3-pt, box × 3 images) | 0.99254 | 0.98058 |
| ROI refine (3 prompts) | 0.99013 | 0.97631 |
| PCS text (9 prompts) | 0.98169 | 0.91898 (`tree`) |

## 3. Docker service

- Image `sam31-halo:gfx1151`: **1.01 GB** (based on `rocm102-min:gfx1151`); server binary **5.9 MB**
  (Rust `axum` + statically linked `libhalo_sam.a`; dynamic deps only on `libamdhip64` / `libhipblaslt` in `/opt/rocm-min/lib`).
- Rust unit test `tokenizer::tests::test_clip_reference_tokens` (10 CLIP BPE reference strings): passed.

## 4. End-to-end REST + WebSocket results (`bench/test_server_e2e.py` → `bench/phase3_results.json`)

Run against a temporary container on `127.0.0.1:18080`. Images: `truck.jpg` (1800×1200),
`cat_unsplash_2k.jpg` (2560×1707), `landscape_4k.jpg` (3840×2563). Masks are returned at full image resolution.

Functional checks (all passed): `/health`; session create via multipart, JSON base64 and raw bytes;
`DELETE` + 404 after delete; session segment (1-pt multimask, 3-pt, box, RLE + PNG output, guided filter on/off, ROI refine);
session detect (9 prompts, cold + cached text); one-shot `/v1/segment` and `/v1/detect`;
WebSocket binary upload → `load_image` → `segment` → `detect` → `close`.

### Parity vs FP16 golden (through the full HTTP stack)

| Task | Mean IoU | Min IoU |
|---|---|---|
| PVS | 0.98821 | 0.97752 (`mountain_1pt`, 4K) |
| ROI refine | 0.99078 | 0.97907 |
| PCS text | 0.98568 | 0.94953 (`nose`) |
| WebSocket vs REST (same prompt) | 1.0 | — |

PVS parity through the server is slightly below the engine-only number (0.98821 vs 0.99254). The likely cause is that the
server returns thresholded full-resolution binary masks while the engine-only harness compared upsampled logits; this has not
been isolated further.

### Latency (server-side unless marked RTT)

| Operation | Latency |
|---|---|
| Create session (image upload + decode + ViT encode + PVS prepare + PCS FPN copy), multipart RTT | 232.809 ms |
| Session encode, 1800×1200 / 2560×1707 / 3840×2563 | 244.453 / 287.182 / 272.221 ms |
| PVS segment, no guided filter (mean of 9) | 10.86 ms |
| PVS segment, with guided filter (mean of 9) | 22.816 ms |
| PVS ROI refine (mean of 3) | 287.328 ms |
| PCS detect, first use of prompt (mean of 9) | 124.83 ms |
| PCS detect, cached prompt (mean of 9) | 104.513 ms |
| One-shot `/v1/segment` RTT (1800×1200) | 299.523 ms |
| One-shot `/v1/detect` RTT (1800×1200) | 296.528 ms |
| WebSocket `load_image` RTT (2K) | 285.739 ms |
| WebSocket segment RTT (2K, no filter / guided filter) | 8.771 / 24.179 ms |
| WebSocket detect RTT (2K) | 66.692 ms |

Single-mask clicks (3-pt / box) run at 4.2–9.4 ms server-side including full-resolution RLE encoding; the 1-pt
multimask case returns three full-resolution masks and costs 5.5 ms (1800×1200) to 36.6 ms (4K).
PCS cost scales with detection count (`tree` on 4K: 44 detections, 275.936 ms cached).

## 5. Changes made during E2E testing

- ROI refine no longer silently skips when the coarse mask covers most of the frame.
- Default `max_dets` raised from 32 to 100; at 32, `tree` on the 4K landscape was truncated (IoU 0.691 → 0.97079).
- Golden generation in the PyTorch harness requires `MIOPEN_DEBUG_CONV_WINOGRAD=0` (MIOpen Winograd kernel exceeds
  `gfx1151` dispatch limits). This affects only the test harness, not the service.

## 6. Known limitations

- ROI refine re-runs the full ViT on the crop (~287 ms); it is opt-in.
- Single GPU mutex: requests are serialized.
- The Rust unit test was last run before the final two constant-only edits to `session.rs`; the image was rebuilt successfully after them.
