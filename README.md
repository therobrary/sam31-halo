# sam31-halo

A fast, standalone inference engine for Meta **SAM 3.1** on AMD **Strix Halo** (`gfx1151`, Radeon 8060S). Built in **Rust** and custom **HIP kernels** with zero Python, PyTorch, or MIOpen at runtime.

Designed for interactive clickable segmentation (PVS) and open-vocabulary text detection (PCS) on **2K and 4K images**.

## At a Glance

Measured on an AMD Ryzen AI MAX+ 395 / Radeon 8060S (`gfx1151`, ROCm `10.2.0`) against eager `rocm/pytorch:2.15.0` (`facebookresearch/sam3`):

| Benchmark | Stock ROCm PyTorch | `sam31-halo` | Notes |
|---|---:|---:|---|
| Image encode (ViT + Dual FPN, `1008×1008`) | `341 – 370 ms` | **`224 ms`** | **`1.5× – 1.7×` faster** (`198 ms` trunk alone) |
| Interactive click → full-res mask | — | **`3.9 ms`** *(no filter)* / **`10.9 ms`** *(4K GF)* | `2.19 ms` kernel vs. `5.9 ms` PyTorch; `5.0 ms` WebSocket 2K RTT |
| 4K multi-object text detection (`~5` items) | ~`600 – 900 ms` *(est. E2E)* | **`~340 ms`** total (`~70 ms` warm detect) | `47.3 ms` DETR+seg kernel vs. `50.4 ms` PyTorch; 43-item 4K `"tree"` = `108.5 ms` |
| 2K/4K two-stage ROI refine | `427 – 434 ms` | **`278 ms`** (full HTTP) | Opt-in extra 2K/4K detail |
| Container & runtime weights | `26.7 GB` / `3.50 GB` | **`1.01 GB`** / **`272 MB`–`1.01 GB`** | **`~26×` smaller image**, `272 MB` for PVS-only |
| `gfx1151` stability | Needs `MIOPEN_DEBUG_CONV_WINOGRAD=0` | Works out of the box | No MIOpen used |

**Quality vs. FP16 PyTorch** (through the full HTTP/WebSocket stack across 1800p, 2K, and 4K images):
**`0.989`** PVS IoU · **`0.993`** ROI refine IoU · **`0.987`** PCS text IoU · **`1.0`** WebSocket vs. REST parity.

## How It Gets This Fast

1. **W4A4 ConvRot Quantization (`g=64`):** Rotates ViT activations/weights with a 64-point Walsh-Hadamard transform and packs them into signed INT4 (`v_wmma_i32_16x16x16_iu4_w32`), keeping FPN necks and heads in FP16 for accuracy.
2. **Fused HIP Kernels & Pre-RoPE FlashAttention:** Fuses LayerNorm/GELU/Attention directly into `WHT64 + INT4` registers—eliminating large memory round-trips—and uses `exp2f()` + `uint4` FlashAttention with on-the-fly relative positional biases.
3. **Zero MIOpen Overhead:** Replaces PyTorch/MIOpen FPN convolutions with `hipBLASLt` GEMMs + direct-write 3D im2col grids.
4. **HIP Graph Capture:** Captures both the 32-layer ViT trunk and 24-layer CLIP text encoder into GPU graphs after warmup.
5. **4K GPU Crop Post-Processing & Rust Serving:** Finds each mask's bounding box on GPU, caches 4K guided-filter stats per session, encodes RLE at 8 pixels per word outside the GPU lock, and serves REST + WebSocket from a `5.9 MB` Rust binary.

See **[docs/OPTIMIZATIONS.md](docs/OPTIMIZATIONS.md)** for the full technical deep dive and per-kernel benchmarks.

## Quick Start

1. **Download the weights** from [`robrary/sam3.1-w4a4-hybrid-halo`](https://huggingface.co/robrary/sam3.1-w4a4-hybrid-halo):

```bash
hf download robrary/sam3.1-w4a4-hybrid-halo --local-dir ./models
```

2. **Build and start the server** (requires `/dev/kfd`, `/dev/dri`, and `rocm102-min:gfx1151`):

```bash
docker build -t sam31-halo:gfx1151 .
docker run -d --name sam31-halo --restart unless-stopped \
  --device=/dev/kfd --device=/dev/dri \
  -p 8080:8080 -v $(pwd)/models:/models:ro sam31-halo:gfx1151
```

3. **Segment an image** (encode once, click or prompt as many times as needed):

```bash
SID=$(curl -s -F image=@photo.jpg http://localhost:8080/v1/sessions | jq -r .session_id)

# Click segmentation
curl -s http://localhost:8080/v1/sessions/$SID/segment \
  -H 'Content-Type: application/json' \
  -d '{"points": [[0.52, 0.50]], "labels": [1]}'

# Text detection
curl -s http://localhost:8080/v1/sessions/$SID/detect \
  -H 'Content-Type: application/json' \
  -d '{"prompt": "cat", "threshold": 0.5}'
```

Full REST, WebSocket (`/v1/ws`), and Docker configuration docs: **[docs/API.md](docs/API.md)**.

## Documentation & Repository Layout

- **[docs/OPTIMIZATIONS.md](docs/OPTIMIZATIONS.md)** — Architecture, hardware tuning, and how each optimization contributed to the speedup.
- **[docs/API.md](docs/API.md)** — Complete REST & WebSocket API reference and deployment flags.
- **[bench/](bench/)** — Parity harnesses and phase reports ([Phase 1](bench/phase1_report.md) · [Phase 2](bench/phase2_report.md) · [Phase 3](bench/phase3_report.md) · [Phase 4](bench/phase4_report.md)).
- **`kernels/`** — Custom `gfx1151` HIP kernels and C ABI (`halo_sam.h`).
- **`server/`** — Rust `axum` REST + WebSocket service.
- **`quantize/`** — Offline ConvRot W4A4 / hybrid `.safetensors` exporter.

## Licensing

Original code, HIP kernels, quantization tooling, and benchmarks in this repository are licensed under the [Apache-2.0 License](LICENSE). Model weights derived from `facebook/sam3.1` are distributed separately under Meta's SAM License.
