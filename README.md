# sam31-halo

Fast, standalone **Rust + custom `gfx1151` HIP** inference service for Meta **SAM 3.1** on AMD Strix Halo
(Ryzen AI MAX+ 395 / Radeon 8060S), built for high-resolution (2K/4K) clickable segmentation (PVS) and
open-vocabulary text prompting (PCS). No Python or PyTorch at runtime.

## Architecture

```
image ──► ViT encoder (W4A4 ConvRot, WMMA iu4 GEMMs, fused RoPE flash-attn) ──► FPN features (cached per session)
                                                                              ├─► PVS head (FP16 HIP): clicks / boxes ─► mask ─► optional 4K guided filter / ROI refine
                                                                              └─► PCS head (FP16 HIP): CLIP text ─► detections + masks
Rust axum server: REST + WebSocket, LRU session cache, cached text embeddings, RLE / PNG masks
```

- `kernels/` — HIP kernels and C ABI (`halo_sam.h`) built into `libhalo_sam.a`.
- `server/` — Rust `axum` service (FFI, CLIP BPE tokenizer, sessions, RLE/PNG encoding).
- `quantize/` — offline ConvRot W4A4 / hybrid exporter producing modular `.safetensors`.
- `bench/` — FP16 baselines, parity and E2E benchmarks, phase reports.

## Performance (Strix Halo, `w4a4_convrot` g64)

| Metric | Result |
|---|---|
| ViT trunk only (median) | 198.276 ms |
| Session create (upload + encode), multipart RTT | 229.856 ms |
| Click → mask, no filter (mean, full-res) | 3.914 ms |
| Click → mask, 4K guided filter (mean) | 10.884 ms |
| WebSocket click RTT (2K, raw / guided filter) | 5.025 / 11.443 ms |
| ROI refine (opt-in) | 278.370 ms |
| Text detect, cached prompt (mean) | 69.646 ms |

Quality vs FP16 PyTorch, mask IoU through the full HTTP stack:

| Task | Mean | Min |
|---|---|---|
| Clicks (PVS) | 0.98876 | 0.97857 |
| ROI refine | 0.99296 | 0.98528 |
| Text (PCS) | 0.98725 | 0.96219 |

### Comparison vs. Standard ROCm PyTorch

Benchmarked on the same Strix Halo machine (`library`, Radeon 8060S `gfx1151`, ROCm `10.2.0`) against the standard **PyTorch `2.15.0` eager baseline** (`facebookresearch/sam3`, Flash/Efficient SDPA, `ROCBLAS_USE_HIPBLASLT=1`, `HSA_USE_SVM=0`, `MIOPEN_DEBUG_CONV_WINOGRAD=0`):

| Metric | ROCm PyTorch (`facebook/sam3.1`) | `sam31-halo` | Delta |
|---|---:|---:|---|
| ViT-H/14 trunk (`1008×1008`) | `336.16 ms` FP16 autocast / `310.26 ms` FP16 pure cast / `303.78 ms` BF16 | **`198.28 ms`** median (min `196.60 ms`) | **1.53× – 1.70× faster** |
| ViT + Dual FPN necks | `369.97 ms` FP16 / `340.93 ms` BF16 | **`224.05 ms`** (`w4a4_convrot`, min `222.92 ms`) | **1.52× – 1.65× faster** |
| PVS click decode, 1-pt multimask (kernel) | `5.87 ms` FP16 / `6.30 ms` BF16 | **`2.19 ms`** | **2.7× – 2.9× faster** |
| PVS click decode, 3-pt (kernel) | `4.27 ms` FP16 / `4.53 ms` BF16 | **`2.27 ms`** | **1.9× – 2.0× faster** |
| 2K/4K two-stage ROI refine (E2E) | `427 – 434 ms` (in-process) | **`278.37 ms`** mean (HTTP) | **~1.54× faster** |
| PCS CLIP text encode (uncached) | **`8.56 ms`** FP16 / `9.93 ms` BF16 | `11.03 ms` (`0 ms` cached) | PyTorch 1.29× faster cold |
| PCS DETR + seg head (cached text) | `50.36 ms` FP16 / `53.16 ms` BF16 | **`47.30 ms`** (`5` masks) | **`1.06× – 1.12× faster`** |
| Docker image size | `26.7 GB` (`rocm/pytorch`) | **`1.01 GB`** | **~26× smaller** |
| Runtime weights | `3.50 GB` (`sam3.1_multiplex.pt`) | **`272 MB`** (PVS) / **`1.01 GB`** (PVS+PCS) | **3.5× – 12.9× smaller** |
| `gfx1151` MIOpen stability | Crashes unless `MIOPEN_DEBUG_CONV_WINOGRAD=0` | No MIOpen used | Zero workaround |

*Baseline scope note: compares against eager in-process ROCm PyTorch (not `torch.compile`, ONNX Runtime/MIGraphX, or a Python HTTP server wrapper); `sam31-halo` ROI latency includes full HTTP round-trip and RLE encoding.*

Details: [bench/phase1_report.md](bench/phase1_report.md), [bench/phase2_report.md](bench/phase2_report.md), [bench/phase3_report.md](bench/phase3_report.md), [bench/phase4_report.md](bench/phase4_report.md).

## Model weights

The service expects these files in the model directory (default `/models`):

```
sam3.1_vision_w4a4_convrot.safetensors      # or sam3.1_vision_hybrid_w4a4_fp16global.safetensors
sam3.1_pvs_fp16.safetensors
sam3.1_pcs_fp16.safetensors                 # only if PCS enabled
merges.txt                                  # CLIP BPE merges, only if PCS enabled
```

The quantized weights are hosted on Hugging Face at [`robrary/sam3.1-w4a4-hybrid-halo`](https://huggingface.co/robrary/sam3.1-w4a4-hybrid-halo):

```bash
hf download robrary/sam3.1-w4a4-hybrid-halo --local-dir ./models
```

You can also regenerate them locally from Meta's checkpoint with `quantize/`.

## Running

Requires an AMD `gfx1151` GPU, `/dev/kfd` + `/dev/dri`, and the `rocm102-min:gfx1151` base image.

```bash
docker build -t sam31-halo:gfx1151 .

# compose (edit HALO_HOST_MODEL_DIR or use the default path)
HALO_HOST_MODEL_DIR=/path/to/models docker compose up -d

# or plain docker
docker run -d --name sam31-halo --device=/dev/kfd --device=/dev/dri \
  -p 8080:8080 -v /path/to/models:/models:ro sam31-halo:gfx1151
```

| Env var | Default | Meaning |
|---|---|---|
| `HALO_MODEL_DIR` | `/models` | Weight directory |
| `HALO_VISION_MODEL` | `sam3.1_vision_w4a4_convrot.safetensors` | Vision checkpoint file |
| `HALO_PORT` | `8080` | Listen port |
| `HALO_MAX_SESSIONS` | `4` | LRU session cache size |
| `HALO_ENABLE_PCS` | `1` | Load text-prompt head |
| `RUST_LOG` | `sam31_halo=info` | Log level |

## API

Coordinates are normalized `[0,1]` by default; send `"coordinate_mode": "pixel"` to use pixels.
Masks are returned at full image resolution as COCO-style uncompressed RLE (`{"size":[h,w],"counts":[...]}`,
starting with background) or PNG (`"mask_format": "png"`).

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Status and loaded model |
| `POST` | `/v1/sessions[?mode=pvs\|pcs\|both]` | Upload image (multipart `image`, raw bytes, or JSON `image_base64`) and encode |
| `DELETE` | `/v1/sessions/{id}` | Free session |
| `POST` | `/v1/sessions/{id}/segment` | Click / box segmentation |
| `POST` | `/v1/sessions/{id}/detect` | Text-prompt detection |
| `POST` | `/v1/segment`, `/v1/detect` | One-shot (JSON with `image_base64` + params) |
| `GET` | `/v1/ws` | WebSocket |

```bash
SID=$(curl -s -F image=@photo.jpg http://localhost:8080/v1/sessions | jq -r .session_id)

curl -s http://localhost:8080/v1/sessions/$SID/segment -H 'Content-Type: application/json' -d '{
  "points": [[0.52, 0.50], [0.10, 0.15]], "labels": [1, 0],
  "guided_filter": true, "roi_refine": false, "mask_format": "rle"}'

curl -s http://localhost:8080/v1/sessions/$SID/detect -H 'Content-Type: application/json' -d '{
  "prompt": "cat", "threshold": 0.5, "max_dets": 100}'
```

Segment params: `points`, `labels` (1 = positive, 0 = negative; default all 1), `box_xyxy`, `multimask`
(default true for a single click), `guided_filter` (default true), `roi_refine` (default false), `threshold`, `mask_format`.
Detect params: `prompt`, `threshold` (default 0.5), `max_dets` (default 100), `guided_filter`, `mask_format`.

WebSocket (`/v1/ws`): send a binary frame with the image bytes, then JSON commands. An optional `id` is echoed back.

```json
{"id": 1, "type": "load_image", "mode": "both"}
{"id": 2, "type": "segment", "points": [[0.5, 0.5]], "labels": [1]}
{"id": 3, "type": "detect", "prompt": "cat"}
{"id": 4, "type": "close"}
```

Responses carry `"type": "session" | "segment" | "detect" | "closed" | "error"`. The session is freed when the socket closes.

## Licensing

Original engine code, HIP kernels, quantization tooling, and benchmarks in this repository are licensed under the
[Apache-2.0 License](LICENSE). Model weights derived from `facebook/sam3.1` are distributed separately under Meta's SAM License.
