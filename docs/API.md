# API & Deployment Reference

`sam31-halo` exposes a stateless one-shot API, a stateful session API (recommended for interactive multi-click or multi-prompt 2K/4K workflows), and a persistent WebSocket endpoint (`/v1/ws`).

---

## Deployment

### Prerequisites
- AMD Strix Halo (`gfx1151`) GPU with `/dev/kfd` and `/dev/dri` accessible.
- Pre-built base runtime image `rocm102-min:gfx1151` (minimal ROCm shared libraries without PyTorch).
- Quantized weights from [`robrary/sam3.1-w4a4-hybrid-halo`](https://huggingface.co/robrary/sam3.1-w4a4-hybrid-halo):

```bash
hf download robrary/sam3.1-w4a4-hybrid-halo --local-dir ./models
```

Expected files in `/models` (default `HALO_MODEL_DIR`):

```text
sam3.1_vision_w4a4_convrot.safetensors      # or sam3.1_vision_hybrid_w4a4_fp16global.safetensors
sam3.1_pvs_fp16.safetensors
sam3.1_pcs_fp16.safetensors                 # required only when HALO_ENABLE_PCS=1
merges.txt                                  # CLIP BPE merges, required only when HALO_ENABLE_PCS=1
```

### Build & Run

```bash
docker build -t sam31-halo:gfx1151 .

# Plain Docker
docker run -d --name sam31-halo \
  --restart unless-stopped \
  --device=/dev/kfd --device=/dev/dri \
  -p 8080:8080 \
  -v $(pwd)/models:/models:ro \
  sam31-halo:gfx1151

# Or Docker Compose
HALO_HOST_MODEL_DIR=$(pwd)/models docker compose up -d
```

To harden the container (matching the TrueNAS `sam31-halo` deployment), you can add `--user 3000:3000 --group-add 44 --group-add 107 --cap-drop ALL --read-only` as long as `video` (`44`) and `render` (`107`) GIDs match the host.

### Environment Variables

| Variable | Default | Description |
|---|---|---|
| `HALO_MODEL_DIR` | `/models` | Directory containing `.safetensors` weights and `merges.txt` |
| `HALO_VISION_MODEL` | `sam3.1_vision_w4a4_convrot.safetensors` | Vision encoder weights file |
| `HALO_PORT` | `8080` | HTTP/WebSocket listen port |
| `HALO_MAX_SESSIONS` | `4` | Max concurrent encoded images kept in GPU LRU cache |
| `HALO_ENABLE_PCS` | `1` | Set `0` to disable CLIP/DETR text detection and load only PVS (`272 MB` weights) |
| `RUST_LOG` | `sam31_halo=info` | Tracing filter level |

---

## REST API

### Conventions
- **Coordinates:** Normalized `[0.0, 1.0]` by default (`"coordinate_mode": "normalized"`). Set `"coordinate_mode": "pixel"` to pass `[x, y]` or `[x0, y0, x1, y1]` in full image pixel coordinates.
- **Mask Formats:**
  - `"rle"` (default): COCO-style uncompressed RLE `{"size": [height, width], "counts": [...]}` at full input image resolution (column/row-major flattened C-order starting with background run `0`).
  - `"png"`: Base64-encoded 8-bit grayscale PNG (`png_base64` + `size: [height, width]`).

---

### `GET /health`
Returns service readiness, loaded vision variant, active session count, and capacity.

```json
{
  "status": "ok",
  "vision_model": "sam3.1_vision_w4a4_convrot.safetensors",
  "is_hybrid": false,
  "group_size": 64,
  "pcs_enabled": true,
  "active_sessions": 0,
  "max_sessions": 4
}
```

---

### `POST /v1/sessions[?mode=pvs|pcs|both]`
Uploads an image, decodes it to RGB, runs the ViT encoder once, and caches the FPN features (LRU-evicted once `HALO_MAX_SESSIONS` is reached).

- **`mode`:** `both` (default), `pvs` (skips PCS FPN & buffer copy), or `pcs` (skips PVS FPN & prepare).
- **Accepted bodies:**
  1. `multipart/form-data` with field `image` (or `file`), plus optional text field `mode`.
  2. `application/json` with `{"image_base64": "...", "mode": "both"}`.
  3. Raw image bytes (`image/jpeg`, `image/png`, `application/octet-stream`).

**Response:**
```json
{
  "session_id": "5f16640e-7f81-484b-bb28-2e7842c3ec1f",
  "width": 3840,
  "height": 2563,
  "mode": "both",
  "encode_ms": 275.34
}
```

### `DELETE /v1/sessions/{session_id}`
Frees GPU session caches immediately (`{"deleted": true, "session_id": "..."}`).

---

### `POST /v1/sessions/{session_id}/segment`
Interactive point and/or box segmentation (PVS) against cached session features.

**Request body:**
```json
{
  "points": [[0.52, 0.50], [0.10, 0.15]],
  "labels": [1, 0],
  "box_xyxy": [0.1, 0.1, 0.9, 0.9],
  "coordinate_mode": "normalized",
  "multimask": false,
  "roi_refine": false,
  "guided_filter": true,
  "gf_radius": 8,
  "gf_eps": 0.0001,
  "threshold": 0.0,
  "mask_format": "rle"
}
```

| Field | Default | Notes |
|---|---|---|
| `points` | `[]` | List of `[x, y]` coordinates (at least one point or `box_xyxy` required) |
| `labels` | all `1` | `1` = foreground, `0` = background |
| `box_xyxy` | `null` | Optional `[x0, y0, x1, y1]` prompt box |
| `coordinate_mode` | `"normalized"` | `"normalized"` or `"pixel"` |
| `multimask` | auto | Defaults `true` for a single point without a box (returns 3 masks), `false` otherwise |
| `roi_refine` | `false` | Re-runs ViT on a padded crop around the coarse mask for extra 2K/4K fine detail (~278 ms) |
| `guided_filter` | `true` | Edge-preserving 4K guided filter (luma stats cached per session; ignored when `roi_refine=true`) |
| `gf_radius`, `gf_eps` | `8`, `1e-4` | Guided filter radius and regularization |
| `threshold` | `0.0` | Mask logit threshold |
| `mask_format` | `"rle"` | `"rle"` or `"png"` |

**Response fields:** `session_id`, `width`, `height`, `best_index`, `scores`, `roi_refined`, `roi_box_px`, `guided_filter_applied`, `latency_ms`, `masks: [{ score, mask }]`.

---

### `POST /v1/sessions/{session_id}/detect`
Open-vocabulary text-prompt detection & instance segmentation (PCS) against cached session features. Tokenized & encoded CLIP prompt embeddings are cached server-side (`MAX_TEXT_CACHE = 64`).

**Request body:**
```json
{
  "prompt": "truck",
  "threshold": 0.5,
  "max_dets": 100,
  "guided_filter": true,
  "gf_radius": 8,
  "gf_eps": 0.0001,
  "mask_threshold": 0.0,
  "mask_format": "rle"
}
```

**Response fields:** `session_id`, `prompt`, `width`, `height`, `latency_ms`, `detections: [{ box_xyxy_norm, box_xyxy_px, score, mask }]`.

---

### One-Shot Endpoints: `POST /v1/segment` and `POST /v1/detect`
Convenience endpoints that accept `image_base64` merged with all `SegmentParams` or `DetectParams` fields in a single JSON request, encoding and segmenting/detecting without keeping a persistent session.

---

## WebSocket API (`GET /v1/ws`)

Ideal for low-latency interactive clicking. The connection holds an internal session that is automatically freed when the socket closes. An optional `"id"` field on any client command is echoed back in the response.

1. **Upload & encode an image:**
   - Send a **binary** WebSocket frame containing the raw image bytes (JPEG/PNG).
   - Send the text JSON command (or send `image_base64` inline if skipping the binary frame):
     ```json
     {"id": 1, "type": "load_image", "mode": "both"}
     ```
   - Response: `{"id": 1, "type": "session", "session_id": "...", "width": 2560, "height": 1707, "mode": "both", "encode_ms": 243.272}`

2. **Segment clicks/boxes:**
   ```json
   {"id": 2, "type": "segment", "points": [[0.5, 0.5]], "labels": [1], "guided_filter": false}
   ```
   - Response carries `"type": "segment"` and all fields from `/v1/sessions/{id}/segment`.

3. **Detect by text:**
   ```json
   {"id": 3, "type": "detect", "prompt": "cat", "threshold": 0.5}
   ```
   - Response carries `"type": "detect"` and all fields from `/v1/sessions/{id}/detect`.

4. **Close session:**
   ```json
   {"id": 4, "type": "close"}
   ```
   - Response: `{"id": 4, "type": "closed"}`
