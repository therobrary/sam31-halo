#!/usr/bin/env python3
"""End-to-end REST & WebSocket verification + parity + latency benchmark for sam31-halo."""

import base64
import gc
import hashlib
import http.client
import io
import json
import os
import socket
import struct
import sys
import time
import urllib.parse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "quantize"))

from ablate_w4a4 import binary_iou  # noqa: E402
from eval_quant_parity import build_well_posed_golden  # noqa: E402
from verify_phase2_parity import collect_fp16_golden_fpn_and_roi  # noqa: E402


def decode_rle_mask(rle: Dict[str, Any]) -> np.ndarray:
    h, w = int(rle["size"][0]), int(rle["size"][1])
    counts = rle["counts"]
    flat = np.empty(h * w, dtype=bool)
    pos = 0
    val = False
    for c in counts:
        if c > 0:
            flat[pos : pos + c] = val
            pos += c
        val = not val
    assert pos == h * w, f"RLE length mismatch: {pos} != {h * w}"
    return flat.reshape(h, w)


def decode_png_b64_mask(b64: str) -> np.ndarray:
    raw = base64.b64decode(b64)
    img = Image.open(io.BytesIO(raw)).convert("L")
    return np.asarray(img, dtype=np.uint8) > 127


def http_json(
    host: str,
    port: int,
    method: str,
    path: str,
    payload: Optional[Dict[str, Any]] = None,
    raw_body: Optional[bytes] = None,
    content_type: Optional[str] = None,
) -> Tuple[int, Any, float]:
    conn = http.client.HTTPConnection(host, port, timeout=120)
    headers: Dict[str, str] = {}
    body: Optional[bytes] = None
    if payload is not None:
        body = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    elif raw_body is not None:
        body = raw_body
        if content_type:
            headers["Content-Type"] = content_type

    t0 = time.perf_counter()
    conn.request(method, path, body=body, headers=headers)
    resp = conn.getresponse()
    data = resp.read()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    status = resp.status
    conn.close()
    parsed = json.loads(data.decode("utf-8")) if data else None
    return status, parsed, elapsed_ms


def http_multipart_image(
    host: str, port: int, path: str, img_bytes: bytes, filename: str, mode: str = "both"
) -> Tuple[int, Any, float]:
    boundary = "----HaloSamBoundary7f9a2c"
    parts = [
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"mode\"\r\n\r\n{mode}\r\n".encode(),
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"{filename}\"\r\nContent-Type: image/jpeg\r\n\r\n".encode(),
        img_bytes,
        f"\r\n--{boundary}--\r\n".encode(),
    ]
    body = b"".join(parts)
    return http_json(
        host,
        port,
        "POST",
        path,
        raw_body=body,
        content_type=f"multipart/form-data; boundary={boundary}",
    )


class SimpleWsClient:
    """Minimal RFC6455 client over stdlib socket for large binary + JSON testing."""

    def __init__(self, host: str, port: int, path: str = "/v1/ws"):
        self.sock = socket.create_connection((host, port), timeout=120)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n\r\n"
        )
        self.sock.sendall(req.encode("ascii"))
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise RuntimeError("WebSocket handshake closed unexpectedly")
            buf += chunk
        hdr = buf.split(b"\r\n\r\n", 1)[0].decode("latin1")
        if "101 Switching Protocols" not in hdr:
            raise RuntimeError(f"WebSocket handshake failed: {hdr}")
        self._rx_extra = buf.split(b"\r\n\r\n", 1)[1]

    def _recv_exact(self, n: int) -> bytes:
        chunks = []
        rem = n
        if self._rx_extra:
            take = min(len(self._rx_extra), rem)
            chunks.append(self._rx_extra[:take])
            self._rx_extra = self._rx_extra[take:]
            rem -= take
        while rem > 0:
            c = self.sock.recv(rem)
            if not c:
                raise RuntimeError("WebSocket connection EOF")
            chunks.append(c)
            rem -= len(c)
        return b"".join(chunks)

    def _send_frame(self, opcode: int, payload: bytes) -> None:
        mask_key = os.urandom(4)
        length = len(payload)
        hdr = bytearray([0x80 | (opcode & 0x0F)])
        if length < 126:
            hdr.append(0x80 | length)
        elif length < 65536:
            hdr.append(0x80 | 126)
            hdr.extend(struct.pack("!H", length))
        else:
            hdr.append(0x80 | 127)
            hdr.extend(struct.pack("!Q", length))
        hdr.extend(mask_key)
        arr = np.frombuffer(payload, dtype=np.uint8)
        m = np.frombuffer(mask_key, dtype=np.uint8)
        masked = (arr ^ m[np.arange(len(arr)) % 4]).tobytes()
        self.sock.sendall(bytes(hdr) + masked)

    def send_binary(self, data: bytes) -> None:
        self._send_frame(0x2, data)

    def send_json(self, obj: Dict[str, Any]) -> None:
        self._send_frame(0x1, json.dumps(obj).encode("utf-8"))

    def recv_json(self) -> Dict[str, Any]:
        chunks = []
        first_op = None
        while True:
            b0, b1 = struct.unpack("BB", self._recv_exact(2))
            fin = (b0 & 0x80) != 0
            op = b0 & 0x0F
            masked = (b1 & 0x80) != 0
            length = b1 & 0x7F
            if length == 126:
                length = struct.unpack("!H", self._recv_exact(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", self._recv_exact(8))[0]
            mask_key = self._recv_exact(4) if masked else b""
            payload = self._recv_exact(length)
            if masked:
                arr = np.frombuffer(payload, dtype=np.uint8)
                m = np.frombuffer(mask_key, dtype=np.uint8)
                payload = (arr ^ m[np.arange(len(arr)) % 4]).tobytes()
            if op == 0x9:  # ping
                self._send_frame(0xA, payload)
                continue
            if op == 0x8:  # close
                raise RuntimeError("WebSocket closed by server")
            if op != 0x0:
                first_op = op
            chunks.append(payload)
            if fin:
                break
        data = b"".join(chunks)
        assert first_op == 0x1, f"Expected text frame, got opcode {first_op}"
        return json.loads(data.decode("utf-8"))

    def close(self) -> None:
        try:
            self._send_frame(0x8, b"")
        except Exception:
            pass
        self.sock.close()


def main() -> None:
    base_url = os.environ.get("SAM31_SERVER_URL", "http://127.0.0.1:18080")
    parsed = urllib.parse.urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 18080

    img_dir = Path(os.environ.get("SAM31_IMG_DIR", "/work/bench/images"))
    ckpt_path = Path(os.environ.get("SAM31_CKPT", "/work/raw_model/sam3.1_multiplex.pt"))
    out_json = Path(os.environ.get("SAM31_PHASE3_RESULTS", "/work/bench/phase3_results.json"))

    print("1. Generating FP16 golden masks (before hitting server GPU)...")
    golden = build_well_posed_golden(ckpt_path, img_dir)
    _, fp16_rois_full = collect_fp16_golden_fpn_and_roi(ckpt_path, img_dir, golden)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    print(f"2. Checking GET {base_url}/health ...")
    st, health, health_ms = http_json(host, port, "GET", "/health")
    assert st == 200 and health["status"] == "ok" and health["pcs_enabled"] is True, health
    print(f"   Health OK: {health}")

    # Warm up all server code paths once (HIP kernel init / hipBLASLt workspace) before timing
    truck_bytes = (img_dir / "truck.jpg").read_bytes()
    http_json(
        host,
        port,
        "POST",
        "/v1/segment",
        {"image_base64": base64.b64encode(truck_bytes).decode("ascii"), "points": [[0.5, 0.5]], "labels": [1], "guided_filter": True},
    )

    # Test upload paths (multipart, JSON base64, raw bytes) + delete session
    st_mp, s_mp, ms_mp = http_multipart_image(host, port, "/v1/sessions", truck_bytes, "truck.jpg", mode="pvs")
    assert st_mp == 200 and s_mp["width"] == 1800 and s_mp["height"] == 1200, (st_mp, s_mp)
    st_del, d_del, _ = http_json(host, port, "DELETE", f"/v1/sessions/{s_mp['session_id']}")
    assert st_del == 200 and d_del["deleted"] is True
    st_404, _, _ = http_json(host, port, "DELETE", f"/v1/sessions/{s_mp['session_id']}")
    assert st_404 == 404, f"Expected 404 after delete, got {st_404}"

    st_raw, s_raw, ms_raw = http_json(
        host, port, "POST", "/v1/sessions?mode=pvs", raw_body=truck_bytes, content_type="application/octet-stream"
    )
    assert st_raw == 200
    http_json(host, port, "DELETE", f"/v1/sessions/{s_raw['session_id']}")

    print("3. Running full REST E2E (encode + PVS + ROI + PCS) across 3 images...")
    pvs_ious: List[float] = []
    roi_ious: List[float] = []
    pcs_ious: List[float] = []
    pvs_gf_latencies: List[float] = []
    pvs_raw_latencies: List[float] = []
    roi_latencies: List[float] = []
    pcs_cold_latencies: List[float] = []
    pcs_warm_latencies: List[float] = []
    session_results: Dict[str, Any] = {}
    saved_rest_rle: Optional[Tuple[str, np.ndarray, Dict[str, Any]]] = None

    for cname, gdata in golden.items():
        img_path = img_dir / gdata["file"]
        img_bytes = img_path.read_bytes()
        img_b64 = base64.b64encode(img_bytes).decode("ascii")

        st, sess, http_enc_ms = http_json(
            host, port, "POST", "/v1/sessions", {"image_base64": img_b64, "mode": "both"}
        )
        assert st == 200, (cname, st, sess)
        sid = sess["session_id"]
        w, h = sess["width"], sess["height"]

        pvs_cases: Dict[str, Any] = {}
        for pid, g_pvs in gdata["pvs"].items():
            prompt = g_pvs["prompt"]
            req_base = {
                "points": prompt["points"] or [],
                "labels": prompt["labels"],
                "box_xyxy": prompt["box"],
                "multimask": bool(prompt["multimask"]),
                "roi_refine": False,
                "guided_filter": False,
                "mask_format": "rle",
            }
            st, r_raw, rtt_raw = http_json(host, port, "POST", f"/v1/sessions/{sid}/segment", req_base)
            assert st == 200, (cname, pid, st, r_raw)
            best_idx = int(r_raw["best_index"])
            mask_full = decode_rle_mask(r_raw["masks"][best_idx]["mask"])
            m_1008 = (
                F.interpolate(
                    torch.from_numpy(mask_full.astype(np.float32))[None, None],
                    size=(1008, 1008),
                    mode="nearest",
                )[0, 0].numpy()
                > 0.5
            )
            iou = binary_iou(m_1008, g_pvs["mask_1008"])
            pvs_ious.append(iou)
            pvs_raw_latencies.append(r_raw["latency_ms"])

            # Guided-filter timing + PNG mask encoding test on the same prompt
            req_gf = dict(req_base, guided_filter=True, mask_format="png" if pid == "truck_1pt" else "rle")
            st, r_gf, _ = http_json(host, port, "POST", f"/v1/sessions/{sid}/segment", req_gf)
            assert st == 200 and r_gf["guided_filter_applied"] is True
            pvs_gf_latencies.append(r_gf["latency_ms"])
            if req_gf["mask_format"] == "png":
                png_mask = decode_png_b64_mask(r_gf["masks"][r_gf["best_index"]]["mask"]["png_base64"])
                assert png_mask.shape == (h, w)
            elif cname == "cat_2k" and pid == "cat_1pt":
                saved_rest_rle = (gdata["file"], mask_full, req_base)

            case_rec: Dict[str, Any] = {
                "iou_vs_fp16": round(iou, 5),
                "server_raw_ms": r_raw["latency_ms"],
                "http_rtt_raw_ms": round(rtt_raw, 3),
                "server_gf_ms": r_gf["latency_ms"],
            }

            if pid in gdata["roi"]:
                req_roi = dict(req_base, roi_refine=True, guided_filter=False, mask_format="rle")
                st, r_roi, rtt_roi = http_json(host, port, "POST", f"/v1/sessions/{sid}/segment", req_roi)
                assert st == 200 and r_roi["roi_refined"] is True, (cname, pid, r_roi)
                roi_mask = decode_rle_mask(r_roi["masks"][0]["mask"])
                riou = binary_iou(roi_mask, fp16_rois_full[cname][pid])
                roi_ious.append(riou)
                roi_latencies.append(r_roi["latency_ms"])
                case_rec["roi_iou_vs_fp16"] = round(riou, 5)
                case_rec["roi_server_ms"] = r_roi["latency_ms"]
                case_rec["roi_box_px"] = r_roi["roi_box_px"]

            pvs_cases[pid] = case_rec

        pcs_cases: Dict[str, Any] = {}
        for ptxt, g_pcs in gdata["pcs"].items():
            req_pcs = {
                "prompt": ptxt,
                "threshold": 0.35,
                "max_dets": 200,
                "guided_filter": False,
                "mask_format": "rle",
            }
            st, d_cold, _ = http_json(host, port, "POST", f"/v1/sessions/{sid}/detect", req_pcs)
            assert st == 200, (cname, ptxt, st, d_cold)
            st, d_warm, rtt_warm = http_json(host, port, "POST", f"/v1/sessions/{sid}/detect", req_pcs)
            assert st == 200

            pcs_cold_latencies.append(d_cold["latency_ms"])
            pcs_warm_latencies.append(d_warm["latency_ms"])

            union_full = np.zeros((h, w), dtype=bool)
            for det in d_warm["detections"]:
                union_full |= decode_rle_mask(det["mask"])
            pred_u_1008 = (
                F.interpolate(
                    torch.from_numpy(union_full.astype(np.float32))[None, None],
                    size=(1008, 1008),
                    mode="nearest",
                )[0, 0].numpy()
                > 0.5
            )
            iou = binary_iou(pred_u_1008, g_pcs["union_mask_1008"])
            pcs_ious.append(iou)
            pcs_cases[ptxt] = {
                "union_iou_vs_fp16": round(iou, 5),
                "num_det": len(d_warm["detections"]),
                "gold_num_det": int(g_pcs["num_det"]),
                "cold_ms": d_cold["latency_ms"],
                "warm_ms": d_warm["latency_ms"],
                "warm_rtt_ms": round(rtt_warm, 3),
            }

        http_json(host, port, "DELETE", f"/v1/sessions/{sid}")
        session_results[cname] = {
            "file": gdata["file"],
            "width": w,
            "height": h,
            "encode_server_ms": sess["encode_ms"],
            "encode_http_rtt_ms": round(http_enc_ms, 3),
            "pvs": pvs_cases,
            "pcs": pcs_cases,
        }
        print(
            f"   [{cname}] encode={sess['encode_ms']:.1f}ms | "
            f"PVS IoUs={[v['iou_vs_fp16'] for v in pvs_cases.values()]} | "
            f"PCS IoUs={[v['union_iou_vs_fp16'] for v in pcs_cases.values()]}"
        )

    print("4. Testing one-shot REST endpoints (/v1/segment, /v1/detect)...")
    truck_b64 = base64.b64encode(truck_bytes).decode("ascii")
    st, oneshot_seg, ms_os_seg = http_json(
        host,
        port,
        "POST",
        "/v1/segment",
        {"image_base64": truck_b64, "points": [[0.50, 0.52]], "labels": [1], "guided_filter": True},
    )
    assert st == 200 and len(oneshot_seg["masks"]) >= 1
    st, oneshot_det, ms_os_det = http_json(
        host,
        port,
        "POST",
        "/v1/detect",
        {"image_base64": truck_b64, "prompt": "truck", "threshold": 0.35, "guided_filter": True},
    )
    assert st == 200 and len(oneshot_det["detections"]) >= 1

    print("5. Testing WebSocket /v1/ws (binary load_image -> segment clicks -> detect -> close)...")
    assert saved_rest_rle is not None
    ws_img_file, rest_cat_mask, rest_cat_req = saved_rest_rle
    ws = SimpleWsClient(host, port, "/v1/ws")
    t_ws_enc0 = time.perf_counter()
    ws.send_binary((img_dir / ws_img_file).read_bytes())
    ws.send_json({"id": 1, "type": "load_image", "mode": "both"})
    ws_sess = ws.recv_json()
    ws_enc_rtt = (time.perf_counter() - t_ws_enc0) * 1000.0
    assert ws_sess["type"] == "session" and ws_sess["id"] == 1, ws_sess

    # Match exact REST mask via WebSocket
    ws_seg_cmd = dict(rest_cat_req, id=2, type="segment")
    t_ws_seg0 = time.perf_counter()
    ws.send_json(ws_seg_cmd)
    ws_seg = ws.recv_json()
    ws_seg_rtt = (time.perf_counter() - t_ws_seg0) * 1000.0
    assert ws_seg["type"] == "segment" and ws_seg["id"] == 2
    ws_cat_mask = decode_rle_mask(ws_seg["masks"][ws_seg["best_index"]]["mask"])
    ws_vs_rest_iou = binary_iou(ws_cat_mask, rest_cat_mask)
    assert ws_vs_rest_iou == 1.0, f"WS vs REST mask mismatch: {ws_vs_rest_iou}"

    # Guided filter click over WS + text detect over WS
    t_ws_gf0 = time.perf_counter()
    ws.send_json({"id": 3, "type": "segment", "points": [[0.42, 0.30]], "labels": [1], "guided_filter": True})
    ws_gf = ws.recv_json()
    ws_gf_rtt = (time.perf_counter() - t_ws_gf0) * 1000.0
    assert ws_gf["type"] == "segment" and ws_gf["guided_filter_applied"] is True

    t_ws_det0 = time.perf_counter()
    ws.send_json({"id": 4, "type": "detect", "prompt": "cat", "threshold": 0.35})
    ws_det = ws.recv_json()
    ws_det_rtt = (time.perf_counter() - t_ws_det0) * 1000.0
    assert ws_det["type"] == "detect" and len(ws_det["detections"]) >= 1

    ws.send_json({"id": 5, "type": "close"})
    ws_closed = ws.recv_json()
    assert ws_closed["type"] == "closed" and ws_closed["deleted"] is True
    ws.close()

    report = {
        "health": health,
        "parity": {
            "pvs_mean_iou": round(float(np.mean(pvs_ious)), 5),
            "pvs_min_iou": round(float(np.min(pvs_ious)), 5),
            "roi_mean_iou": round(float(np.mean(roi_ious)), 5),
            "roi_min_iou": round(float(np.min(roi_ious)), 5),
            "pcs_mean_iou": round(float(np.mean(pcs_ious)), 5),
            "pcs_min_iou": round(float(np.min(pcs_ious)), 5),
            "ws_vs_rest_iou": round(ws_vs_rest_iou, 5),
        },
        "latency_summary_ms": {
            "multipart_create_session_rtt": round(ms_mp, 3),
            "raw_create_session_rtt": round(ms_raw, 3),
            "pvs_segment_raw_mean": round(float(np.mean(pvs_raw_latencies)), 3),
            "pvs_segment_guided_filter_mean": round(float(np.mean(pvs_gf_latencies)), 3),
            "pvs_roi_refine_mean": round(float(np.mean(roi_latencies)), 3),
            "pcs_detect_cold_text_mean": round(float(np.mean(pcs_cold_latencies)), 3),
            "pcs_detect_warm_text_mean": round(float(np.mean(pcs_warm_latencies)), 3),
            "oneshot_segment_rtt": round(ms_os_seg, 3),
            "oneshot_detect_rtt": round(ms_os_det, 3),
            "ws_load_image_2k_rtt": round(ws_enc_rtt, 3),
            "ws_segment_2k_raw_rtt": round(ws_seg_rtt, 3),
            "ws_segment_2k_gf_rtt": round(ws_gf_rtt, 3),
            "ws_detect_2k_rtt": round(ws_det_rtt, 3),
        },
        "sessions": session_results,
        "websocket": {
            "session_encode_ms": ws_sess["encode_ms"],
            "segment_server_ms": ws_seg["latency_ms"],
            "segment_gf_server_ms": ws_gf["latency_ms"],
            "detect_server_ms": ws_det["latency_ms"],
            "ws_vs_rest_iou": round(ws_vs_rest_iou, 5),
        },
    }
    out_json.write_text(json.dumps(report, indent=2))
    print("\nE2E PARITY:", json.dumps(report["parity"]))
    print("E2E LATENCY (ms):", json.dumps(report["latency_summary_ms"]))


if __name__ == "__main__":
    main()
