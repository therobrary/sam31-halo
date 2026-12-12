#!/usr/bin/env python3
"""Verify standalone C++/HIP Phase 3 (Vision + PVS + PCS) parity vs Phase 1 FP16 golden."""

import json
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from sam3.model.tokenizer_ve import SimpleTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "quantize"))

from ablate_w4a4 import binary_iou  # noqa: E402
from eval_quant_parity import build_well_posed_golden  # noqa: E402
from verify_phase2_parity import collect_fp16_golden_fpn_and_roi  # noqa: E402


def read_pvs_dump(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    data = path.read_bytes()
    nm = struct.unpack("<i", data[:4])[0]
    off = 4
    ious = np.frombuffer(data[off : off + nm * 4], dtype=np.float32).copy()
    off += nm * 4
    masks = np.frombuffer(data[off:], dtype=np.float32).reshape(nm, 288, 288).copy()
    return masks, ious


def read_pcs_dump(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    data = path.read_bytes()
    nd = struct.unpack("<i", data[:4])[0]
    if nd <= 0:
        return np.zeros((0, 288, 288), np.float32), np.zeros((0, 4), np.float32), np.zeros((0,), np.float32)
    off = 4
    scores = np.frombuffer(data[off : off + nd * 4], dtype=np.float32).copy()
    off += nd * 4
    boxes = np.frombuffer(data[off : off + nd * 16], dtype=np.float32).reshape(nd, 4).copy()
    off += nd * 16
    masks = np.frombuffer(data[off:], dtype=np.float32).reshape(nd, 288, 288).copy()
    return masks, boxes, scores


def run_hip_pvs(
    bin_path: Path,
    vis_path: Path,
    pvs_path: Path,
    pcs_path: Path,
    raw_rgb_path: Path,
    w: int,
    h: int,
    prompt: Dict,
    crop_box: Tuple[int, int, int, int] | None = None,
    mask_in_288: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    pts_str = (
        ",".join(f"{p[0]},{p[1]}" for p in prompt["points"])
        if prompt["points"] is not None
        else "none"
    )
    lbl_str = (
        ",".join(str(l) for l in prompt["labels"])
        if prompt["labels"] is not None
        else "none"
    )
    box_str = (
        ",".join(str(x) for x in prompt["box"])
        if prompt["box"] is not None
        else "none"
    )
    mm = "1" if prompt["multimask"] else "0"

    with tempfile.TemporaryDirectory(prefix="p3_pvs_") as td:
        out_bin = Path(td) / "pvs.bin"
        cmd = [
            str(bin_path),
            str(vis_path),
            str(pvs_path),
            str(pcs_path),
            "--rgb",
            str(raw_rgb_path),
            str(w),
            str(h),
            "--pvs",
            pts_str,
            lbl_str,
            box_str,
            mm,
            "--dump-pvs",
            str(out_bin),
        ]
        if crop_box is not None:
            cmd.extend(["--crop", ",".join(str(v) for v in crop_box)])
        if mask_in_288 is not None:
            m_path = Path(td) / "mask_in.bin"
            mask_in_288.astype(np.float32).tofile(m_path)
            cmd.extend(["--mask-in", str(m_path)])
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        return read_pvs_dump(out_bin)


def run_hip_pcs(
    bin_path: Path,
    vis_path: Path,
    pvs_path: Path,
    pcs_path: Path,
    raw_rgb_path: Path,
    w: int,
    h: int,
    tok_ids: List[int],
    thresh: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    tok_str = ",".join(str(t) for t in tok_ids)
    with tempfile.TemporaryDirectory(prefix="p3_pcs_") as td:
        out_bin = Path(td) / "pcs.bin"
        cmd = [
            str(bin_path),
            str(vis_path),
            str(pvs_path),
            str(pcs_path),
            "--rgb",
            str(raw_rgb_path),
            str(w),
            str(h),
            "--pcs",
            tok_str,
            str(thresh),
            "--dump-pcs",
            str(out_bin),
        ]
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        return read_pcs_dump(out_bin)


def main() -> None:
    quant_dir = Path(os.environ.get("SAM31_QUANT_DIR", "/work/quant_models"))
    img_dir = Path(os.environ.get("SAM31_IMG_DIR", "/work/bench/images"))
    ckpt_path = Path(os.environ.get("SAM31_CKPT", "/work/raw_model/sam3.1_multiplex.pt"))
    bin_path = Path(os.environ.get("SAM31_TEST_PVS_PCS", "/work/kernels/test_pvs_pcs"))
    bpe_path = Path("/work/ref_sam3/sam3/assets/bpe_simple_vocab_16e6.txt.gz")
    out_json = Path(os.environ.get("SAM31_PHASE3_PARITY_OUT", "/work/bench/phase3_hip_parity.json"))

    tokenizer = SimpleTokenizer(str(bpe_path))

    print("Building FP16 golden reference...")
    golden = build_well_posed_golden(ckpt_path, img_dir)
    _, fp16_rois_full = collect_fp16_golden_fpn_and_roi(ckpt_path, img_dir, golden)

    pvs_path = quant_dir / "sam3.1_pvs_fp16.safetensors"
    pcs_path = quant_dir / "sam3.1_pcs_fp16.safetensors"
    vis_path = quant_dir / "sam3.1_vision_w4a4_convrot.safetensors"

    pvs_ious, roi_ious, pcs_ious = [], [], []
    cases_out: Dict = {}

    with tempfile.TemporaryDirectory(prefix="p3_imgs_") as img_tmp:
        for cname, gdata in golden.items():
            pil_img = Image.open(img_dir / gdata["file"]).convert("RGB")
            orig_w, orig_h = pil_img.size
            raw_rgb = Path(img_tmp) / f"{cname}.raw"
            raw_rgb.write_bytes(np.asarray(pil_img, dtype=np.uint8).tobytes())

            pvs_map = {}
            for pid, g_pvs in gdata["pvs"].items():
                prompt = g_pvs["prompt"]
                masks_288, scores = run_hip_pvs(
                    bin_path, vis_path, pvs_path, pcs_path, raw_rgb, orig_w, orig_h, prompt
                )
                best_idx = int(np.argmax(scores)) if prompt["multimask"] else 0
                pred_orig = F.interpolate(
                    torch.from_numpy(masks_288[best_idx].copy())[None, None].float(),
                    size=(orig_h, orig_w),
                    mode="bilinear",
                    align_corners=False,
                )[0, 0].numpy()
                pred_1008 = F.interpolate(
                    torch.from_numpy(pred_orig.copy())[None, None].float(),
                    size=(1008, 1008),
                    mode="bilinear",
                    align_corners=False,
                )[0, 0].numpy() > 0.0
                iou = binary_iou(pred_1008, g_pvs["mask_1008"])
                pvs_ious.append(iou)
                pvs_map[pid] = {
                    "iou_vs_fp16": round(iou, 5),
                    "score": round(float(scores[best_idx]), 4),
                    "gold_score": round(float(g_pvs["score"]), 4),
                }

                if pid in gdata["roi"]:
                    ys, xs = np.where(pred_orig > 0.0)
                    y0, y1 = int(ys.min()), int(ys.max())
                    x0, x1 = int(xs.min()), int(xs.max())
                    bw, bh = max(1, x1 - x0 + 1), max(1, y1 - y0 + 1)
                    cx0 = max(0, int(x0 - bw * 0.20))
                    cy0 = max(0, int(y0 - bh * 0.20))
                    cx1 = min(orig_w, int(x1 + bw * 0.20))
                    cy1 = min(orig_h, int(y1 + bh * 0.20))
                    cw, ch = cx1 - cx0, cy1 - cy0

                    coarse_crop = torch.from_numpy(pred_orig[cy0:cy1, cx0:cx1].copy())[None, None].float()
                    mask_in_288 = F.interpolate(
                        coarse_crop, size=(288, 288), mode="bilinear", align_corners=False
                    )[0, 0].numpy()

                    pts_crop = None
                    if prompt["points"] is not None:
                        pts_crop = [
                            [(p[0] * orig_w - cx0) / cw, (p[1] * orig_h - cy0) / ch]
                            for p in prompt["points"]
                        ]
                    box_crop = None
                    if prompt["box"] is not None:
                        b = prompt["box"]
                        box_crop = [
                            max(0.0, (b[0] * orig_w - cx0) / cw),
                            max(0.0, (b[1] * orig_h - cy0) / ch),
                            min(1.0, (b[2] * orig_w - cx0) / cw),
                            min(1.0, (b[3] * orig_h - cy0) / ch),
                        ]
                    roi_prompt = {
                        "points": pts_crop,
                        "labels": prompt["labels"],
                        "box": box_crop,
                        "multimask": False,
                    }
                    rmasks_288, _ = run_hip_pvs(
                        bin_path, vis_path, pvs_path, pcs_path, raw_rgb, orig_w, orig_h,
                        roi_prompt, crop_box=(cx0, cy0, cx1, cy1), mask_in_288=mask_in_288,
                    )
                    rcrop = F.interpolate(
                        torch.from_numpy(rmasks_288[0].copy())[None, None].float(),
                        size=(ch, cw),
                        mode="bilinear",
                        align_corners=False,
                    )[0, 0].numpy() > 0.0
                    full_roi = np.zeros((orig_h, orig_w), dtype=bool)
                    full_roi[cy0:cy1, cx0:cx1] = rcrop
                    riou = binary_iou(full_roi, fp16_rois_full[cname][pid])
                    roi_ious.append(riou)
                    pvs_map[pid]["roi_iou_vs_fp16"] = round(riou, 5)

            pcs_map = {}
            for ptxt, g_pcs in gdata["pcs"].items():
                toks = tokenizer([ptxt], context_length=32)[0].tolist()
                det_masks_288, _, det_scores = run_hip_pcs(
                    bin_path, vis_path, pvs_path, pcs_path, raw_rgb, orig_w, orig_h, toks, 0.35
                )
                if len(det_scores) > 0:
                    up = F.interpolate(
                        torch.from_numpy(det_masks_288).unsqueeze(1),
                        size=(orig_h, orig_w),
                        mode="bilinear",
                        align_corners=False,
                    ).squeeze(1)
                    union_mask = (up > 0.0).any(dim=0)
                else:
                    union_mask = torch.zeros((orig_h, orig_w), dtype=torch.bool)
                pred_u_1008 = F.interpolate(
                    union_mask[None, None].float(), size=(1008, 1008), mode="nearest"
                )[0, 0].numpy() > 0.5
                iou = binary_iou(pred_u_1008, g_pcs["union_mask_1008"])
                pcs_ious.append(iou)
                pcs_map[ptxt] = {
                    "union_iou_vs_fp16": round(iou, 5),
                    "num_det": int(len(det_scores)),
                    "gold_num_det": int(g_pcs["num_det"]),
                    "top_score": round(float(det_scores[0]), 4) if len(det_scores) > 0 else 0.0,
                    "gold_top_score": round(float(g_pcs["top_score"]), 4),
                }

            cases_out[cname] = {"pvs": pvs_map, "pcs": pcs_map}
            print(f"  [{cname}] PVS={[v['iou_vs_fp16'] for v in pvs_map.values()]} | PCS={[v['union_iou_vs_fp16'] for v in pcs_map.values()]}")

    report = {
        "vision_model": vis_path.name,
        "pvs_mean_iou": round(float(np.mean(pvs_ious)), 5),
        "pvs_min_iou": round(float(np.min(pvs_ious)), 5),
        "roi_mean_iou": round(float(np.mean(roi_ious)), 5),
        "roi_min_iou": round(float(np.min(roi_ious)), 5),
        "pcs_mean_iou": round(float(np.mean(pcs_ious)), 5),
        "pcs_min_iou": round(float(np.min(pcs_ious)), 5),
        "cases": cases_out,
    }
    out_json.write_text(json.dumps(report, indent=2))
    print(
        f"\nSUMMARY PURE C++/HIP (w4a4_convrot): "
        f"PVS mean={report['pvs_mean_iou']} min={report['pvs_min_iou']} | "
        f"ROI mean={report['roi_mean_iou']} min={report['roi_min_iou']} | "
        f"PCS mean={report['pcs_mean_iou']} min={report['pcs_min_iou']}"
    )


if __name__ == "__main__":
    main()
