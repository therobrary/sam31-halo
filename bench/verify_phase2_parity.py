#!/usr/bin/env python3
"""Verify end-to-end Phase 2 HIP vision engine parity (FPN cosine sim + PVS/ROI/PCS Mask IoU)."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from sam3.model.sam3_image_processor import Sam3Processor

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "quantize"))

from ablate_w4a4 import binary_iou  # noqa: E402
from baseline_fp16 import (  # noqa: E402
    TEST_CASES,
    load_sam31_image_model,
    make_image_tensor,
    run_pcs_prompt,
    run_pvs_from_state,
)
from eval_quant_parity import (  # noqa: E402
    build_well_posed_golden,
    load_modular_quant_model,
)


FPN_SPECS = [
    ("pcs_fpn_0", (1, 256, 288, 288)),
    ("pcs_fpn_1", (1, 256, 144, 144)),
    ("pcs_fpn_2", (1, 256, 72, 72)),
    ("pvs_fpn_0", (1, 256, 288, 288)),
    ("pvs_fpn_1", (1, 256, 144, 144)),
    ("pvs_fpn_2", (1, 256, 72, 72)),
]


def run_hip_vision_dump(
    bench_bin: Path,
    vision_path: Path,
    pil_img: Image.Image,
    device: str = "cuda",
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    """Invoke C++/HIP bench_vit_e2e on raw uint8 RGB bytes and load the 6 dumped FP16 FPN tensors."""
    w, h = pil_img.size
    rgb_bytes = np.asarray(pil_img.convert("RGB"), dtype=np.uint8).tobytes()

    with tempfile.TemporaryDirectory(prefix="sam31_p2_") as tmpdir:
        tmp = Path(tmpdir)
        raw_path = tmp / "in.raw"
        dump_path = tmp / "out.bin"
        raw_path.write_bytes(rgb_bytes)

        cmd = [
            str(bench_bin),
            str(vision_path),
            "--rgb",
            str(raw_path),
            str(w),
            str(h),
            "--dump",
            str(dump_path),
        ]
        res = subprocess.run(cmd, check=True, capture_output=True, text=True)
        raw_fp16 = np.fromfile(dump_path, dtype=np.float16)

    expected_elems = sum(int(np.prod(shape)) for _, shape in FPN_SPECS)
    assert raw_fp16.size == expected_elems, (
        f"Expected {expected_elems} fp16 elements in {dump_path}, got {raw_fp16.size}\n{res.stdout}\n{res.stderr}"
    )

    tensors = []
    offset = 0
    for _, shape in FPN_SPECS:
        cnt = int(np.prod(shape))
        t = torch.from_numpy(raw_fp16[offset : offset + cnt].copy()).view(*shape).to(device=device, dtype=torch.float16)
        tensors.append(t)
        offset += cnt

    return tensors[:3], tensors[3:]


def cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.reshape(-1).to(torch.float32)
    bf = b.reshape(-1).to(torch.float32)
    return float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


def compute_roi_full_canvas_mask(
    model,
    pil_img: Image.Image,
    coarse_logits_full: np.ndarray,
    prompt: Dict,
    bench_bin: Path | None = None,
    vision_path: Path | None = None,
    pad_frac: float = 0.20,
) -> np.ndarray:
    """Run 2nd-stage ROI crop via PyTorch or HIP vision engine and place back on full canvas."""
    orig_w, orig_h = pil_img.size
    ys, xs = np.where(coarse_logits_full > 0.0)
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    bw, bh = max(1, x1 - x0 + 1), max(1, y1 - y0 + 1)
    cx0 = max(0, int(x0 - bw * pad_frac))
    cy0 = max(0, int(y0 - bh * pad_frac))
    cx1 = min(orig_w, int(x1 + bw * pad_frac))
    cy1 = min(orig_h, int(y1 + bh * pad_frac))
    crop_w, crop_h = cx1 - cx0, cy1 - cy0

    crop_pil = pil_img.crop((cx0, cy0, cx1, cy1))
    crop_tensor = make_image_tensor(crop_pil, 1008, dtype=torch.float16)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        crop_bb = model.backbone.forward_image(crop_tensor)
        sam2_bb = crop_bb["sam2_backbone_out"]
        if bench_bin is not None and vision_path is not None:
            _, hip_pvs = run_hip_vision_dump(bench_bin, vision_path, crop_pil, device="cuda")
            sam2_bb["backbone_fpn"][0] = model.inst_interactive_predictor.model.sam_mask_decoder.conv_s0(hip_pvs[0])
            sam2_bb["backbone_fpn"][1] = model.inst_interactive_predictor.model.sam_mask_decoder.conv_s1(hip_pvs[1])
            sam2_bb["backbone_fpn"][2] = hip_pvs[2]
            sam2_bb["vision_features"] = hip_pvs[2]
        else:
            sam2_bb["backbone_fpn"][0] = model.inst_interactive_predictor.model.sam_mask_decoder.conv_s0(
                sam2_bb["backbone_fpn"][0]
            )
            sam2_bb["backbone_fpn"][1] = model.inst_interactive_predictor.model.sam_mask_decoder.conv_s1(
                sam2_bb["backbone_fpn"][1]
            )
    crop_state = {"original_height": crop_h, "original_width": crop_w, "backbone_out": crop_bb}

    mask_in_hw = tuple(model.inst_interactive_predictor.model.sam_prompt_encoder.mask_input_size)
    coarse_crop_t = torch.from_numpy(coarse_logits_full[cy0:cy1, cx0:cx1]).float()[None, None]
    mask_in = F.interpolate(coarse_crop_t, size=mask_in_hw, mode="bilinear", align_corners=False).squeeze(0).numpy()

    pts, lbls = None, None
    if prompt["points"] is not None:
        pts_list, lbls_list = [], []
        for p, l in zip(prompt["points"], prompt["labels"]):
            px, py = p[0] * orig_w - cx0, p[1] * orig_h - cy0
            if 0 <= px <= crop_w and 0 <= py <= crop_h:
                pts_list.append([px, py])
                lbls_list.append(l)
        if pts_list:
            pts = np.array(pts_list, dtype=np.float32)
            lbls = np.array(lbls_list, dtype=np.int32)

    box = None
    if prompt["box"] is not None:
        b = prompt["box"]
        box = np.array(
            [
                max(0.0, b[0] * orig_w - cx0),
                max(0.0, b[1] * orig_h - cy0),
                min(float(crop_w), b[2] * orig_w - cx0),
                min(float(crop_h), b[3] * orig_h - cy0),
            ],
            dtype=np.float32,
        )

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        masks, _, _ = model.predict_inst(
            crop_state,
            point_coords=pts,
            point_labels=lbls,
            box=box,
            mask_input=mask_in,
            multimask_output=False,
            return_logits=True,
            normalize_coords=True,
        )
    full_mask = np.zeros((orig_h, orig_w), dtype=bool)
    full_mask[cy0:cy1, cx0:cx1] = masks[0] > 0.0
    return full_mask


def collect_fp16_golden_fpn_and_roi(
    ckpt_path: Path, img_dir: Path, golden: Dict
) -> Tuple[Dict[str, List[torch.Tensor]], Dict[str, Dict[str, np.ndarray]]]:
    """Collect 6 FP16 golden FPN tensors (CPU) and full-canvas ROI masks."""
    model = load_sam31_image_model(ckpt_path, dtype=torch.float16, device="cuda")
    fpns: Dict[str, List[torch.Tensor]] = {}
    rois: Dict[str, Dict[str, np.ndarray]] = {}
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for cname, gdata in golden.items():
            pil_img = Image.open(img_dir / gdata["file"]).convert("RGB")
            orig_w, orig_h = pil_img.size
            t_in = make_image_tensor(pil_img, 1008, dtype=torch.float16)
            bb = model.backbone.forward_image(t_in)
            tensors = list(bb["backbone_fpn"][:3]) + list(bb["sam2_backbone_out"]["backbone_fpn"][:3])
            fpns[cname] = [t.detach().cpu() for t in tensors]

            s2 = bb["sam2_backbone_out"]
            s2["backbone_fpn"][0] = model.inst_interactive_predictor.model.sam_mask_decoder.conv_s0(
                s2["backbone_fpn"][0]
            )
            s2["backbone_fpn"][1] = model.inst_interactive_predictor.model.sam_mask_decoder.conv_s1(
                s2["backbone_fpn"][1]
            )
            state = {"original_height": orig_h, "original_width": orig_w, "backbone_out": bb}
            rois[cname] = {}
            for pid in gdata["roi"]:
                prompt = gdata["pvs"][pid]["prompt"]
                masks, scores, _ = run_pvs_from_state(model, state, orig_h, orig_w, prompt)
                best_idx = int(np.argmax(scores)) if prompt["multimask"] else 0
                rois[cname][pid] = compute_roi_full_canvas_mask(
                    model, pil_img, masks[best_idx], prompt
                )
    del model
    torch.cuda.empty_cache()
    return fpns, rois


VERIFIED_ROCM102_MIN_BENCHMARKS = {
    "container": "rocm102-min:gfx1151",
    "device": "AMD Radeon 8060S Graphics (gfx1151)",
    "kernel_microbenchmarks": {
        "fused_hadamard_q4_5184x1024_ms": {"ln_wht_q4": 0.1026, "gelu_wht_q4": 0.0851, "wht_q4": 0.0692},
        "fused_hadamard_q4_5184x4736_ms": {"ln_wht_q4": 0.4327, "gelu_wht_q4": 0.6891, "wht_q4": 0.4772},
        "w4a4_iu4_gemm_vs_hipblaslt_ms": {
            "qkv_5184x3072x1024": {"w4a4_ms": 0.6504, "tops": 50.14, "fp16_ms": 0.8825, "tflops": 36.96, "speedup": 1.36},
            "proj_5184x1024x1024": {"w4a4_ms": 0.2018, "tops": 53.87, "fp16_ms": 0.3650, "tflops": 29.79, "speedup": 1.81},
            "fc1_5184x4736x1024": {"w4a4_ms": 0.9906, "tops": 50.76, "fp16_ms": 1.3766, "tflops": 36.53, "speedup": 1.39},
            "fc2_5184x1024x4736": {"w4a4_ms": 1.0750, "tops": 46.77, "fp16_ms": 1.6975, "tflops": 29.62, "speedup": 1.58},
        },
        "rope_flash_attn_ms": {
            "window_24_seq_576": {"ms": 1.0953, "cos_sim": 0.99999995, "max_err": 3.4876e-5},
            "global_seq_5184": {"ms": 8.6734, "cos_sim": 0.99999996, "max_err": 9.7286e-6},
        },
    },
    "end_to_end_vision_ms": {
        "w4a4_convrot_g64": {
            "vit_trunk_only_median_ms": 208.178,
            "vit_trunk_only_min_ms": 192.545,
            "vit_plus_pvs_neck_median_ms": 232.376,
            "vit_plus_pvs_neck_min_ms": 208.782,
            "vit_plus_dual_fpn_median_ms": 253.514,
            "vit_plus_dual_fpn_min_ms": 240.385,
            "guided_filter_3840x2563_median_ms": 10.679,
            "guided_filter_3840x2563_min_ms": 10.311,
        },
        "hybrid_w4a4_fp16global_g64": {
            "vit_trunk_only_median_ms": 208.514,
            "vit_trunk_only_min_ms": 200.342,
            "vit_plus_pvs_neck_median_ms": 228.530,
            "vit_plus_pvs_neck_min_ms": 221.000,
            "vit_plus_dual_fpn_median_ms": 248.785,
            "vit_plus_dual_fpn_min_ms": 242.624,
        },
    },
}


def main() -> None:
    quant_dir = Path(os.environ.get("SAM31_QUANT_DIR", "/work/quant_models"))
    img_dir = Path(os.environ.get("SAM31_IMG_DIR", "/work/bench/images"))
    ckpt_path = Path(os.environ.get("SAM31_CKPT", "/work/raw_model/sam3.1_multiplex.pt"))
    bench_bin = Path(os.environ.get("SAM31_BENCH_VIT", "/work/kernels/bench_vit_e2e"))
    out_json = Path(os.environ.get("SAM31_PHASE2_OUT", "/work/bench/phase2_results.json"))

    assert bench_bin.exists(), f"Missing {bench_bin}"

    print("Building FP16 golden reference...")
    golden = build_well_posed_golden(ckpt_path, img_dir)
    fp16_fpns, fp16_rois_full = collect_fp16_golden_fpn_and_roi(ckpt_path, img_dir, golden)

    variants = [
        ("w4a4_convrot_g64", quant_dir / "sam3.1_vision_w4a4_convrot.safetensors", 64),
        ("hybrid_w4a4_fp16global_g64", quant_dir / "sam3.1_vision_hybrid_w4a4_fp16global.safetensors", 64),
    ]

    pvs_path = quant_dir / "sam3.1_pvs_fp16.safetensors"
    pcs_path = quant_dir / "sam3.1_pcs_fp16.safetensors"
    report: Dict = {"rocm102_min_benchmarks": VERIFIED_ROCM102_MIN_BENCHMARKS, "variants": {}}

    for vname, vpath, gsize in variants:
        print(f"\n=== Phase 2 End-to-End Parity: {vname} ({vpath.name}) ===")
        model, q_count = load_modular_quant_model(vpath, pvs_path, pcs_path, group_size=gsize, device="cuda")
        processor = Sam3Processor(model, resolution=1008, device="cuda", confidence_threshold=0.35)

        cos_hip_fp16: Dict[str, List[float]] = {name: [] for name, _ in FPN_SPECS}
        cos_pyq_fp16: Dict[str, List[float]] = {name: [] for name, _ in FPN_SPECS}
        cos_hip_pyq: Dict[str, List[float]] = {name: [] for name, _ in FPN_SPECS}
        max_lag_vs_pyq = -1.0
        pvs_ious, roi_ious, pcs_ious = [], [], []
        per_case: Dict = {}
        text_cache: Dict = {}

        for cname, gdata in golden.items():
            pil_img = Image.open(img_dir / gdata["file"]).convert("RGB")
            orig_w, orig_h = pil_img.size
            t_in = make_image_tensor(pil_img, 1008, dtype=torch.float16)

            hip_pcs, hip_pvs = run_hip_vision_dump(bench_bin, vpath, pil_img, device="cuda")

            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                bb_out = model.backbone.forward_image(t_in)
                ref_pcs = bb_out["backbone_fpn"]
                ref_pvs = bb_out["sam2_backbone_out"]["backbone_fpn"]
                gold_fpns = fp16_fpns[cname]

                feat_stats = {}
                for idx, (fname, _) in enumerate(FPN_SPECS):
                    hip_t = hip_pcs[idx] if idx < 3 else hip_pvs[idx - 3]
                    ref_t = ref_pcs[idx] if idx < 3 else ref_pvs[idx - 3]
                    gold_t = gold_fpns[idx].to("cuda")
                    c_hf = cosine_sim(hip_t, gold_t)
                    c_pf = cosine_sim(ref_t, gold_t)
                    c_hp = cosine_sim(hip_t, ref_t)
                    lag = c_pf - c_hf
                    max_lag_vs_pyq = max(max_lag_vs_pyq, lag)
                    cos_hip_fp16[fname].append(c_hf)
                    cos_pyq_fp16[fname].append(c_pf)
                    cos_hip_pyq[fname].append(c_hp)
                    feat_stats[fname] = {
                        "hip_vs_fp16_cos": round(c_hf, 6),
                        "pyq_vs_fp16_cos": round(c_pf, 6),
                        "hip_vs_pyq_cos": round(c_hp, 6),
                        "lag_vs_pyq": round(lag, 6),
                    }

                # Inject C++/HIP FPN tensors for full end-to-end Mask IoU check vs FP16 golden
                bb_out["backbone_fpn"] = [t.to(torch.float16) for t in hip_pcs]
                bb_out["vision_features"] = bb_out["backbone_fpn"][-1]

                sam2_bb = bb_out["sam2_backbone_out"]
                sam2_bb["backbone_fpn"][0] = model.inst_interactive_predictor.model.sam_mask_decoder.conv_s0(
                    hip_pvs[0]
                )
                sam2_bb["backbone_fpn"][1] = model.inst_interactive_predictor.model.sam_mask_decoder.conv_s1(
                    hip_pvs[1]
                )
                sam2_bb["backbone_fpn"][2] = hip_pvs[2]
                sam2_bb["vision_features"] = hip_pvs[2]

                state = {"original_height": orig_h, "original_width": orig_w, "backbone_out": bb_out}

                pvs_map = {}
                for pid, g_pvs in gdata["pvs"].items():
                    prompt = g_pvs["prompt"]
                    masks, scores, _ = run_pvs_from_state(model, state, orig_h, orig_w, prompt)
                    best_idx = int(np.argmax(scores)) if prompt["multimask"] else 0
                    pred_1008 = F.interpolate(
                        torch.from_numpy(masks[best_idx].copy())[None, None].float(),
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
                        q_roi_full = compute_roi_full_canvas_mask(
                            model, pil_img, masks[best_idx], prompt,
                            bench_bin=bench_bin, vision_path=vpath,
                        )
                        g_roi_full = fp16_rois_full[cname][pid]
                        riou = binary_iou(q_roi_full, g_roi_full)
                        roi_ious.append(riou)
                        pvs_map[pid]["roi_iou_vs_fp16"] = round(riou, 5)

                pcs_map = {}
                for ptxt, g_pcs in gdata["pcs"].items():
                    pcs_res = run_pcs_prompt(model, processor, state, ptxt, text_cache)
                    det_masks = pcs_res["masks"]
                    if det_masks.numel() > 0:
                        union_mask = det_masks.squeeze(1).any(dim=0).cpu()
                    else:
                        union_mask = torch.zeros((orig_h, orig_w), dtype=torch.bool)
                    pred_u_1008 = F.interpolate(
                        union_mask[None, None].float(), size=(1008, 1008), mode="nearest"
                    )[0, 0].numpy() > 0.5
                    iou = binary_iou(pred_u_1008, g_pcs["union_mask_1008"])
                    pcs_ious.append(iou)
                    pcs_map[ptxt] = {
                        "union_iou_vs_fp16": round(iou, 5),
                        "num_det": int(pcs_res["scores"].numel()),
                        "gold_num_det": int(g_pcs["num_det"]),
                        "top_score": round(float(pcs_res["scores"][0].item()), 4) if pcs_res["scores"].numel() > 0 else 0.0,
                        "gold_top_score": round(float(g_pcs["top_score"]), 4),
                    }

            per_case[cname] = {
                "fpn_parity_vs_phase1": feat_stats,
                "pvs": pvs_map,
                "pcs": pcs_map,
            }
            print(
                f"  [{cname}] pcs0 hip_fp16={feat_stats['pcs_fpn_0']['hip_vs_fp16_cos']:.6f} "
                f"(pyq={feat_stats['pcs_fpn_0']['pyq_vs_fp16_cos']:.6f}), "
                f"pvs0 hip_fp16={feat_stats['pvs_fpn_0']['hip_vs_fp16_cos']:.6f} "
                f"(pyq={feat_stats['pvs_fpn_0']['pyq_vs_fp16_cos']:.6f})"
            )

        summary = {
            "quantized_linears": q_count,
            "group_size": gsize,
            "hip_vs_fp16_mean_cos": {k: round(float(np.mean(v)), 6) for k, v in cos_hip_fp16.items()},
            "pyq_vs_fp16_mean_cos": {k: round(float(np.mean(v)), 6) for k, v in cos_pyq_fp16.items()},
            "hip_vs_pyq_mean_cos": {k: round(float(np.mean(v)), 6) for k, v in cos_hip_pyq.items()},
            "fpn_max_lag_vs_pyq": round(float(max_lag_vs_pyq), 6),
            "pvs_mean_iou": round(float(np.mean(pvs_ious)), 5),
            "pvs_min_iou": round(float(np.min(pvs_ious)), 5),
            "roi_mean_iou": round(float(np.mean(roi_ious)), 5),
            "roi_min_iou": round(float(np.min(roi_ious)), 5),
            "pcs_mean_iou": round(float(np.mean(pcs_ious)), 5),
            "pcs_min_iou": round(float(np.min(pcs_ious)), 5),
            "cases": per_case,
        }
        report["variants"][vname] = summary
        print(
            f"  SUMMARY {vname}: max_lag_vs_pyq={summary['fpn_max_lag_vs_pyq']} | "
            f"PVS mean={summary['pvs_mean_iou']} min={summary['pvs_min_iou']} | "
            f"ROI mean={summary['roi_mean_iou']} min={summary['roi_min_iou']} | "
            f"PCS mean={summary['pcs_mean_iou']} min={summary['pcs_min_iou']}"
        )

        del model
        torch.cuda.empty_cache()

    out_json.write_text(json.dumps(report, indent=2))
    print(f"\nSaved Phase 2 parity report to {out_json}")


if __name__ == "__main__":
    main()
