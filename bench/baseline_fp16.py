#!/usr/bin/env python3
"""Tuned FP16/BF16 reference baseline & 2K/4K golden suite for SAM 3.1 on Strix Halo (gfx1151)."""

import json
import os
import statistics
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import v2

from sam3 import model_builder
from sam3.model.sam3_image_processor import Sam3Processor


TEST_CASES = [
    {
        "name": "truck_1800",
        "file": "truck.jpg",
        "pvs_prompts": [
            {
                "id": "truck_1pt",
                "points": [[0.50, 0.55]],
                "labels": [1],
                "box": None,
                "multimask": True,
            },
            {
                "id": "truck_3pt_pos_neg",
                "points": [[0.50, 0.55], [0.35, 0.65], [0.55, 0.30]],
                "labels": [1, 1, 0],
                "box": None,
                "multimask": False,
            },
            {
                "id": "truck_box",
                "points": None,
                "labels": None,
                "box": [0.18, 0.30, 0.85, 0.85],
                "multimask": False,
            },
        ],
        "pcs_prompts": ["truck", "tire", "person"],
    },
    {
        "name": "cat_2k",
        "file": "cat_unsplash_2k.jpg",
        "pvs_prompts": [
            {
                "id": "cat_1pt",
                "points": [[0.52, 0.50]],
                "labels": [1],
                "box": None,
                "multimask": True,
            },
            {
                "id": "cat_3pt",
                "points": [[0.52, 0.50], [0.42, 0.32], [0.10, 0.15]],
                "labels": [1, 1, 0],
                "box": None,
                "multimask": False,
            },
            {
                "id": "cat_box",
                "points": None,
                "labels": None,
                "box": [0.15, 0.10, 0.85, 0.95],
                "multimask": False,
            },
        ],
        "pcs_prompts": ["cat", "eye", "nose"],
    },
    {
        "name": "landscape_4k",
        "file": "landscape_4k.jpg",
        "pvs_prompts": [
            {
                "id": "lake_1pt",
                "points": [[0.50, 0.78]],
                "labels": [1],
                "box": None,
                "multimask": True,
            },
            {
                "id": "mountain_3pt",
                "points": [[0.50, 0.32], [0.65, 0.35], [0.50, 0.80]],
                "labels": [1, 1, 0],
                "box": None,
                "multimask": False,
            },
            {
                "id": "tree_box",
                "points": None,
                "labels": None,
                "box": [0.05, 0.45, 0.35, 0.95],
                "multimask": False,
            },
        ],
        "pcs_prompts": ["mountain", "lake", "tree"],
    },
]


def load_sam31_image_model(ckpt_path: Path, dtype: torch.dtype, device: str = "cuda"):
    """Load sam3.1_multiplex.pt into Sam3Image with PVS interactivity + PCS enabled."""
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if "model" in sd and isinstance(sd["model"], dict):
        sd = sd["model"]

    model = model_builder.build_sam3_image_model(
        device="cpu",
        eval_mode=True,
        checkpoint_path=None,
        load_from_HF=False,
        enable_segmentation=True,
        enable_inst_interactivity=True,
    )

    mapped = {}
    for k, v in sd.items():
        if k.startswith("detector."):
            nk = k.replace("detector.", "")
            if "propagation_convs" in nk:
                continue
            nk = nk.replace("interactive_convs", "sam2_convs")
            mapped[nk] = v
        elif k.startswith("tracker.model.interactive_sam_prompt_encoder."):
            mapped[
                k.replace(
                    "tracker.model.interactive_sam_prompt_encoder.",
                    "inst_interactive_predictor.model.sam_prompt_encoder.",
                )
            ] = v
        elif k.startswith("tracker.model.interactive_sam_mask_decoder."):
            mapped[
                k.replace(
                    "tracker.model.interactive_sam_mask_decoder.",
                    "inst_interactive_predictor.model.sam_mask_decoder.",
                )
            ] = v
        elif k == "tracker.model.interactivity_no_mem_embed":
            mapped["inst_interactive_predictor.model.no_mem_embed"] = v

    missing, unexpected = model.load_state_dict(mapped, strict=False)
    bad_missing = [
        k
        for k in missing
        if not k.startswith("inst_interactive_predictor.model.")
        and "convs.3." not in k
        and "sam2_convs.3." not in k
    ]
    bad_pvs_missing = [
        k
        for k in missing
        if "sam_prompt_encoder" in k or "sam_mask_decoder" in k or "no_mem_embed" in k
    ]
    assert not bad_missing, f"Unexpected missing detector keys: {bad_missing}"
    assert not bad_pvs_missing, f"Unexpected missing PVS keys: {bad_pvs_missing}"
    assert not unexpected, f"Unexpected keys: {unexpected}"

    # Keep model in float32 for official torch.autocast("cuda", dtype=dtype) compatibility
    # (decoder.py explicitly uses autocast(enabled=False) on forward_ffn).
    model = model.to(device).eval()
    return model


def bench_ms(fn, warmup: int = 3, iters: int = 10) -> Dict[str, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    return {
        "median_ms": round(statistics.median(times), 3),
        "min_ms": round(min(times), 3),
        "mean_ms": round(statistics.mean(times), 3),
    }


def probe_sdpa_backends(dtype: torch.dtype) -> Dict[str, object]:
    """Check which PyTorch SDPA backends work & how fast they run for ViT global/window shapes."""
    from torch.nn.attention import SDPBackend, sdpa_kernel

    results = {}
    for label, seq in [("window_576", 576), ("global_5184", 5184)]:
        q = torch.randn(1, 16, seq, 64, device="cuda", dtype=dtype)
        k = torch.randn(1, 16, seq, 64, device="cuda", dtype=dtype)
        v = torch.randn(1, 16, seq, 64, device="cuda", dtype=dtype)
        results[label] = {}
        for name, backend in [
            ("flash", SDPBackend.FLASH_ATTENTION),
            ("efficient", SDPBackend.EFFICIENT_ATTENTION),
            ("math", SDPBackend.MATH),
        ]:
            try:
                with sdpa_kernel([backend]):
                    stats = bench_ms(lambda: F.scaled_dot_product_attention(q, k, v), warmup=2, iters=6)
                results[label][name] = {"supported": True, **stats}
            except Exception as exc:
                results[label][name] = {"supported": False, "error": str(exc)[:180]}
    return results


def make_image_tensor(img: Image.Image, resolution: int, dtype: torch.dtype, device: str = "cuda") -> torch.Tensor:
    t = v2.functional.to_image(img).to(device)
    t = v2.Resize(size=(resolution, resolution))(t)
    t = v2.ToDtype(torch.float32, scale=True)(t)
    t = v2.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])(t)
    return t.unsqueeze(0)


def run_pvs_from_state(model, state: Dict, orig_h: int, orig_w: int, prompt: Dict):
    pts = None
    lbls = None
    box = None
    if prompt["points"] is not None:
        pts = np.array([[p[0] * orig_w, p[1] * orig_h] for p in prompt["points"]], dtype=np.float32)
        lbls = np.array(prompt["labels"], dtype=np.int32)
    if prompt["box"] is not None:
        b = prompt["box"]
        box = np.array([b[0] * orig_w, b[1] * orig_h, b[2] * orig_w, b[3] * orig_h], dtype=np.float32)

    masks, scores, low_res = model.predict_inst(
        state,
        point_coords=pts,
        point_labels=lbls,
        box=box,
        mask_input=None,
        multimask_output=prompt["multimask"],
        return_logits=True,
        normalize_coords=True,
    )
    return masks, scores, low_res


def run_pcs_prompt(model, processor: Sam3Processor, state: Dict, prompt_text: str, text_cache: Dict):
    if prompt_text not in text_cache:
        text_cache[prompt_text] = model.backbone.forward_text([prompt_text], device="cuda")
    state_copy = {
        "original_height": state["original_height"],
        "original_width": state["original_width"],
        "backbone_out": {
            **state["backbone_out"],
            **text_cache[prompt_text],
        },
        "geometric_prompt": model._get_dummy_prompt(),
    }
    res = processor._forward_grounding(state_copy)
    return res


def two_stage_roi_refine(
    model,
    pil_img: Image.Image,
    coarse_logits_full: np.ndarray,
    prompt: Dict,
    dtype: torch.dtype,
    pad_frac: float = 0.20,
) -> Dict[str, object]:
    """Run native-res 2K/4K ROI crop pass seeded with coarse mask logits + remapped clicks."""
    orig_w, orig_h = pil_img.size
    bin_mask = coarse_logits_full > 0.0
    ys, xs = np.where(bin_mask)
    if len(ys) == 0:
        return {"skipped": True, "reason": "empty_coarse_mask"}

    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    bw, bh = max(1, x1 - x0 + 1), max(1, y1 - y0 + 1)
    cx0 = max(0, int(x0 - bw * pad_frac))
    cy0 = max(0, int(y0 - bh * pad_frac))
    cx1 = min(orig_w, int(x1 + bw * pad_frac))
    cy1 = min(orig_h, int(y1 + bh * pad_frac))
    crop_w, crop_h = cx1 - cx0, cy1 - cy0

    t0 = time.perf_counter()
    crop_pil = pil_img.crop((cx0, cy0, cx1, cy1))
    crop_tensor = make_image_tensor(crop_pil, 1008, dtype=dtype)
    with torch.inference_mode(), torch.autocast("cuda", dtype=dtype):
        crop_bb = model.backbone.forward_image(crop_tensor)
        sam2_bb = crop_bb["sam2_backbone_out"]
        sam2_bb["backbone_fpn"][0] = model.inst_interactive_predictor.model.sam_mask_decoder.conv_s0(
            sam2_bb["backbone_fpn"][0]
        )
        sam2_bb["backbone_fpn"][1] = model.inst_interactive_predictor.model.sam_mask_decoder.conv_s1(
            sam2_bb["backbone_fpn"][1]
        )
    crop_state = {
        "original_height": crop_h,
        "original_width": crop_w,
        "backbone_out": crop_bb,
    }

    # Remap coarse mask logits inside crop to prompt_encoder.mask_input_size (288x288 for 1008/14=72)
    mask_in_hw = tuple(model.inst_interactive_predictor.model.sam_prompt_encoder.mask_input_size)
    coarse_crop_t = torch.from_numpy(coarse_logits_full[cy0:cy1, cx0:cx1]).float()[None, None]
    mask_in = F.interpolate(coarse_crop_t, size=mask_in_hw, mode="bilinear", align_corners=False).squeeze(0).numpy()

    pts = None
    lbls = None
    if prompt["points"] is not None:
        pts_list = []
        lbls_list = []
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

    with torch.inference_mode(), torch.autocast("cuda", dtype=dtype):
        crop_masks, crop_scores, _ = model.predict_inst(
            crop_state,
            point_coords=pts,
            point_labels=lbls,
            box=box,
            mask_input=mask_in,
            multimask_output=False,
            return_logits=True,
            normalize_coords=True,
        )
    torch.cuda.synchronize()
    roi_ms = (time.perf_counter() - t0) * 1000.0

    # IoU between coarse and refined inside crop
    refined_bin = crop_masks[0] > 0.0
    coarse_bin_crop = coarse_logits_full[cy0:cy1, cx0:cx1] > 0.0
    inter = np.logical_and(refined_bin, coarse_bin_crop).sum()
    union = np.logical_or(refined_bin, coarse_bin_crop).sum()
    iou_vs_coarse = float(inter / max(1, union))

    return {
        "skipped": False,
        "crop_box_xyxy": [cx0, cy0, cx1, cy1],
        "crop_size": [crop_w, crop_h],
        "roi_total_ms": round(roi_ms, 3),
        "refined_score": round(float(crop_scores[0]), 4),
        "iou_refined_vs_coarse_in_crop": round(iou_vs_coarse, 5),
        "refined_area_frac_in_crop": round(float(refined_bin.mean()), 4),
    }


def main() -> None:
    ckpt_path = Path(os.environ.get("SAM31_CKPT", "/work/raw_model/sam3.1_multiplex.pt"))
    img_dir = Path(os.environ.get("SAM31_IMG_DIR", "/work/bench/images"))
    golden_dir = Path(os.environ.get("SAM31_GOLDEN_DIR", "/work/bench/golden_fp16"))
    out_json = Path(os.environ.get("SAM31_BASELINE_OUT", "/work/bench/baseline_fp16_results.json"))
    golden_dir.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    results = {
        "device": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "env": {
            "ROCBLAS_USE_HIPBLASLT": os.environ.get("ROCBLAS_USE_HIPBLASLT"),
            "HSA_USE_SVM": os.environ.get("HSA_USE_SVM"),
            "MIOPEN_DEBUG_CONV_WINOGRAD": os.environ.get("MIOPEN_DEBUG_CONV_WINOGRAD"),
        },
        "sdpa_probe": {},
        "benchmarks": {},
        "cases": {},
    }

    print("Probing SDPA backends (float16)...")
    results["sdpa_probe"]["float16"] = probe_sdpa_backends(torch.float16)
    print(json.dumps(results["sdpa_probe"]["float16"], indent=2))

    golden_payload = {"images": {}}

    for dtype_name, dtype in [("float16", torch.float16), ("bfloat16", torch.bfloat16)]:
        print(f"\n=== Benchmarking {dtype_name} ===")
        model = load_sam31_image_model(ckpt_path, dtype=dtype, device="cuda")
        processor = Sam3Processor(model, resolution=1008, device="cuda", confidence_threshold=0.35)

        sample_img = Image.open(img_dir / TEST_CASES[0]["file"]).convert("RGB")
        img_tensor = make_image_tensor(sample_img, 1008, dtype=dtype)

        # 1. Benchmark ViT Trunk only and Vision Backbone + FPN
        with torch.inference_mode(), torch.autocast("cuda", dtype=dtype):
            trunk_stats = bench_ms(lambda: model.backbone.vision_backbone.trunk(img_tensor))
            bb_stats = bench_ms(lambda: model.backbone.forward_image(img_tensor))

            # Precompute backbone output once for PVS/PCS microbenchmarks
            bb_out = model.backbone.forward_image(img_tensor)
            sam2_bb = bb_out["sam2_backbone_out"]
            sam2_bb["backbone_fpn"][0] = model.inst_interactive_predictor.model.sam_mask_decoder.conv_s0(
                sam2_bb["backbone_fpn"][0]
            )
            sam2_bb["backbone_fpn"][1] = model.inst_interactive_predictor.model.sam_mask_decoder.conv_s1(
                sam2_bb["backbone_fpn"][1]
            )
            state_bench = {
                "original_height": sample_img.height,
                "original_width": sample_img.width,
                "backbone_out": bb_out,
            }

            pvs_1pt_stats = bench_ms(
                lambda: run_pvs_from_state(model, state_bench, sample_img.height, sample_img.width, TEST_CASES[0]["pvs_prompts"][0])
            )
            pvs_3pt_stats = bench_ms(
                lambda: run_pvs_from_state(model, state_bench, sample_img.height, sample_img.width, TEST_CASES[0]["pvs_prompts"][1])
            )
            pvs_box_stats = bench_ms(
                lambda: run_pvs_from_state(model, state_bench, sample_img.height, sample_img.width, TEST_CASES[0]["pvs_prompts"][2])
            )

            # CLIP text encoder timing (uncached)
            clip_stats = bench_ms(lambda: model.backbone.forward_text(["truck"], device="cuda"))
            text_out = model.backbone.forward_text(["truck"], device="cuda")
            state_pcs = {
                "original_height": sample_img.height,
                "original_width": sample_img.width,
                "backbone_out": {**bb_out, **text_out},
                "geometric_prompt": model._get_dummy_prompt(),
            }
            pcs_detr_stats = bench_ms(lambda: processor._forward_grounding(state_pcs))

        results["benchmarks"][dtype_name] = {
            "vit_trunk_1008_ms": trunk_stats,
            "vision_backbone_plus_fpn_1008_ms": bb_stats,
            "pvs_decode_1pt_ms": pvs_1pt_stats,
            "pvs_decode_3pt_ms": pvs_3pt_stats,
            "pvs_decode_box_ms": pvs_box_stats,
            "pcs_clip_text_ms": clip_stats,
            "pcs_detr_plus_seg_cached_text_ms": pcs_detr_stats,
        }
        print(json.dumps(results["benchmarks"][dtype_name], indent=2))

        # Generate golden outputs & 2K/4K ROI refinement tests on float16
        if dtype_name == "float16":
            text_cache = {}
            for case in TEST_CASES:
                cname = case["name"]
                pil_img = Image.open(img_dir / case["file"]).convert("RGB")
                orig_w, orig_h = pil_img.size
                t_in = make_image_tensor(pil_img, 1008, dtype=dtype)

                with torch.inference_mode(), torch.autocast("cuda", dtype=dtype):
                    bb_out = model.backbone.forward_image(t_in)
                    sam2_bb = bb_out["sam2_backbone_out"]
                    sam2_bb["backbone_fpn"][0] = model.inst_interactive_predictor.model.sam_mask_decoder.conv_s0(
                        sam2_bb["backbone_fpn"][0]
                    )
                    sam2_bb["backbone_fpn"][1] = model.inst_interactive_predictor.model.sam_mask_decoder.conv_s1(
                        sam2_bb["backbone_fpn"][1]
                    )
                    state = {
                        "original_height": orig_h,
                        "original_width": orig_w,
                        "backbone_out": bb_out,
                    }

                    pvs_golden = {}
                    pvs_summary = {}
                    for prompt in case["pvs_prompts"]:
                        masks, scores, low_res = run_pvs_from_state(model, state, orig_h, orig_w, prompt)
                        best_idx = int(np.argmax(scores))
                        best_mask_full = masks[best_idx]
                        pvs_golden[prompt["id"]] = {
                            "best_idx": best_idx,
                            "scores": torch.from_numpy(scores.copy()),
                            "low_res": torch.from_numpy(low_res[best_idx].copy()).to(torch.float16),
                            # Store 1008x1008 mask logits for compact exact golden comparison
                            "mask_1008": F.interpolate(
                                torch.from_numpy(best_mask_full.copy())[None, None].float(),
                                size=(1008, 1008),
                                mode="bilinear",
                                align_corners=False,
                            )[0, 0].to(torch.float16),
                        }
                        roi_info = two_stage_roi_refine(model, pil_img, best_mask_full, prompt, dtype=dtype)
                        pvs_summary[prompt["id"]] = {
                            "scores": [round(float(s), 4) for s in scores],
                            "best_score": round(float(scores[best_idx]), 4),
                            "fg_frac": round(float((best_mask_full > 0).mean()), 4),
                            "roi_refine": roi_info,
                        }

                    pcs_golden = {}
                    pcs_summary = {}
                    for ptxt in case["pcs_prompts"]:
                        pcs_res = run_pcs_prompt(model, processor, state, ptxt, text_cache)
                        # Store top-level masks at 1008x1008 if any detections found
                        det_masks = pcs_res["masks"]
                        if det_masks.numel() > 0:
                            union_mask = det_masks.squeeze(1).any(dim=0).cpu()
                        else:
                            union_mask = torch.zeros((orig_h, orig_w), dtype=torch.bool)
                        pcs_golden[ptxt] = {
                            "num_det": int(pcs_res["scores"].numel()),
                            "scores": pcs_res["scores"].detach().cpu(),
                            "boxes": pcs_res["boxes"].detach().cpu(),
                            "union_mask_1008": F.interpolate(
                                union_mask[None, None].float(),
                                size=(1008, 1008),
                                mode="nearest",
                            )[0, 0].bool(),
                        }
                        pcs_summary[ptxt] = {
                            "num_det": int(pcs_res["scores"].numel()),
                            "top_scores": [round(float(s), 4) for s in pcs_res["scores"][:5].tolist()],
                            "union_fg_frac": round(float(union_mask.float().mean().item()), 4),
                        }

                golden_payload["images"][cname] = {
                    "file": case["file"],
                    "orig_size": [orig_w, orig_h],
                    "pvs": pvs_golden,
                    "pcs": pcs_golden,
                }
                results["cases"][cname] = {
                    "orig_size": [orig_w, orig_h],
                    "pvs": pvs_summary,
                    "pcs": pcs_summary,
                }

        # Also measure pure-cast ViT trunk (no autocast FP32->dtype weight conversion)
        for p in model.backbone.vision_backbone.trunk.parameters():
            if p.is_floating_point():
                p.data = p.data.to(dtype=dtype)
        for b in model.backbone.vision_backbone.trunk.buffers():
            if b.is_floating_point():
                b.data = b.data.to(dtype=dtype)
        img_t_cast = img_tensor.to(dtype=dtype)
        with torch.inference_mode():
            trunk_pure_stats = bench_ms(lambda: model.backbone.vision_backbone.trunk(img_t_cast))
        results["benchmarks"][dtype_name]["vit_trunk_pure_cast_1008_ms"] = trunk_pure_stats
        print("vit_trunk_pure_cast_1008_ms:", trunk_pure_stats)

        del model
        torch.cuda.empty_cache()

    torch.save(golden_payload, golden_dir / "golden_fp16.pt")
    out_json.write_text(json.dumps(results, indent=2))
    print(f"\nSaved golden outputs to {golden_dir / 'golden_fp16.pt'}")
    print(f"Saved baseline JSON to {out_json}")


if __name__ == "__main__":
    main()
