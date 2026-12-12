#!/usr/bin/env python3
"""Ablation study of Per-Group ConvRot W4A4 and Hybrid FP16 configurations on SAM 3.1."""

import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from sam3.model import vitdet as _sam3_vitdet
from sam3.model.sam3_image_processor import Sam3Processor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quantize_sam31 import GLOBAL_ATTN_BLOCKS, block_index_from_key, build_hadamard_matrix  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))
from baseline_fp16 import (  # noqa: E402
    TEST_CASES,
    load_sam31_image_model,
    make_image_tensor,
    run_pcs_prompt,
    run_pvs_from_state,
)


def binary_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 1.0 if inter == 0 else 0.0
    return float(inter / union)


def quantize_weight_per_group(
    weight: torch.Tensor,
    h_mat: torch.Tensor,
    group_size: int,
    qmin: int = -8,
    qmax: int = 7,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize [N, K] weight with block Hadamard and per-(row, group) MSE-clipped INT4 scales."""
    n_out, k_in = weight.shape
    num_groups = k_in // group_size
    w_fp32 = weight.detach().to(device=h_mat.device, dtype=torch.float32)
    w_rot = (w_fp32.view(n_out, num_groups, group_size) @ h_mat)  # [N, G, g]

    grp_absmax = w_rot.abs().amax(dim=2, keepdim=True).clamp(min=1e-8)  # [N, G, 1]
    best_scales = grp_absmax / float(qmax)
    best_mse = torch.full((n_out, num_groups), float("inf"), dtype=torch.float32, device=w_rot.device)

    for ratio in torch.linspace(0.75, 1.00, 26, device=w_rot.device):
        cand_scale = (grp_absmax * ratio) / float(qmax)
        q = torch.clamp(torch.round(w_rot / cand_scale), qmin, qmax)
        mse = (w_rot - q * cand_scale).pow(2).mean(dim=2)
        better = mse < best_mse
        best_mse = torch.where(better, mse, best_mse)
        best_scales = torch.where(better.unsqueeze(2), cand_scale, best_scales)

    q_int8 = torch.clamp(torch.round(w_rot / best_scales), qmin, qmax).to(torch.int8)
    # Emulate float16 scale storage precision
    scales_fp16 = best_scales.squeeze(2).to(torch.float16).to(torch.float32)
    return q_int8, scales_fp16


class ConvRotGroupW4A4Linear(nn.Module):
    """Exact simulated Per-Group ConvRot W4A4 Linear matching gfx1151 iu4 WMMA math."""

    def __init__(
        self,
        orig_linear: nn.Linear,
        group_size: int,
        h_mat: torch.Tensor,
        svd_rank: int = 0,
    ) -> None:
        super().__init__()
        self.in_features = orig_linear.in_features
        self.out_features = orig_linear.out_features
        self.group_size = group_size
        self.num_groups = self.in_features // group_size
        self.h_mat = h_mat

        w_src = orig_linear.weight.detach()
        if svd_rank > 0:
            # Low-rank FP16 residual branch (SVDQuant style)
            u, s, vh = torch.linalg.svd(w_src.float().to(h_mat.device), full_matrices=False)
            u_r = u[:, :svd_rank] * s[:svd_rank].unsqueeze(0)
            v_r = vh[:svd_rank, :]
            self.register_buffer("svd_u", u_r.to(torch.float16))  # [N, r]
            self.register_buffer("svd_v", v_r.to(torch.float16))  # [r, K]
            w_res = w_src.float().to(h_mat.device) - (self.svd_u.float() @ self.svd_v.float())
            q_w, scale_w = quantize_weight_per_group(w_res, h_mat, group_size)
        else:
            self.svd_u = None
            self.svd_v = None
            q_w, scale_w = quantize_weight_per_group(w_src, h_mat, group_size)

        self.register_buffer("q_w", q_w.to(torch.float32))  # [N, G, g] exact int in [-8, 7]
        self.register_buffer("scale_w", scale_w)  # [N, G]
        if orig_linear.bias is not None:
            self.register_buffer("bias", orig_linear.bias.detach().to(device=h_mat.device, dtype=torch.float32))
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        orig_shape = x.shape
        x2d = x.reshape(-1, self.in_features).to(torch.float32)
        m = x2d.shape[0]
        g = self.group_size
        ng = self.num_groups

        x_rot = x2d.view(m, ng, g) @ self.h_mat  # [M, G, g]
        scale_a = x_rot.abs().amax(dim=2, keepdim=True).clamp(min=1e-8) / 7.0  # [M, G, 1]
        q_a = torch.clamp(torch.round(x_rot / scale_a), -8, 7)  # [M, G, g]
        scale_a_2d = scale_a.squeeze(2)  # [M, G]

        # Accumulate exact per-group integer dot products in FP32 (bounded <= 8192 per group)
        out = torch.zeros((m, self.out_features), dtype=torch.float32, device=x.device)
        chunk = 8
        for g0 in range(0, ng, chunk):
            g1 = min(ng, g0 + chunk)
            qa_c = q_a[:, g0:g1, :].permute(1, 0, 2)  # [C, M, g]
            qw_c = self.q_w[:, g0:g1, :].permute(1, 2, 0)  # [C, g, N]
            dots = torch.bmm(qa_c, qw_c)  # [C, M, N]
            sc = scale_a_2d[:, g0:g1].t().unsqueeze(2) * self.scale_w[:, g0:g1].t().unsqueeze(1)  # [C, M, N]
            out.add_((dots * sc).sum(dim=0))

        if self.svd_u is not None:
            out.add_((x2d @ self.svd_v.float().t()) @ self.svd_u.float().t())

        if self.bias is not None:
            out.add_(self.bias)
        return out.reshape(*orig_shape[:-1], self.out_features).to(orig_dtype)


_ORIG_ADDMM_ACT = _sam3_vitdet.addmm_act


def _patched_addmm_act(activation, linear, mat1):
    if isinstance(linear, ConvRotGroupW4A4Linear):
        y = linear(mat1)
        if activation in [torch.nn.functional.relu, torch.nn.ReLU]:
            return F.relu(y)
        if activation in [torch.nn.functional.gelu, torch.nn.GELU]:
            return F.gelu(y)
        raise ValueError(f"Unexpected activation {activation}")
    return _ORIG_ADDMM_ACT(activation, linear, mat1)


_sam3_vitdet.addmm_act = _patched_addmm_act


def derive_well_posed_pvs_prompts(
    pcs_masks: torch.Tensor,
    pcs_boxes: torch.Tensor,
    pcs_scores: torch.Tensor,
    orig_w: int,
    orig_h: int,
    prefix: str,
) -> List[Dict]:
    """Derive clean center-click, 2pos+1neg, and box PVS prompts from top FP16 PCS mask."""
    if pcs_scores.numel() == 0:
        return []
    top_i = int(torch.argmax(pcs_scores).item())
    m = pcs_masks[top_i, 0].cpu().numpy() > 0.5
    ys, xs = np.where(m)
    if len(ys) < 25:
        return []

    # Interior click: median x at median y within mask
    y_med = int(np.median(ys))
    xs_at_ymed = xs[ys == y_med]
    if len(xs_at_ymed) == 0:
        idx = len(ys) // 2
        cx, cy = float(xs[idx]), float(ys[idx])
    else:
        cx, cy = float(np.median(xs_at_ymed)), float(y_med)

    # Second positive point in upper/left quantile of mask, negative point outside bbox
    q25_idx = max(0, len(ys) // 4)
    p2x, p2y = float(xs[q25_idx]), float(ys[q25_idx])

    x0, y0, x1, y1 = [float(v) for v in pcs_boxes[top_i].tolist()]
    neg_x = float(np.clip(x0 - 0.08 * orig_w if x0 > 0.12 * orig_w else x1 + 0.08 * orig_w, 5, orig_w - 5))
    neg_y = float(np.clip(y0 - 0.08 * orig_h if y0 > 0.12 * orig_h else y1 + 0.08 * orig_h, 5, orig_h - 5))
    # Guarantee negative point is outside foreground mask
    if m[int(neg_y), int(neg_x)]:
        bg_ys, bg_xs = np.where(~m)
        if len(bg_ys) > 0:
            neg_x, neg_y = float(bg_xs[0]), float(bg_ys[0])

    return [
        {
            "id": f"{prefix}_1pt",
            "points": [[cx / orig_w, cy / orig_h]],
            "labels": [1],
            "box": None,
            "multimask": True,
        },
        {
            "id": f"{prefix}_3pt",
            "points": [[cx / orig_w, cy / orig_h], [p2x / orig_w, p2y / orig_h], [neg_x / orig_w, neg_y / orig_h]],
            "labels": [1, 1, 0],
            "box": None,
            "multimask": False,
        },
        {
            "id": f"{prefix}_box",
            "points": None,
            "labels": None,
            "box": [x0 / orig_w, y0 / orig_h, x1 / orig_w, y1 / orig_h],
            "multimask": False,
        },
    ]


def get_roi_crop_mask(
    model,
    pil_img: Image.Image,
    coarse_logits_full: np.ndarray,
    prompt: Dict,
    pad_frac: float = 0.20,
) -> np.ndarray:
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
        crop_masks, _, _ = model.predict_inst(
            crop_state,
            point_coords=pts,
            point_labels=lbls,
            box=box,
            mask_input=mask_in,
            multimask_output=False,
            return_logits=True,
            normalize_coords=True,
        )
    return crop_masks[0] > 0.0


def build_clean_golden(ckpt_path: Path, img_dir: Path) -> Dict:
    """Compute clean FP16 golden PCS, derived high-conf PVS, and 4K ROI crop masks."""
    model = load_sam31_image_model(ckpt_path, dtype=torch.float16, device="cuda")
    processor = Sam3Processor(model, resolution=1008, device="cuda", confidence_threshold=0.35)
    text_cache = {}
    golden = {}

    target_concepts = {
        "truck_1800": ("truck", ["truck", "tire", "person"]),
        "cat_2k": ("cat", ["cat", "eye", "nose"]),
        "landscape_4k": ("mountain", ["mountain", "lake", "tree"]),
    }

    for case in TEST_CASES:
        cname = case["name"]
        pil_img = Image.open(img_dir / case["file"]).convert("RGB")
        orig_w, orig_h = pil_img.size
        t_in = make_image_tensor(pil_img, 1008, dtype=torch.float16)

        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            bb_out = model.backbone.forward_image(t_in)
            sam2_bb = bb_out["sam2_backbone_out"]
            sam2_bb["backbone_fpn"][0] = model.inst_interactive_predictor.model.sam_mask_decoder.conv_s0(
                sam2_bb["backbone_fpn"][0]
            )
            sam2_bb["backbone_fpn"][1] = model.inst_interactive_predictor.model.sam_mask_decoder.conv_s1(
                sam2_bb["backbone_fpn"][1]
            )
            state = {"original_height": orig_h, "original_width": orig_w, "backbone_out": bb_out}

            main_concept, pcs_list = target_concepts[cname]
            pcs_gold = {}
            derived_prompts = []
            for ptxt in pcs_list:
                pcs_res = run_pcs_prompt(model, processor, state, ptxt, text_cache)
                det_masks = pcs_res["masks"]
                if det_masks.numel() > 0:
                    union_mask = det_masks.squeeze(1).any(dim=0).cpu()
                else:
                    union_mask = torch.zeros((orig_h, orig_w), dtype=torch.bool)
                pcs_gold[ptxt] = {
                    "num_det": int(pcs_res["scores"].numel()),
                    "union_mask_1008": F.interpolate(
                        union_mask[None, None].float(), size=(1008, 1008), mode="nearest"
                    )[0, 0].numpy() > 0.5,
                }
                if ptxt == main_concept:
                    derived_prompts.extend(
                        derive_well_posed_pvs_prompts(
                            det_masks, pcs_res["boxes"], pcs_res["scores"], orig_w, orig_h, main_concept
                        )
                    )
                if cname == "landscape_4k" and ptxt == "lake" and det_masks.numel() > 0:
                    # Also add a clean 1pt click on the actual lake mask
                    derived_prompts.extend(
                        derive_well_posed_pvs_prompts(
                            det_masks, pcs_res["boxes"], pcs_res["scores"], orig_w, orig_h, "lake"
                        )[:1]
                    )

            pvs_gold = {}
            roi_gold = {}
            for idx_p, prompt in enumerate(derived_prompts):
                masks, scores, _ = run_pvs_from_state(model, state, orig_h, orig_w, prompt)
                best_idx = int(np.argmax(scores)) if prompt["multimask"] else 0
                m_1008 = F.interpolate(
                    torch.from_numpy(masks[best_idx].copy())[None, None].float(),
                    size=(1008, 1008),
                    mode="bilinear",
                    align_corners=False,
                )[0, 0].numpy() > 0.0
                pvs_gold[prompt["id"]] = {
                    "prompt": prompt,
                    "score": float(scores[best_idx]),
                    "mask_1008": m_1008,
                }
                if idx_p == 0:
                    roi_gold[prompt["id"]] = get_roi_crop_mask(model, pil_img, masks[best_idx], prompt)

        golden[cname] = {
            "file": case["file"],
            "orig_size": [orig_w, orig_h],
            "pvs": pvs_gold,
            "roi": roi_gold,
            "pcs": pcs_gold,
        }

    del model
    torch.cuda.empty_cache()
    return golden


def apply_vit_quant_config(
    ckpt_path: Path,
    group_size: int,
    skip_blocks: Set[int],
    svd_fc2_rank: int = 0,
):
    """Load fresh FP32 model and convert selected ViT blocks to ConvRotGroupW4A4Linear."""
    model = load_sam31_image_model(ckpt_path, dtype=torch.float16, device="cpu")
    # Put non-quantized vision_backbone tensors in FP16 to match deployment precision
    for name, p in model.backbone.vision_backbone.named_parameters():
        if p.is_floating_point():
            p.data = p.data.to(torch.float16)
    for name, b in model.backbone.vision_backbone.named_buffers():
        if b.is_floating_point():
            b.data = b.data.to(torch.float16)

    h_mat = build_hadamard_matrix(group_size, device=torch.device("cuda"))
    q_count = 0
    for idx, blk in enumerate(model.backbone.vision_backbone.trunk.blocks):
        if idx in skip_blocks:
            continue
        for attr_path in [("attn", "qkv"), ("attn", "proj"), ("mlp", "fc1"), ("mlp", "fc2")]:
            parent = getattr(blk, attr_path[0])
            lin = getattr(parent, attr_path[1])
            rank = svd_fc2_rank if attr_path == ("mlp", "fc2") else 0
            qmod = ConvRotGroupW4A4Linear(lin, group_size=group_size, h_mat=h_mat, svd_rank=rank)
            setattr(parent, attr_path[1], qmod)
            q_count += 1

    model = model.to("cuda").eval()
    return model, q_count


def evaluate_config(model, img_dir: Path, golden: Dict) -> Dict:
    processor = Sam3Processor(model, resolution=1008, device="cuda", confidence_threshold=0.35)
    text_cache = {}
    pvs_ious, roi_ious, pcs_ious = [], [], []
    details = {}

    for cname, gdata in golden.items():
        pil_img = Image.open(img_dir / gdata["file"]).convert("RGB")
        orig_w, orig_h = pil_img.size
        t_in = make_image_tensor(pil_img, 1008, dtype=torch.float16)

        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            bb_out = model.backbone.forward_image(t_in)
            sam2_bb = bb_out["sam2_backbone_out"]
            sam2_bb["backbone_fpn"][0] = model.inst_interactive_predictor.model.sam_mask_decoder.conv_s0(
                sam2_bb["backbone_fpn"][0]
            )
            sam2_bb["backbone_fpn"][1] = model.inst_interactive_predictor.model.sam_mask_decoder.conv_s1(
                sam2_bb["backbone_fpn"][1]
            )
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
                    q_roi = get_roi_crop_mask(model, pil_img, masks[best_idx], prompt)
                    g_roi = gdata["roi"][pid]
                    if q_roi.shape != g_roi.shape:
                        q_roi = F.interpolate(
                            torch.from_numpy(q_roi)[None, None].float(),
                            size=g_roi.shape,
                            mode="nearest",
                        )[0, 0].numpy() > 0.5
                    riou = binary_iou(q_roi, g_roi)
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
                }

        details[cname] = {"pvs": pvs_map, "pcs": pcs_map}

    return {
        "pvs_mean_iou": round(float(np.mean(pvs_ious)), 5),
        "pvs_min_iou": round(float(np.min(pvs_ious)), 5),
        "roi_mean_iou": round(float(np.mean(roi_ious)), 5),
        "roi_min_iou": round(float(np.min(roi_ious)), 5),
        "pcs_mean_iou": round(float(np.mean(pcs_ious)), 5),
        "pcs_min_iou": round(float(np.min(pcs_ious)), 5),
        "cases": details,
    }


def main() -> None:
    ckpt_path = Path(os.environ.get("SAM31_CKPT", "/work/raw_model/sam3.1_multiplex.pt"))
    img_dir = Path(os.environ.get("SAM31_IMG_DIR", "/work/bench/images"))
    out_json = Path(os.environ.get("SAM31_ABLATION_OUT", "/work/bench/ablation_w4a4_results.json"))

    print("Building clean high-confidence FP16 golden reference...")
    golden = build_clean_golden(ckpt_path, img_dir)
    for cname, g in golden.items():
        print(f"  {cname}: PVS prompts={[ (k, round(v['score'],3)) for k, v in g['pvs'].items() ]}")

    configs = [
        ("per_group_w4a4_g128", 128, set(), 0),
        ("per_group_w4a4_g64", 64, set(), 0),
        ("per_group_w4a4_g128_fp16global", 128, set(GLOBAL_ATTN_BLOCKS), 0),
        ("per_group_w4a4_g128_fp16_first_global", 128, {0} | set(GLOBAL_ATTN_BLOCKS), 0),
        ("per_group_w4a4_g64_fp16global", 64, set(GLOBAL_ATTN_BLOCKS), 0),
    ]

    results = {"configs": {}}
    best_mean = 0.0
    for name, gsize, skip, svd_r in configs:
        print(f"\n=== Ablating {name} (g={gsize}, skip={sorted(skip)}, svd_fc2={svd_r}) ===")
        model, q_count = apply_vit_quant_config(ckpt_path, gsize, skip, svd_fc2_rank=svd_r)
        res = evaluate_config(model, img_dir, golden)
        res["quantized_linears"] = q_count
        res["group_size"] = gsize
        res["skipped_blocks"] = sorted(skip)
        res["svd_fc2_rank"] = svd_r
        results["configs"][name] = res
        print(
            f"  -> PVS mean={res['pvs_mean_iou']} min={res['pvs_min_iou']} | "
            f"ROI mean={res['roi_mean_iou']} min={res['roi_min_iou']} | "
            f"PCS mean={res['pcs_mean_iou']} min={res['pcs_min_iou']}"
        )
        best_mean = max(best_mean, min(res["pvs_mean_iou"], res["pcs_mean_iou"]))
        del model
        torch.cuda.empty_cache()

    if best_mean < 0.990:
        name = "per_group_w4a4_g128_svd16_fc2"
        print(f"\n=== Bonus ablation {name} ===")
        model, q_count = apply_vit_quant_config(ckpt_path, 128, set(), svd_fc2_rank=16)
        res = evaluate_config(model, img_dir, golden)
        res["quantized_linears"] = q_count
        res["group_size"] = 128
        res["skipped_blocks"] = []
        res["svd_fc2_rank"] = 16
        results["configs"][name] = res
        print(
            f"  -> PVS mean={res['pvs_mean_iou']} min={res['pvs_min_iou']} | "
            f"ROI mean={res['roi_mean_iou']} min={res['roi_min_iou']} | "
            f"PCS mean={res['pcs_mean_iou']} min={res['pcs_min_iou']}"
        )
        del model
        torch.cuda.empty_cache()

    out_json.write_text(json.dumps(results, indent=2))
    print(f"\nSaved ablation results to {out_json}")


if __name__ == "__main__":
    main()
