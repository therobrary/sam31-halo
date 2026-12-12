#!/usr/bin/env python3
"""Verify exported per-group ConvRot W4A4 & Hybrid .safetensors parity vs FP16 golden."""

import json
import os
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file

from sam3 import model_builder
from sam3.model import vitdet as _sam3_vitdet
from sam3.model.sam3_image_processor import Sam3Processor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quantize_sam31 import build_hadamard_matrix  # noqa: E402
from ablate_w4a4 import (  # noqa: E402
    binary_iou,
    derive_well_posed_pvs_prompts,
    get_roi_crop_mask,
)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))
from baseline_fp16 import (  # noqa: E402
    TEST_CASES,
    load_sam31_image_model,
    make_image_tensor,
    run_pcs_prompt,
    run_pvs_from_state,
)


def unpack_int4_packed(packed: torch.Tensor) -> torch.Tensor:
    """Unpack uint8 [N, K//2] (low=even, high=odd two's complement int4) -> int8 [N, K]."""
    n_out, half_k = packed.shape
    lo = (packed << 4).to(torch.int8) >> 4
    hi = packed.to(torch.int8) >> 4
    out = torch.empty((n_out, half_k * 2), dtype=torch.int8, device=packed.device)
    out[:, 0::2] = lo
    out[:, 1::2] = hi
    return out


class LoadedConvRotGroupW4A4Linear(nn.Module):
    """Exact simulated Per-Group ConvRot W4A4 Linear loaded from exported .safetensors."""

    def __init__(
        self,
        qweight_packed: torch.Tensor,
        scales_w: torch.Tensor,
        bias: torch.Tensor | None,
        group_size: int,
        h_mat: torch.Tensor,
    ) -> None:
        super().__init__()
        q_w_int8 = unpack_int4_packed(qweight_packed)
        self.out_features, self.in_features = q_w_int8.shape
        self.group_size = group_size
        self.num_groups = self.in_features // group_size
        assert scales_w.shape == (self.out_features, self.num_groups), (
            f"Expected scales shape {(self.out_features, self.num_groups)}, got {tuple(scales_w.shape)}"
        )
        self.h_mat = h_mat
        self.register_buffer("q_w", q_w_int8.view(self.out_features, self.num_groups, group_size).to(torch.float32))
        self.register_buffer("scale_w", scales_w.to(torch.float32))
        if bias is not None:
            self.register_buffer("bias", bias.to(torch.float32))
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        orig_shape = x.shape
        x2d = x.reshape(-1, self.in_features).to(torch.float32)
        m = x2d.shape[0]
        g = self.group_size
        ng = self.num_groups

        x_rot = x2d.view(m, ng, g) @ self.h_mat
        scale_a = x_rot.abs().amax(dim=2, keepdim=True).clamp(min=1e-8) / 7.0
        q_a = torch.clamp(torch.round(x_rot / scale_a), -8, 7)
        scale_a_2d = scale_a.squeeze(2)

        out = torch.zeros((m, self.out_features), dtype=torch.float32, device=x.device)
        chunk = 8
        for g0 in range(0, ng, chunk):
            g1 = min(ng, g0 + chunk)
            qa_c = q_a[:, g0:g1, :].permute(1, 0, 2)
            qw_c = self.q_w[:, g0:g1, :].permute(1, 2, 0)
            dots = torch.bmm(qa_c, qw_c)
            sc = scale_a_2d[:, g0:g1].t().unsqueeze(2) * self.scale_w[:, g0:g1].t().unsqueeze(1)
            out.add_((dots * sc).sum(dim=0))

        if self.bias is not None:
            out.add_(self.bias)
        return out.reshape(*orig_shape[:-1], self.out_features).to(orig_dtype)


_ORIG_ADDMM_ACT = _sam3_vitdet.addmm_act


def _patched_addmm_act(activation, linear, mat1):
    if isinstance(linear, LoadedConvRotGroupW4A4Linear):
        y = linear(mat1)
        if activation in [torch.nn.functional.relu, torch.nn.ReLU]:
            return F.relu(y)
        if activation in [torch.nn.functional.gelu, torch.nn.GELU]:
            return F.gelu(y)
        raise ValueError(f"Unexpected activation {activation}")
    return _ORIG_ADDMM_ACT(activation, linear, mat1)


_sam3_vitdet.addmm_act = _patched_addmm_act


def load_modular_quant_model(
    vision_path: Path,
    pvs_path: Path,
    pcs_path: Path,
    group_size: int,
    device: str = "cuda",
):
    model = model_builder.build_sam3_image_model(
        device="cpu",
        eval_mode=True,
        checkpoint_path=None,
        load_from_HF=False,
        enable_segmentation=True,
        enable_inst_interactivity=True,
    )

    vis_sd = load_file(str(vision_path), device="cpu")
    pvs_sd = load_file(str(pvs_path), device="cpu")
    pcs_sd = load_file(str(pcs_path), device="cpu")

    q_stems = sorted({k[: -len(".qweight")] for k in vis_sd if k.endswith(".qweight")})
    regular_sd: Dict[str, torch.Tensor] = {}

    for k, v in vis_sd.items():
        if k.endswith(".qweight") or k.endswith(".scales"):
            continue
        nk = "backbone." + k.replace("interactive_convs", "sam2_convs")
        if nk.endswith("freqs_cis") and v.ndim >= 2 and v.shape[-1] == 2:
            v = torch.view_as_complex(v.to(torch.float32))
        else:
            v = v.to(torch.float32)
        regular_sd[nk] = v

    for k, v in pvs_sd.items():
        regular_sd[f"inst_interactive_predictor.model.{k}"] = v.to(torch.float32)

    for k, v in pcs_sd.items():
        regular_sd[k] = v.to(torch.float32)

    missing, unexpected = model.load_state_dict(regular_sd, strict=False)
    expected_q_weights = {f"backbone.{s}.weight" for s in q_stems}
    bad_missing = [
        k for k in missing
        if k not in expected_q_weights
        and "convs.3." not in k
        and "sam2_convs.3." not in k
        and not k.startswith("inst_interactive_predictor.model.")
    ]
    assert not bad_missing, f"Unexpected missing keys: {bad_missing}"
    assert not unexpected, f"Unexpected keys: {unexpected}"

    # Cast loaded vision_backbone FP16-exported tensors back to FP16 to match runtime precision
    for name, p in model.backbone.vision_backbone.named_parameters():
        if p.is_floating_point():
            p.data = p.data.to(torch.float16)
    for name, b in model.backbone.vision_backbone.named_buffers():
        if b.is_floating_point():
            b.data = b.data.to(torch.float16)

    h_mat = build_hadamard_matrix(group_size, device=torch.device(device))
    for s in q_stems:
        parts = ("backbone." + s).split(".")
        parent = model
        for p in parts[:-1]:
            parent = parent[int(p)] if p.isdigit() else getattr(parent, p)
        orig_mod = getattr(parent, parts[-1])
        bias = orig_mod.bias.data if orig_mod.bias is not None else None
        qmod = LoadedConvRotGroupW4A4Linear(
            qweight_packed=vis_sd[f"{s}.qweight"],
            scales_w=vis_sd[f"{s}.scales"],
            bias=bias,
            group_size=group_size,
            h_mat=h_mat,
        )
        setattr(parent, parts[-1], qmod)

    model = model.to(device).eval()
    return model, len(q_stems)


def build_well_posed_golden(ckpt_path: Path, img_dir: Path) -> Dict:
    """Build FP16 golden outputs for the 9 high-confidence PVS prompts, 3 ROI crops, and 9 PCS prompts."""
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
                    "top_score": float(pcs_res["scores"][0].item()) if pcs_res["scores"].numel() > 0 else 0.0,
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


def main() -> None:
    quant_dir = Path(os.environ.get("SAM31_QUANT_DIR", "/work/quant_models"))
    img_dir = Path(os.environ.get("SAM31_IMG_DIR", "/work/bench/images"))
    ckpt_path = Path(os.environ.get("SAM31_CKPT", "/work/raw_model/sam3.1_multiplex.pt"))
    out_json = Path(os.environ.get("SAM31_PARITY_OUT", "/work/bench/quant_parity_results.json"))

    print("Building well-posed FP16 golden reference...")
    golden = build_well_posed_golden(ckpt_path, img_dir)

    variants = [
        ("w4a4_convrot_g64", quant_dir / "sam3.1_vision_w4a4_convrot.safetensors", 64),
        ("w4a4_convrot_g128", quant_dir / "sam3.1_vision_w4a4_convrot_g128.safetensors", 128),
        ("hybrid_w4a4_fp16global_g64", quant_dir / "sam3.1_vision_hybrid_w4a4_fp16global.safetensors", 64),
        ("hybrid_w4a4_fp16global_g128", quant_dir / "sam3.1_vision_hybrid_w4a4_fp16global_g128.safetensors", 128),
    ]

    pvs_path = quant_dir / "sam3.1_pvs_fp16.safetensors"
    pcs_path = quant_dir / "sam3.1_pcs_fp16.safetensors"
    report = {"variants": {}}

    for vname, vpath, gsize in variants:
        print(f"\n=== Verifying exported {vname} ({vpath.name}, g={gsize}) ===")
        model, q_count = load_modular_quant_model(vpath, pvs_path, pcs_path, group_size=gsize, device="cuda")
        processor = Sam3Processor(model, resolution=1008, device="cuda", confidence_threshold=0.35)

        pvs_ious, roi_ious, pcs_ious = [], [], []
        per_case = {}
        text_cache = {}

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
                        "top_score": round(float(pcs_res["scores"][0].item()), 4) if pcs_res["scores"].numel() > 0 else 0.0,
                        "gold_top_score": round(float(g_pcs["top_score"]), 4),
                    }

            per_case[cname] = {"pvs": pvs_map, "pcs": pcs_map}

        summary = {
            "quantized_linears": q_count,
            "group_size": gsize,
            "file_size_mb": round(vpath.stat().st_size / (1024 ** 2), 2),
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
            f"  {vname}: PVS mean={summary['pvs_mean_iou']} min={summary['pvs_min_iou']} | "
            f"ROI mean={summary['roi_mean_iou']} min={summary['roi_min_iou']} | "
            f"PCS mean={summary['pcs_mean_iou']} min={summary['pcs_min_iou']}"
        )

        del model
        torch.cuda.empty_cache()

    out_json.write_text(json.dumps(report, indent=2))
    print(f"\nSaved verified parity report to {out_json}")


if __name__ == "__main__":
    main()
