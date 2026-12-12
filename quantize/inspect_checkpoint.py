#!/usr/bin/env python3
"""Inspect facebook/sam3.1 checkpoint tensor inventory, ViT linear dimensions, and PVS/PCS loading."""

import inspect
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import torch


def classify_key(key: str) -> str:
    """Classify a state_dict key into high-level SAM 3.1 module buckets."""
    # Vision backbone (detector.backbone.vision_backbone.* or tracker/backbone.*)
    if "vision_backbone" in key or key.startswith("backbone.visual"):
        if ".neck." in key or ".convs." in key or "fpn" in key:
            return "vision_fpn_neck"
        if "trunk.blocks." in key:
            return "vision_vit_blocks"
        return "vision_backbone_stem_pos"

    if "language_backbone" in key or "text_encoder" in key:
        return "pcs_clip_text_encoder"

    if key.startswith("detector."):
        if "geometry_encoder" in key:
            return "pcs_geometry_encoder"
        if "transformer.encoder" in key:
            return "pcs_detr_encoder"
        if "transformer.decoder" in key:
            return "pcs_detr_decoder"
        if "segmentation_head" in key:
            return "pcs_segmentation_head"
        if "dot_prod_scoring" in key or "class_embed" in key or "bbox_embed" in key:
            return "pcs_scoring_and_heads"
        return "pcs_other"

    if key.startswith("tracker.") or key.startswith("sam_prompt_encoder") or key.startswith("sam_mask_decoder"):
        if "sam_prompt_encoder" in key:
            return "pvs_prompt_encoder"
        if "sam_mask_decoder" in key:
            return "pvs_mask_decoder"
        if "maskmem" in key or "memory_attention" in key or "memory_encoder" in key or "mask_downsample" in key:
            return "video_memory_modules"
        if "obj_ptr" in key or "no_obj" in key or "no_mem" in key or "mask_downsample" in key:
            return "video_obj_ptr_and_tokens"
        return "tracker_other"

    # Top-level multiplex keys (if checkpoint has no tracker. prefix)
    if any(p in key for p in ["sam_prompt_encoder"]):
        return "pvs_prompt_encoder"
    if any(p in key for p in ["sam_mask_decoder"]):
        return "pvs_mask_decoder"
    if any(p in key for p in ["maskmem", "memory_attention", "memory_encoder", "mask_downsample"]):
        return "video_memory_modules"
    if any(p in key for p in ["obj_ptr", "no_obj", "no_mem", "multiplex"]):
        return "video_obj_ptr_and_tokens"

    return "other"


def main() -> None:
    ckpt_path = Path(os.environ.get("SAM31_CKPT", "/work/raw_model/sam3.1_multiplex.pt"))
    cfg_path = Path(os.environ.get("SAM31_CONFIG", "/work/raw_model/config.json"))
    out_path = Path(os.environ.get("SAM31_INVENTORY_OUT", "/work/bench/checkpoint_inventory.json"))
    out_path.parent.mkdir(parents=True, exist_ok=True)

    raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    top_type = type(raw).__name__
    top_keys = list(raw.keys()) if isinstance(raw, dict) else []
    if isinstance(raw, dict) and "model" in raw and isinstance(raw["model"], dict):
        sd = raw["model"]
        wrapped_in_model_key = True
    else:
        sd = raw
        wrapped_in_model_key = False

    buckets = defaultdict(lambda: {"tensors": 0, "params": 0, "bytes_fp32": 0, "dtypes": set()})
    prefix_counts = defaultdict(lambda: {"tensors": 0, "params": 0})
    vit_linears = []
    all_keys_sample = []

    total_params = 0
    total_bytes = 0

    for k, v in sorted(sd.items()):
        if not isinstance(v, torch.Tensor):
            continue
        n = v.numel()
        b = n * v.element_size()
        total_params += n
        total_bytes += b

        bucket = classify_key(k)
        buckets[bucket]["tensors"] += 1
        buckets[bucket]["params"] += n
        buckets[bucket]["bytes_fp32"] += n * 4
        buckets[bucket]["dtypes"].add(str(v.dtype))

        parts = k.split(".")
        pref = ".".join(parts[:2]) if len(parts) >= 2 else parts[0]
        prefix_counts[pref]["tensors"] += 1
        prefix_counts[pref]["params"] += n

        if len(all_keys_sample) < 40:
            all_keys_sample.append({"key": k, "shape": list(v.shape), "dtype": str(v.dtype)})

        if "trunk.blocks." in k and k.endswith(".weight") and v.ndim == 2:
            out_f, in_f = v.shape
            vit_linears.append({
                "key": k,
                "shape": [out_f, in_f],
                "dtype": str(v.dtype),
                "div64": (in_f % 64 == 0),
                "div128": (in_f % 128 == 0),
                "out_div16": (out_f % 16 == 0),
                "in_div16": (in_f % 16 == 0),
            })

    bucket_summary = {}
    for bname, info in sorted(buckets.items(), key=lambda x: -x[1]["params"]):
        bucket_summary[bname] = {
            "tensors": info["tensors"],
            "params": info["params"],
            "params_m": round(info["params"] / 1e6, 3),
            "size_fp32_mb": round(info["bytes_fp32"] / (1024 ** 2), 2),
            "size_fp16_mb": round(info["params"] * 2 / (1024 ** 2), 2),
            "dtypes": sorted(info["dtypes"]),
        }

    # Check tracker / PVS keys specifically
    pvs_keys = [
        {"key": k, "shape": list(v.shape), "dtype": str(v.dtype)}
        for k, v in sorted(sd.items())
        if isinstance(v, torch.Tensor) and ("sam_prompt_encoder" in k or "sam_mask_decoder" in k)
    ]

    # Check detector vs tracker key prefixes
    top_prefixes = sorted({k.split(".")[0] for k in sd.keys()})

    # Inspect ref_sam3 loading compatibility
    ref_sam3_info = {}
    try:
        import sam3
        from sam3 import model_builder
        from sam3.model.sam1_task_predictor import SAM3InteractiveImagePredictor

        ref_sam3_info["sam3_file"] = sam3.__file__
        ref_sam3_info["SAM3InteractiveImagePredictor_methods"] = [
            m for m in dir(SAM3InteractiveImagePredictor) if not m.startswith("_")
        ]
        ref_sam3_info["SAM3InteractiveImagePredictor_predict_sig"] = str(
            inspect.signature(SAM3InteractiveImagePredictor.predict)
        )

        # Dry-check build_sam3_image_model (PCS) on GPU
        img_model = model_builder.build_sam3_image_model(
            device="cuda",
            eval_mode=True,
            checkpoint_path=None,
            load_from_HF=False,
            enable_segmentation=True,
            enable_inst_interactivity=False,
        )
        pcs_ckpt = {
            k.replace("detector.", ""): v
            for k, v in sd.items()
            if k.startswith("detector.")
            and "interactive_convs" not in k
            and "propagation_convs" not in k
        }
        missing_pcs, unexpected_pcs = img_model.load_state_dict(pcs_ckpt, strict=False)
        ref_sam3_info["pcs_image_model_load"] = {
            "mapped_keys": len(pcs_ckpt),
            "missing_count": len(missing_pcs),
            "missing_sample": missing_pcs[:20],
            "unexpected_count": len(unexpected_pcs),
            "unexpected_sample": unexpected_pcs[:20],
        }
        del img_model

        # Dry-check build_sam3_multiplex_video_model (PVS + shared backbone) on GPU
        mpx_model = model_builder.build_sam3_multiplex_video_model(
            checkpoint_path=None,
            load_from_HF=False,
            strict_state_dict_loading=False,
            device="cuda",
        )
        mpx_ckpt = {
            k.replace("tracker.", ""): v
            for k, v in sd.items()
            if k.startswith("tracker.") or k.startswith("detector.backbone.vision_backbone.")
        }
        # Note: in VideoTrackingMultiplex, backbone keys are under backbone.visual.*
        missing_mpx, unexpected_mpx = mpx_model.load_state_dict(sd, strict=False)
        ref_sam3_info["multiplex_model_raw_load"] = {
            "missing_count": len(missing_mpx),
            "missing_sample": missing_mpx[:20],
            "unexpected_count": len(unexpected_mpx),
            "unexpected_sample": unexpected_mpx[:20],
        }
        del mpx_model
    except Exception as exc:
        ref_sam3_info["error"] = repr(exc)

    vit_summary = {
        "linear_count": len(vit_linears),
        "all_in_div64": all(x["div64"] for x in vit_linears),
        "all_in_div128": all(x["div128"] for x in vit_linears),
        "all_wmma16_aligned": all(x["out_div16"] and x["in_div16"] for x in vit_linears),
        "unique_shapes": sorted({tuple(x["shape"]) for x in vit_linears}),
        "sample_block0": [x for x in vit_linears if ".blocks.0." in x["key"]],
    }

    cfg = {}
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text())

    inventory = {
        "checkpoint_path": str(ckpt_path),
        "file_size_bytes": ckpt_path.stat().st_size,
        "top_type": top_type,
        "top_keys": top_keys[:20],
        "wrapped_in_model_key": wrapped_in_model_key,
        "total_tensors": len(sd),
        "total_params": total_params,
        "total_params_m": round(total_params / 1e6, 3),
        "total_bytes_in_ckpt": total_bytes,
        "top_prefixes": top_prefixes,
        "prefix_counts": {k: v for k, v in sorted(prefix_counts.items())},
        "buckets": bucket_summary,
        "vit_linears_summary": vit_summary,
        "pvs_key_count": len(pvs_keys),
        "pvs_keys_sample": pvs_keys[:30],
        "ref_sam3_compatibility": ref_sam3_info,
        "config_top_keys": list(cfg.keys()) if isinstance(cfg, dict) else [],
        "sample_keys": all_keys_sample,
    }

    out_path.write_text(json.dumps(inventory, indent=2))
    print(f"Wrote inventory to {out_path}")
    print(f"Total params: {total_params:,} ({total_params/1e6:.2f}M), file bytes: {ckpt_path.stat().st_size:,}")
    print("Top prefixes:", top_prefixes)
    print("ViT linear summary:", json.dumps(vit_summary, indent=2))
    print("Buckets:")
    for k, v in bucket_summary.items():
        print(f"  {k:28s}: {v['params_m']:8.3f}M params | {v['tensors']:4d} tensors | FP16={v['size_fp16_mb']:7.2f} MB | dtypes={v['dtypes']}")
    for key in ("pcs_image_model_load", "multiplex_model_raw_load"):
        if key in ref_sam3_info:
            info = ref_sam3_info[key]
            print(f"{key}: missing={info['missing_count']}, unexpected={info['unexpected_count']}")
            if info["missing_sample"]:
                print("  missing sample:", info["missing_sample"][:5])
            if info["unexpected_sample"]:
                print("  unexpected sample:", info["unexpected_sample"][:5])


if __name__ == "__main__":
    main()
