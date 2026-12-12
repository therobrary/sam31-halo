#!/usr/bin/env python3
"""Offline Per-Group ConvRot W4A4 + Hybrid FP16 modular .safetensors exporter for facebook/sam3.1."""

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Dict, Set, Tuple

import torch
from safetensors.torch import save_file


GLOBAL_ATTN_BLOCKS = {7, 15, 23, 31}


def build_hadamard_matrix(n: int, device: torch.device = torch.device("cpu")) -> torch.Tensor:
    """Build normalized Sylvester Hadamard matrix H_n (H_n @ H_n^T = I_n) in float32."""
    assert n > 0 and (n & (n - 1)) == 0, f"Hadamard size must be power of 2, got {n}"
    h = torch.tensor([[1.0]], dtype=torch.float32, device=device)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / (n ** 0.5)


def convrot_quantize_w4_per_group(
    weight: torch.Tensor,
    h_mat: torch.Tensor,
    group_size: int,
    qmin: int = -8,
    qmax: int = 7,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """
    Apply block-wise Regular Hadamard Transform to weight [N, K] along K,
    find MSE-optimal per-(row, group) symmetric INT4 scale [N, K//g],
    and pack two signed 4-bit nibbles per uint8 byte (low = even col, high = odd col).
    """
    assert weight.ndim == 2
    n_out, k_in = weight.shape
    assert k_in % group_size == 0, f"K={k_in} not divisible by group_size={group_size}"
    assert k_in % 2 == 0
    num_groups = k_in // group_size

    w_fp32 = weight.detach().to(device=h_mat.device, dtype=torch.float32)
    w_rot = w_fp32.view(n_out, num_groups, group_size) @ h_mat  # [N, G, g]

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

    q_int8 = torch.clamp(torch.round(w_rot / best_scales), qmin, qmax).to(torch.int8).view(n_out, k_in)

    # Pack 2 signed 4-bit integers per uint8 byte: lo = even col, hi = odd col
    lo = q_int8[:, 0::2].to(torch.uint8) & 0x0F
    hi = q_int8[:, 1::2].to(torch.uint8) & 0x0F
    packed = (lo | (hi << 4)).cpu().contiguous()

    mean_mse = float(best_mse.mean().item())
    return packed, best_scales.squeeze(2).to(torch.float16).cpu().contiguous(), mean_mse


def block_index_from_key(key: str) -> int:
    marker = "trunk.blocks."
    idx = key.find(marker)
    if idx == -1:
        return -1
    rest = key[idx + len(marker):]
    return int(rest.split(".", 1)[0])


def convert_tensor_fp16(tensor: torch.Tensor) -> torch.Tensor:
    """Convert FP32 tensor to FP16, or complex64 to float32 [..., 2] for safetensors."""
    if tensor.is_complex():
        return torch.view_as_real(tensor).to(torch.float32).contiguous()
    if tensor.is_floating_point():
        return tensor.to(torch.float16).contiguous()
    return tensor.contiguous()


def build_vision_tensors(
    sd: Dict[str, torch.Tensor],
    group_size: int,
    skip_blocks: Set[int],
) -> Tuple[Dict[str, torch.Tensor], Dict[str, object]]:
    """Export Vision Backbone (ViT-H/14 + PCS convs + PVS interactive_convs)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    h_mat = build_hadamard_matrix(group_size, device=device)
    out: Dict[str, torch.Tensor] = {}
    quantized_layers = []
    mses = []

    for k, v in sorted(sd.items()):
        if not k.startswith("detector.backbone.vision_backbone."):
            continue
        if "propagation_convs" in k:
            continue
        nk = k.replace("detector.backbone.", "")

        is_vit_linear = (
            "trunk.blocks." in nk
            and nk.endswith(".weight")
            and v.ndim == 2
            and block_index_from_key(nk) not in skip_blocks
        )
        if is_vit_linear:
            stem = nk[: -len(".weight")]
            packed, scales, mse = convrot_quantize_w4_per_group(v, h_mat, group_size=group_size)
            out[f"{stem}.qweight"] = packed
            out[f"{stem}.scales"] = scales
            quantized_layers.append(stem)
            mses.append(mse)
        else:
            out[nk] = convert_tensor_fp16(v)

    meta = {
        "group_size": group_size,
        "skipped_blocks": sorted(skip_blocks),
        "quantized_linear_count": len(quantized_layers),
        "mean_rot_mse": round(sum(mses) / max(1, len(mses)), 8),
        "tensor_count": len(out),
        "total_bytes": sum(t.numel() * t.element_size() for t in out.values()),
    }
    return out, meta


def build_pvs_tensors(sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Export PVS clickable PromptEncoder + MaskDecoder + no_mem_embed in FP16."""
    out: Dict[str, torch.Tensor] = {}
    for k, v in sorted(sd.items()):
        if k.startswith("tracker.model.interactive_sam_prompt_encoder."):
            nk = k.replace("tracker.model.interactive_sam_prompt_encoder.", "sam_prompt_encoder.")
            out[nk] = convert_tensor_fp16(v)
        elif k.startswith("tracker.model.interactive_sam_mask_decoder."):
            nk = k.replace("tracker.model.interactive_sam_mask_decoder.", "sam_mask_decoder.")
            out[nk] = convert_tensor_fp16(v)
        elif k == "tracker.model.interactivity_no_mem_embed":
            out["no_mem_embed"] = convert_tensor_fp16(v)
    return out


def build_pcs_tensors(sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Export PCS CLIP Text Encoder + GeometryEncoder + DETR + SegmentationHead in FP16."""
    out: Dict[str, torch.Tensor] = {}
    for k, v in sorted(sd.items()):
        if not k.startswith("detector."):
            continue
        if k.startswith("detector.backbone.vision_backbone."):
            continue
        nk = k.replace("detector.", "")
        out[nk] = convert_tensor_fp16(v)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, default=Path(os.environ.get("SAM31_CKPT", "/work/raw_model/sam3.1_multiplex.pt")))
    parser.add_argument("--raw-dir", type=Path, default=Path(os.environ.get("SAM31_RAW_DIR", "/work/raw_model")))
    parser.add_argument("--out-dir", type=Path, default=Path(os.environ.get("SAM31_QUANT_DIR", "/work/quant_models")))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Loading FP32 checkpoint {args.ckpt} ...")
    sd = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    if "model" in sd and isinstance(sd["model"], dict):
        sd = sd["model"]

    exports = {}

    variants = [
        ("vision_w4a4_convrot_g64", "sam3.1_vision_w4a4_convrot.safetensors", 64, set()),
        ("vision_w4a4_convrot_g128", "sam3.1_vision_w4a4_convrot_g128.safetensors", 128, set()),
        ("vision_hybrid_w4a4_fp16global_g64", "sam3.1_vision_hybrid_w4a4_fp16global.safetensors", 64, GLOBAL_ATTN_BLOCKS),
        ("vision_hybrid_w4a4_fp16global_g128", "sam3.1_vision_hybrid_w4a4_fp16global_g128.safetensors", 128, GLOBAL_ATTN_BLOCKS),
    ]

    for key, fname, gsize, skip in variants:
        tensors, meta = build_vision_tensors(sd, group_size=gsize, skip_blocks=skip)
        fpath = args.out_dir / fname
        save_file(tensors, str(fpath))
        exports[key] = {"file": fname, **meta}
        print(
            f"Saved {fname}: {meta['total_bytes']/(1024**2):.2f} MB, "
            f"g={gsize}, q_linears={meta['quantized_linear_count']}, mse={meta['mean_rot_mse']:.6e}"
        )

    # Remove stale g64 filename from earlier per-row run if present
    stale = args.out_dir / "sam3.1_vision_w4a4_convrot_g64.safetensors"
    if stale.exists():
        stale.unlink()

    pvs_t = build_pvs_tensors(sd)
    p_pvs = args.out_dir / "sam3.1_pvs_fp16.safetensors"
    save_file(pvs_t, str(p_pvs))
    pvs_bytes = sum(t.numel() * t.element_size() for t in pvs_t.values())
    exports["pvs_fp16"] = {"file": p_pvs.name, "tensor_count": len(pvs_t), "total_bytes": pvs_bytes}
    print(f"Saved {p_pvs.name}: {pvs_bytes/(1024**2):.2f} MB, tensors={len(pvs_t)}")

    pcs_t = build_pcs_tensors(sd)
    p_pcs = args.out_dir / "sam3.1_pcs_fp16.safetensors"
    save_file(pcs_t, str(p_pcs))
    pcs_bytes = sum(t.numel() * t.element_size() for t in pcs_t.values())
    exports["pcs_fp16"] = {"file": p_pcs.name, "tensor_count": len(pcs_t), "total_bytes": pcs_bytes}
    print(f"Saved {p_pcs.name}: {pcs_bytes/(1024**2):.2f} MB, tensors={len(pcs_t)}")

    quant_config = {
        "format_version": "1.0",
        "base_model": "facebook/sam3.1",
        "source_checkpoint": args.ckpt.name,
        "quant_method": "convrot_w4a4_per_group",
        "default_group_size": 64,
        "hadamard_type": "normalized_sylvester_rht",
        "weight_layout": {
            "qweight_dtype": "uint8",
            "packing": "2_signed_int4_per_byte_low_even_high_odd",
            "qrange": [-8, 7],
            "scales_dtype": "float16",
            "scales_granularity": "per_group",
            "scales_shape": "[out_features, in_features // group_size]",
            "scale_calibration": "mse_grid_search_0.75_to_1.00",
        },
        "activation_quant": {
            "transform": "online_block_hadamard_along_k",
            "quant": "dynamic_per_token_group_symmetric_int4",
            "qrange": [-8, 7],
            "formula": "scale_a[m, g] = absmax(x_rot[m, g, :]) / 7.0; q_a = clamp(round(x_rot / scale_a), -8, 7)",
        },
        "complex_buffers": {
            "freqs_cis": "stored as float32 real-view [..., 2] via torch.view_as_real",
        },
        "global_attention_blocks": sorted(GLOBAL_ATTN_BLOCKS),
        "modules": exports,
    }
    (args.out_dir / "quant_config.json").write_text(json.dumps(quant_config, indent=2))

    copy_files = [
        "LICENSE",
        "config.json",
        "processor_config.json",
        "merges.txt",
        "vocab.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
    ]
    for fname in copy_files:
        src = args.raw_dir / fname
        if src.exists():
            shutil.copy2(src, args.out_dir / fname)

    print("Wrote quant_config.json and staged metadata/tokenizer files in", args.out_dir)


if __name__ == "__main__":
    main()
