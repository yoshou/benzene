"""Quantization recipes for RTMPose-l (coco-wholebody, 384x288) aligned with Hexagon v75 HMX/HVX kernels.

Compares:
  - fp32, fp16
  - static_int8_pc_head_fp16: per-channel static INT8 backbone, FP16 RTMCCHead
  - device_exact_g32_head_fp16: group-32 vlut32 SiLU backbone + static INT8 final_layer 7x7 + FP16 mlp/gau/cls
  - device_exact_g32_head_w8a8: group-32 vlut32 SiLU backbone + static INT8 final_layer 7x7 + W8A8 GPTQ mlp/gau/cls
  - device_exact_g32_dw_g32_w8a8: same with group-32 DW 5x5 SiLU as well
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
import torch.nn as nn

from benzene.models.rtmdet.cspnext import FP16, FP32, ConvBNAct
from benzene.models.rtmdet.recipes import (
    QuantOutConv,
    QuantSiLU,
    StaticInt8Conv,
    _set_submodule,
    group_mse_quantizer,
    quantize_conv_record,
    silu_post_quantizer_group32_mse,
    stem0_input_quantizer,
)
from benzene.quantization import FORMATS, ActQuantLinear, activation_quantizer, gptq, smooth_vector

from .calibrate import load_calibration
from .network import load_rtmpose
from .paths import OUT_DIR, WEIGHTS


def _quantize_linear_w8a8(name: str, mod: nn.Linear, stat: dict, device: str, out_dir: Path) -> dict:
    key = {"kind": "w8a8_gptq_sq05", "name": name}
    digest = hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()[:10]
    path = out_dir / "qweights" / digest / f"{name}.pt"
    if path.exists():
        return torch.load(path, map_location="cpu", weights_only=False)
    w = mod.weight.detach().float().to(device)
    s_ch = smooth_vector(stat["amax"].to(device), w, 0.5)
    w_scaled = w * s_ch[None, :]
    H = stat["H"].float().to(device)
    inv_s = 1.0 / s_ch
    H = H * inv_s[:, None] * inv_s[None, :]
    q, scales = gptq(w_scaled, H, FORMATS["int8_pc"])
    rec = {"w": q.cpu().float(), "scales": scales.cpu().float(), "smooth": s_ch.cpu().float()}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(rec, path)
    return rec


def _quantize_final_layer_rtn(mod: nn.Conv2d, s_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-output-channel RTN static INT8 for head.final_layer (133 x 1024 x 7 x 7)."""
    w = mod.weight.detach().double().cpu()  # [133, 1024, 7, 7]
    s_rep = s_in.double().cpu().reshape(1, -1, 1, 1)
    w_eff = w * s_rep
    amax = w_eff.abs().amax(dim=(1, 2, 3)).clamp(min=1e-12)
    s_w = amax / 127.0
    codes = torch.round(w_eff / s_w.reshape(-1, 1, 1, 1)).clamp(-127, 127)
    w_dq = (codes * s_w.reshape(-1, 1, 1, 1) / s_rep).float()
    return w_dq, codes.to(torch.int8), s_w.float()


@torch.no_grad()
def build_recipe(
    recipe_name: str,
    weights_path: Path = WEIGHTS,
    device: str = "cuda:0",
    out_dir: Path = OUT_DIR,
) -> nn.Module:
    if recipe_name == "fp32":
        return load_rtmpose(weights_path, device=device, precision=FP32, fold_bn=True)
    if recipe_name == "fp16":
        return load_rtmpose(weights_path, device=device, precision=FP16, fold_bn=True)

    net = load_rtmpose(weights_path, device=device, precision=FP32, fold_bn=True)
    stats, out_stats = load_calibration(out_dir / "calib.pt", device=device)

    use_g32 = recipe_name.startswith("device_exact_g32")
    use_pc_silu = recipe_name.startswith("device_exact_pc")
    dw_g32 = "dw_g32" in recipe_name
    quant_final = "head_fp16_all" not in recipe_name
    quant_lin_w8a8 = recipe_name.endswith("_w8a8")
    quant_cls_w8a8 = quant_lin_w8a8 and ("cls_fp16" not in recipe_name)

    for name, mod in list(net.named_modules()):
        if isinstance(mod, nn.Conv2d):
            if name.endswith(".attention.fc"):
                continue
            if name == "head.final_layer":
                if not quant_final:
                    continue
                st = stats[name]
                s_in, z_in = activation_quantizer(st, "mse", "channel", signed=True)
                w_dq, _, _ = _quantize_final_layer_rtn(mod, s_in)
                rep = StaticInt8Conv(mod, w_dq.to(device), s_in.to(device), z_in.to(device)).to(device)
                _set_submodule(net, name, rep)
                continue

            st = stats[name]
            is_dw = mod.groups == mod.in_channels and mod.groups > 1
            if name == "backbone.stem.0.conv":
                s_in, z_in = stem0_input_quantizer()
            else:
                s_in, z_in = activation_quantizer(st, "mse", "channel", signed=True)
            rec = quantize_conv_record(name, mod, st, s_in, z_in, method="gptq", device=device, out_dir=out_dir, tag="pc_gptq")
            rep = StaticInt8Conv(
                mod, rec["w_dq"].to(device), rec["act_scale"].to(device), rec["act_zero"].to(device)
            ).to(device)
            if use_g32 and ((not is_dw) or dw_g32):
                s_pre, z_pre = group_mse_quantizer(out_stats[name], group_size=32, signed=True)
                rep = QuantOutConv(rep, s_pre.to(device), z_pre.to(device)).to(device)
            elif use_pc_silu:
                s_pre, z_pre = activation_quantizer(out_stats[name], "mse", "channel", signed=True)
                rep = QuantOutConv(rep, s_pre.to(device), z_pre.to(device)).to(device)
            _set_submodule(net, name, rep)

        elif isinstance(mod, nn.Linear) and quant_lin_w8a8:
            if (name in ("head.cls_x", "head.cls_y")) and not quant_cls_w8a8:
                continue
            rec = _quantize_linear_w8a8(name, mod, stats[name], device=device, out_dir=out_dir)
            rep = ActQuantLinear(mod, rec["w"].to(device), rec["smooth"].to(device), mode="tok").to(device)
            _set_submodule(net, name, rep)

    if use_g32 or use_pc_silu:
        for name, mod in list(net.named_modules()):
            if isinstance(mod, ConvBNAct) and not isinstance(mod.activate, nn.Identity):
                conv_name = f"{name}.conv"
                is_dw = "depthwise_conv" in name
                if use_g32 and ((not is_dw) or dw_g32):
                    s_post, z_post = silu_post_quantizer_group32_mse(out_stats[conv_name], group_size=32)
                    mod.activate = QuantSiLU(s_post.to(device), z_post.to(device)).to(device)
                elif use_pc_silu:
                    s_post, z_post = silu_post_quantizer_group32_mse(out_stats[conv_name], group_size=1)
                    mod.activate = QuantSiLU(s_post.to(device), z_post.to(device)).to(device)

    return net


TABLE_RECIPES = [
    "fp32",
    "fp16",
    "static_int8_pc_head_fp16_all",
    "device_exact_g32_head_fp16",
    "device_exact_g32_cls_fp16_w8a8",
    "device_exact_g32_w8a8",
    "device_exact_g32_dw_g32_w8a8",
]
