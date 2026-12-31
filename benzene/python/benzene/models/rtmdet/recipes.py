"""Quantization recipes for RTMDet-m (coco-person) aligned with Hexagon v75 HMX/HVX kernels.

Compares:
  - fp32, fp16
  - static_int8_pc: per-channel static uint8 MSE + GPTQ int8 on all convs & 5x5 DW; FP32 rtm_cls/rtm_reg
  - device_exact_g32: hardware-exact group-32 histogram-MSE pre/post-SiLU (8-cycle HVX vlut32) on all standard
    ConvBNAct layers, per-channel 5x5 DW + SiLU, exact uint8 SPPBottleneck, exact uint8 residual add,
    exact fused ChannelAttention rescaling, and static INT8->FP32 rtm_cls/rtm_reg
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from benzene.kernels.planar_int8 import group_mse_quantizer, silu_post_quantizer
from benzene.models.cspnext.network import FP16, FP32, ConvBNAct
from benzene.models.cspnext.quantization import (
    QuantOutConv,
    QuantSiLU,
    StaticInt8Conv,
    quantize_conv_record,
    set_submodule,
    stem0_input_quantizer,
)
from benzene.quantization import activation_quantizer

from .calibrate import load_calibration
from .network import load_rtmdet
from .paths import OUT_DIR, WEIGHTS


@torch.no_grad()
def build_recipe(
    recipe_name: str,
    weights_path: Path = WEIGHTS,
    device: str = "cuda:0",
    out_dir: Path = OUT_DIR,
) -> nn.Module:
    if recipe_name == "fp32":
        return load_rtmdet(weights_path, device=device, precision=FP32, fold_bn=True)
    if recipe_name == "fp16":
        return load_rtmdet(weights_path, device=device, precision=FP16, fold_bn=True)

    net = load_rtmdet(weights_path, device=device, precision=FP32, fold_bn=True)
    stats, out_stats = load_calibration(out_dir / "calib.pt", device=device)

    use_g32_silu = recipe_name.startswith("device_exact_g32")
    use_pc_silu = recipe_name.startswith("device_exact_pc")
    dw_g32 = "dw_g32" in recipe_name
    quant_heads = "fp32_head" not in recipe_name

    for name, mod in list(net.named_modules()):
        if isinstance(mod, nn.Conv2d):
            if name.endswith(".attention.fc"):
                continue
            if (name.startswith("bbox_head.rtm_cls.") or name.startswith("bbox_head.rtm_reg.")) and not quant_heads:
                continue
            st = stats[name]
            is_dw = mod.groups == mod.in_channels and mod.groups > 1
            if name == "backbone.stem.0.conv":
                s_in, z_in = stem0_input_quantizer()
            else:
                s_in, z_in = activation_quantizer(st, "mse", "channel", signed=True)

            rec = quantize_conv_record(name, mod, st, s_in, z_in, method="gptq", device=device, out_dir=out_dir, tag="pc_gptq")
            rep: nn.Module = StaticInt8Conv(
                mod, rec["w_dq"].to(device), rec["act_scale"].to(device), rec["act_zero"].to(device)
            ).to(device)

            if (use_g32_silu or use_pc_silu) and not (name.startswith("bbox_head.rtm_cls.") or name.startswith("bbox_head.rtm_reg.")):
                if use_g32_silu and ((not is_dw) or dw_g32):
                    s_pre, z_pre = group_mse_quantizer(out_stats[name], group_size=32, signed=True)
                    rep = QuantOutConv(rep, s_pre.to(device), z_pre.to(device)).to(device)
                elif use_pc_silu:
                    s_pre, z_pre = activation_quantizer(out_stats[name], "mse", "channel", signed=True)
                    rep = QuantOutConv(rep, s_pre.to(device), z_pre.to(device)).to(device)
            set_submodule(net, name, rep)

    if use_g32_silu or use_pc_silu:
        for name, mod in list(net.named_modules()):
            if isinstance(mod, ConvBNAct) and not isinstance(mod.activate, nn.Identity):
                conv_name = f"{name}.conv"
                is_dw = "depthwise_conv" in name
                if use_g32_silu and ((not is_dw) or dw_g32):
                    s_post, z_post = silu_post_quantizer(out_stats[conv_name], group_size=32)
                    mod.activate = QuantSiLU(s_post.to(device), z_post.to(device)).to(device)
                elif use_pc_silu:
                    s_post, z_post = silu_post_quantizer(out_stats[conv_name], group_size=1)
                    mod.activate = QuantSiLU(s_post.to(device), z_post.to(device)).to(device)

    return net


TABLE_RECIPES = [
    "fp32",
    "fp16",
    "static_int8_pc_fp32_head",
    "static_int8_pc",
    "device_exact_pc",
    "device_exact_g32",
    "device_exact_g32_dw_g32",
]
