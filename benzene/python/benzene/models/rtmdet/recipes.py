"""Quantization recipes for RTMDet-m (coco-person) aligned with Hexagon v75 HMX/HVX kernels.

Compares:
  - fp32, fp16
  - static_int8_pc: per-channel static uint8 MSE + GPTQ int8 on all convs & 5x5 DW; FP32 rtm_cls/rtm_reg
  - device_exact_g32: hardware-exact group-32 histogram-MSE pre/post-SiLU (8-cycle HVX vlut32) on all standard
    ConvBNAct layers, per-channel 5x5 DW + SiLU, exact uint8 SPPBottleneck, exact uint8 residual add,
    exact fused ChannelAttention rescaling, and static INT8->FP32 rtm_cls/rtm_reg
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from benzene.models.vggt.convolution_quantization import taps, weight_matrix
from benzene.quantization import FORMATS, activation_quantizer, gptq, int8_weight_codes, quantize_activation

from .calibrate import load_calibration
from .cspnext import (
    FP16,
    FP32,
    IMAGENET_RGB_MEAN,
    IMAGENET_RGB_STD,
    CSPNeXtBlock,
    ChannelAttention,
    ConvBNAct,
    SPPBottleneck,
)
from .network import load_rtmdet
from .paths import OUT_DIR, WEIGHTS


def _silu_np(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def group_mse_quantizer(stat: dict, group_size: int = 32, signed: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """Histogram-MSE quantizer sharing (s, z) per 32-channel block (handles non-multiple-of-32 tails like 24, 48)."""
    h = stat["hist"].double().cpu()
    lo = stat["min"].double().cpu()
    hi = stat["max"].double().cpu()
    c, bins = h.shape
    fracs = torch.linspace(0.5 / bins, 1.0 - 0.5 / bins, bins, dtype=torch.float64)
    s_out = torch.empty(c, dtype=torch.float64)
    z_out = torch.empty(c, dtype=torch.float64)
    for c0 in range(0, c, group_size):
        c1 = min(c0 + group_size, c)
        lo_g = 0.0 if not signed else min(float(lo[c0:c1].min().item()), 0.0)
        hi_g = max(float(hi[c0:c1].max().item()), 0.0)
        ch_lo = lo[c0:c1].clamp(max=0.0)
        ch_hi = hi[c0:c1].clamp(min=0.0)
        ch_hi = torch.where(ch_hi <= ch_lo, ch_lo + 1e-6, ch_hi)
        ch_h = h[c0:c1]
        centers = ch_lo[:, None] + (ch_hi - ch_lo)[:, None] * fracs[None, :]
        best_err = float("inf")
        best_s, best_z = max((hi_g - lo_g) / 255.0, 1e-7), 0.0
        for alpha in (1.0, 0.98, 0.95, 0.92, 0.88, 0.84, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50, 0.45, 0.40, 0.35):
            a_lo = lo_g * alpha if signed else 0.0
            a_hi = hi_g * alpha
            s = max((a_hi - a_lo) / 255.0, 1e-7)
            z = 0.0 if not signed else max(0.0, min(255.0, float(round(-a_lo / s))))
            q = torch.round(centers / s + z).clamp(0.0, 255.0)
            err = float((((q - z) * s - centers) ** 2 * ch_h).sum().item())
            if err < best_err:
                best_err, best_s, best_z = err, s, z
        s_out[c0:c1] = best_s
        z_out[c0:c1] = best_z
    return s_out.float(), z_out.float()


def silu_post_quantizer_group32_mse(pre_stat: dict, group_size: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    """Histogram-MSE group-32 uint8 quantizer for SiLU(x) matching 8-cycle HVX vlut32 SiLU output."""
    h = pre_stat["hist"].double().cpu()
    lo = pre_stat["min"].double().cpu().clamp(max=0.0)
    hi = pre_stat["max"].double().cpu().clamp(min=0.0)
    hi = torch.where(hi <= lo, lo + 1e-6, hi)
    c, bins = h.shape
    fracs = torch.linspace(0.5 / bins, 1.0 - 0.5 / bins, bins, dtype=torch.float64)
    x_c = lo[:, None] + (hi - lo)[:, None] * fracs[None, :]
    y_c = torch.from_numpy(_silu_np(x_c.numpy()))
    s_out = torch.empty(c, dtype=torch.float64)
    z_out = torch.empty(c, dtype=torch.float64)
    for c0 in range(0, c, group_size):
        c1 = min(c0 + group_size, c)
        yc = y_c[c0:c1]
        hc = h[c0:c1]
        ylo = min(float(yc.min().item()), 0.0)
        yhi = max(float(yc.max().item()), 0.0)
        best_err = float("inf")
        best_s, best_z = max((yhi - ylo) / 255.0, 1e-7), 0.0
        for alpha in (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5, 0.45, 0.4, 0.35, 0.3, 0.25):
            al = ylo
            ah = yhi * alpha
            s = max((ah - al) / 255.0, 1e-7)
            z = max(0.0, min(255.0, float(round(-al / s))))
            q = torch.round(yc / s + z).clamp(0.0, 255.0)
            err = float((((q - z) * s - yc) ** 2 * hc).sum().item())
            if err < best_err:
                best_err, best_s, best_z = err, s, z
        s_out[c0:c1] = best_s
        z_out[c0:c1] = best_z
    return s_out.float(), z_out.float()


def quantize_dw_conv(
    mod: nn.Conv2d, s_in: torch.Tensor, H_dw: torch.Tensor | None, method: str = "gptq"
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-channel int8 quantization of 5x5 depthwise Conv2d weights [C, 1, 5, 5]."""
    w = mod.weight.detach().double().cpu().reshape(mod.out_channels, -1)  # [C, 25]
    c = w.shape[0]
    codes = torch.empty_like(w)
    s_w = torch.empty(c, dtype=torch.float64)
    fmt = FORMATS["int8_pc"]
    if method == "gptq" and H_dw is not None:
        H_all = H_dw.double().cpu()
        for ch in range(c):
            w_eff = w[ch : ch + 1] * float(s_in[ch])
            Hc = H_all[ch] / (float(s_in[ch]) ** 2 + 1e-18)
            q, sc = gptq(w_eff, Hc, fmt)
            s_c = float(sc[0])
            codes[ch] = torch.round(q[0] / max(s_c, 1e-12)).clamp(-127, 127)
            s_w[ch] = max(s_c, 1e-12)
    else:
        for ch in range(c):
            w_eff = w[ch] * float(s_in[ch])
            s_c = max(float(w_eff.abs().max().item()) / 127.0, 1e-12)
            codes[ch] = torch.round(w_eff / s_c).clamp(-127, 127)
            s_w[ch] = s_c
    w_dq = (codes * s_w[:, None] / s_in.double()[:, None]).reshape(mod.weight.shape).float()
    return w_dq, codes.to(torch.int8), s_w.float()


class StaticInt8Conv(nn.Module):
    def __init__(self, conv: nn.Conv2d, w_dq: torch.Tensor, act_scale: torch.Tensor, act_zero: torch.Tensor):
        super().__init__()
        self.conv = conv
        self.register_buffer("weight", w_dq)
        self.register_buffer("bias", None if conv.bias is None else conv.bias.detach().clone())
        self.register_buffer("act_scale", act_scale)
        self.register_buffer("act_zero", act_zero)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xq = quantize_activation(x.float(), self.act_scale, self.act_zero, channel_dim=1).to(x.dtype)
        c = self.conv
        b = None if self.bias is None else self.bias.to(x.dtype)
        return F.conv2d(xq, self.weight.to(x.dtype), b, c.stride, c.padding, c.dilation, c.groups)


class QuantOutConv(nn.Module):
    """Wraps StaticInt8Conv with explicit pre-activation output quantization (e.g., sat.ub group-32 before vlut32 SiLU)."""

    def __init__(self, inner: nn.Module, out_scale: torch.Tensor, out_zero: torch.Tensor):
        super().__init__()
        self.inner = inner
        self.register_buffer("out_scale", out_scale)
        self.register_buffer("out_zero", out_zero)

    @property
    def weight(self) -> torch.Tensor:
        return self.inner.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.inner(x)
        return quantize_activation(y.float(), self.out_scale, self.out_zero, channel_dim=1).to(y.dtype)


class QuantSiLU(nn.Module):
    """Exact 256-entry uint8->uint8 vlut32 SiLU simulation (quantizes SiLU output to post_scale/post_zero)."""

    def __init__(self, post_scale: torch.Tensor, post_zero: torch.Tensor):
        super().__init__()
        self.register_buffer("post_scale", post_scale)
        self.register_buffer("post_zero", post_zero)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.silu(x.float())
        return quantize_activation(y, self.post_scale, self.post_zero, channel_dim=1).to(x.dtype)


def _cache_file(name: str, key_obj: dict, out_dir: Path) -> Path:
    digest = hashlib.sha1(json.dumps(key_obj, sort_keys=True).encode()).hexdigest()[:10]
    return out_dir / "qweights" / digest / f"{name}.pt"


def _set_submodule(root: nn.Module, name: str, rep: nn.Module) -> None:
    parts = name.split(".")
    p = root
    for seg in parts[:-1]:
        p = getattr(p, seg)
    setattr(p, parts[-1], rep)


def quantize_conv_record(
    name: str,
    mod: nn.Conv2d,
    stat: dict,
    s_in: torch.Tensor,
    z_in: torch.Tensor,
    method: str,
    device: str,
    out_dir: Path,
    tag: str,
) -> dict:
    key = {"tag": tag, "method": method, "s_hash": hashlib.sha1(s_in.cpu().numpy().tobytes()).hexdigest()[:10]}
    path = _cache_file(name, key, out_dir)
    if path.exists():
        return torch.load(path, map_location="cpu", weights_only=False)
    is_dw = mod.groups == mod.in_channels and mod.groups > 1
    if is_dw:
        w_dq, codes, s_w = quantize_dw_conv(mod, s_in, stat.get("H"), method=method)
    else:
        t = taps(mod)
        w = weight_matrix(mod).double().cpu()
        codes, s_w = int8_weight_codes(w, s_in.repeat_interleave(t), stat["H"], method, device)
        w_dq = (codes * s_w[:, None] / s_in.repeat_interleave(t)[None]).reshape(mod.weight.shape).float()
    rec = {
        "w_dq": w_dq,
        "codes": codes.to(torch.int8),
        "s_w": s_w.float(),
        "act_scale": s_in.float(),
        "act_zero": z_in.float(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(rec, path)
    return rec


def stem0_input_quantizer() -> tuple[torch.Tensor, torch.Tensor]:
    """Exact RGB uint8 [0..255] -> ImageNet normalized input quantizer."""
    s_in = torch.tensor([1.0 / s for s in IMAGENET_RGB_STD], dtype=torch.float32)
    z_in = torch.tensor([round(m) for m in IMAGENET_RGB_MEAN], dtype=torch.float32)
    return s_in, z_in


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

    # Replace every ConvBNAct and rtm_cls/rtm_reg Conv2d
    for name, mod in list(net.named_modules()):
        if isinstance(mod, nn.Conv2d):
            if name.endswith(".attention.fc"):
                continue  # ChannelAttention tiny 1x1 FC runs in FP32 on 1x1 pooled vector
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

            # Quantize pre-SiLU conv output to uint8 (group-32 for vlut32 or per-channel for HVX FP16 SiLU)
            if (use_g32_silu or use_pc_silu) and not (name.startswith("bbox_head.rtm_cls.") or name.startswith("bbox_head.rtm_reg.")):
                if use_g32_silu and ((not is_dw) or dw_g32):
                    s_pre, z_pre = group_mse_quantizer(out_stats[name], group_size=32, signed=True)
                    rep = QuantOutConv(rep, s_pre.to(device), z_pre.to(device)).to(device)
                elif use_pc_silu:
                    s_pre, z_pre = activation_quantizer(out_stats[name], "mse", "channel", signed=True)
                    rep = QuantOutConv(rep, s_pre.to(device), z_pre.to(device)).to(device)
            _set_submodule(net, name, rep)

    # Quantize SiLU output on every ConvBNAct
    if use_g32_silu or use_pc_silu:
        for name, mod in list(net.named_modules()):
            if isinstance(mod, ConvBNAct) and not isinstance(mod.activate, nn.Identity):
                conv_name = f"{name}.conv"
                is_dw = "depthwise_conv" in name
                if use_g32_silu and ((not is_dw) or dw_g32):
                    s_post, z_post = silu_post_quantizer_group32_mse(out_stats[conv_name], group_size=32)
                    mod.activate = QuantSiLU(s_post.to(device), z_post.to(device)).to(device)
                elif use_pc_silu:
                    s_post, z_post = silu_post_quantizer_group32_mse(out_stats[conv_name], group_size=1)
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
