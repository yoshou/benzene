"""Shared CSPNeXt fake-quantization modules and cached GPTQ conv quantization."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from benzene.kernels.planar_int8 import group_mse_quantizer, quantize_dw_conv, silu_post_quantizer
from benzene.quantization import int8_weight_codes, quantize_activation

from .network import IMAGENET_RGB_MEAN, IMAGENET_RGB_STD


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
    """Wraps StaticInt8Conv with explicit pre-activation output quantization."""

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
    """Exact uint8->uint8 vlut32 SiLU simulation (quantizes SiLU output to post_scale/post_zero)."""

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


def set_submodule(root: nn.Module, name: str, rep: nn.Module) -> None:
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
        t = mod.kernel_size[0] * mod.kernel_size[1]
        w = mod.weight.detach().reshape(mod.weight.shape[0], -1).double().cpu()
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


def stem0_input_delta() -> tuple[float, float, float]:
    """Sub-integer RGB mean delta (round(mean) - mean) / std absorbed into stem.0 bias."""
    return tuple((round(m) - m) / s for m, s in zip(IMAGENET_RGB_MEAN, IMAGENET_RGB_STD))


__all__ = [
    "QuantOutConv",
    "QuantSiLU",
    "StaticInt8Conv",
    "group_mse_quantizer",
    "quantize_conv_record",
    "quantize_dw_conv",
    "set_submodule",
    "silu_post_quantizer",
    "stem0_input_delta",
    "stem0_input_quantizer",
]
