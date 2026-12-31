"""Quantization recipes for RT-DETRv2-R50 aligned with Hexagon v75 HMX/HVX kernels.

Compares:
  - fp32, fp16 baselines
  - Backbone (PResNet-50-vd): static_int8 (per-channel uint8 MSE/p4 + GPTQ int8) vs w8a8
  - HybridEncoder (input_proj + AIFI + CCFF): static_int8 convs + w8a8 AIFI vs w8a8 all
  - Decoder (input_proj + enc_output/score/bbox + 6-layer RTDETRTransformerv2):
      - w8a8_dec_gptq (skip tiny query_pos/bbox/offsets/weights/score heads)
      - w8a8_dec_all (quantize every decoder Linear including offsets/weights/bbox)
      - static_val_u8 (quantize value_proj output to per-channel uint8 for 2.05 MiB VTCM resident sampling!)
  - Full end-to-end combinations to choose the optimal accuracy/speed config for VENTUNO Q.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from benzene.models.vggt.convolution_quantization import ActQuantConv, taps, weight_matrix
from benzene.quantization import (
    FORMATS,
    ActQuantLinear,
    activation_quantizer,
    gptq,
    int8_weight_codes,
    quantize_activation,
    rtn,
    smooth_vector,
)

from .calibrate import load_calibration
from .network import FP16, FP32, Precision, RTDETRv2, load_rtdetrv2
from .paths import OUT_DIR, WEIGHTS

# Regex groups matching BN-folded & RepVGG-deployed RTDETRv2 module names
BB_STEM = r"^backbone\.conv1\."
BB_BODY = r"^backbone\.res_layers\."
ENC_CONV = r"^encoder\.(input_proj|lateral_convs|fpn_blocks|downsample_convs|pan_blocks)\."
ENC_AIFI = r"^encoder\.encoder\."
DEC_PROJ = r"^decoder\.input_proj\."
DEC_LIN = r"^decoder\.(enc_output|enc_score_head|enc_bbox_head|query_pos_head|dec_score_head|dec_bbox_head|decoder)\."

# Sensitive tiny / geometry / final regression Linear layers (negligible FLOPs!)
DEC_SENSITIVE_TINY = (
    r"^decoder\.query_pos_head\.",             # 4->512->256 (0.04% FLOPs)
    r"^decoder\.enc_bbox_head\.",              # 300x256->256->4 (0.05% FLOPs)
    r"^decoder\.dec_bbox_head\.",              # 6x 300x256->256->4 (0.3% FLOPs)
    r"^decoder\.dec_score_head\.",             # 300x256->80 (0.02% FLOPs)
    r"\.cross_attn\.sampling_offsets$",        # 6x 300x256->192 (0.15% FLOPs)
    r"\.cross_attn\.attention_weights$",       # 6x 300x256->96 (0.08% FLOPs)
)


def _r(regexes, **spec):
    return [(rx, spec) for rx in regexes]


SKIP_TINY = [(rx, dict(skip=True)) for rx in DEC_SENSITIVE_TINY]
W8A8_GPTQ = dict(kind="w8a8", fmt="int8_pc", method="gptq", smooth=0.5)
W8A8_RTN = dict(kind="w8a8", fmt="int8_pc", method="rtn", smooth=0.5)
W8A8_NOSQ = dict(kind="w8a8", fmt="int8_pc", method="gptq", smooth=None)
STATIC_INT8_MSE = dict(kind="static_int8", method="gptq", clip="mse")
STATIC_INT8_P4 = dict(kind="static_int8", method="gptq", clip="p4")
STATIC_INT8_RGB = dict(kind="static_int8", method="gptq", clip="rgb")

# Recipes: (Precision, rules, quantize_value_u8)
RECIPES: dict[str, tuple[Precision, list, bool]] = {
    "fp32": (FP32, [], False),
    "fp16": (FP16, [], False),
    # Component ablations
    "int8_bb_only": (FP16, _r([BB_STEM], **STATIC_INT8_MSE) + _r([BB_BODY], **STATIC_INT8_MSE), False),
    "int8_bb_enc_conv": (
        FP16,
        _r([BB_STEM, BB_BODY, ENC_CONV, DEC_PROJ], **STATIC_INT8_MSE),
        False,
    ),
    "int8_bb_enc_conv_p4": (
        FP16,
        _r([BB_STEM, BB_BODY, ENC_CONV, DEC_PROJ], **STATIC_INT8_P4),
        False,
    ),
    "int8_bb_w8a8_enc": (
        FP16,
        _r([BB_STEM, BB_BODY], **STATIC_INT8_MSE) + _r([ENC_CONV, ENC_AIFI, DEC_PROJ], **W8A8_GPTQ),
        False,
    ),
    "w8a8_dec_gptq": (FP16, SKIP_TINY + _r([ENC_AIFI, DEC_LIN], **W8A8_GPTQ), False),
    "w8a8_dec_all": (FP16, _r([ENC_AIFI, DEC_LIN], **W8A8_GPTQ), False),
    # End-to-end device candidates
    "int8_cnn_w8a8_tr": (
        FP16,
        SKIP_TINY
        + _r([BB_STEM, BB_BODY, ENC_CONV, DEC_PROJ], **STATIC_INT8_MSE)
        + _r([ENC_AIFI, DEC_LIN], **W8A8_GPTQ),
        False,
    ),
    "int8_cnn_w8a8_tr_val_u8": (
        FP16,
        SKIP_TINY
        + _r([BB_STEM, BB_BODY, ENC_CONV, DEC_PROJ], **STATIC_INT8_MSE)
        + _r([ENC_AIFI, DEC_LIN], **W8A8_GPTQ),
        True,
    ),
    "int8_cnn_p4_w8a8_tr_val_u8": (
        FP16,
        SKIP_TINY
        + _r([BB_STEM, BB_BODY, ENC_CONV, DEC_PROJ], **STATIC_INT8_P4)
        + _r([ENC_AIFI, DEC_LIN], **W8A8_GPTQ),
        True,
    ),
    "int8_cnn_w8a8_all_val_u8": (
        FP16,
        _r([BB_STEM, BB_BODY, ENC_CONV, DEC_PROJ], **STATIC_INT8_MSE) + _r([ENC_AIFI, DEC_LIN], **W8A8_GPTQ),
        True,
    ),
    "int8_bb_w8a8_enc_dec_val_u8": (
        FP16,
        SKIP_TINY
        + _r([BB_BODY, BB_STEM], **STATIC_INT8_MSE)
        + _r([ENC_CONV, DEC_PROJ, ENC_AIFI, DEC_LIN], **W8A8_GPTQ),
        True,
    ),
    # Hardware-exact DSP simulation (includes pre-add u8, uint8 AvgPool, pre-SiLU u8, value u8, optional memory u8)
    "device_exact_mem_fp16": (
        FP16,
        _r([r"^decoder\.query_pos_head\.layers\.0$", r"_bbox_head\..*\.layers\.2$"], skip=True)
        + _r([BB_STEM, BB_BODY, ENC_CONV, DEC_PROJ], **STATIC_INT8_MSE)
        + _r([ENC_AIFI, DEC_LIN], **W8A8_GPTQ),
        True,
    ),
    "device_exact_mem_u8": (
        FP16,
        _r([r"^decoder\.query_pos_head\.layers\.0$", r"_bbox_head\..*\.layers\.2$"], skip=True)
        + _r([BB_STEM, BB_BODY, ENC_CONV, DEC_PROJ], **STATIC_INT8_MSE)
        + _r([ENC_AIFI, DEC_LIN], **W8A8_GPTQ),
        True,
    ),
    "device_exact_static_val": (
        FP16,
        _r([r"^decoder\.query_pos_head\.layers\.0$", r"_bbox_head\..*\.layers\.2$"], skip=True)
        + _r([BB_STEM, BB_BODY, ENC_CONV, DEC_PROJ], **STATIC_INT8_MSE)
        + _r([r"\.cross_attn\.value_proj$"], **STATIC_INT8_MSE)
        + _r([ENC_AIFI, DEC_LIN], **W8A8_GPTQ),
        True,
    ),
}

TABLE_RECIPES = [
    "fp32",
    "fp16",
    "int8_bb_only",
    "int8_bb_enc_conv",
    "w8a8_dec_gptq",
    "w8a8_dec_all",
    "int8_cnn_w8a8_tr",
    "int8_cnn_w8a8_tr_val_u8",
    "int8_cnn_p4_w8a8_tr_val_u8",
    "int8_cnn_w8a8_all_val_u8",
    "int8_bb_w8a8_enc_dec_val_u8",
]


def spec_of(rules: list, name: str) -> dict | None:
    for rx, spec in rules:
        if re.search(rx, name):
            return None if spec.get("skip") else spec
    return None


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


class StaticInt8Linear(nn.Module):
    def __init__(self, lin: nn.Linear, w_dq: torch.Tensor, act_scale: torch.Tensor, act_zero: torch.Tensor):
        super().__init__()
        self.register_buffer("weight", w_dq)
        self.register_buffer("bias", None if lin.bias is None else lin.bias.detach().clone())
        self.register_buffer("act_scale", act_scale)
        self.register_buffer("act_zero", act_zero)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xq = quantize_activation(x.float(), self.act_scale, self.act_zero, channel_dim=-1).to(x.dtype)
        b = None if self.bias is None else self.bias.to(x.dtype)
        return F.linear(xq, self.weight.to(x.dtype), b)


class QuantOutWrapper(nn.Module):
    """Fake-quantizes the output of a Linear or Conv2d to static per-channel uint8."""

    def __init__(self, inner: nn.Module, out_scale: torch.Tensor, out_zero: torch.Tensor, channel_dim: int = -1):
        super().__init__()
        self.inner = inner
        self.channel_dim = channel_dim
        self.register_buffer("out_scale", out_scale)
        self.register_buffer("out_zero", out_zero)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.inner(x)
        return quantize_activation(y.float(), self.out_scale, self.out_zero, channel_dim=self.channel_dim).to(y.dtype)


class QuantAvgPool2d(nn.Module):
    """Exact uint8 AvgPool2d(2, 2): (a+b+c+d+2)//4 on quantized input codes."""

    def __init__(self, act_scale: torch.Tensor, act_zero: torch.Tensor):
        super().__init__()
        self.register_buffer("act_scale", act_scale)
        self.register_buffer("act_zero", act_zero)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = self.act_scale.reshape(1, -1, 1, 1)
        z = self.act_zero.reshape(1, -1, 1, 1)
        q = torch.round(x.float() / s + z).clamp(0.0, 255.0)
        q_sum = F.avg_pool2d(q, 2, 2, ceil_mode=True) * 4.0
        q_avg = torch.floor((q_sum + 2.0) * 0.25).clamp(0.0, 255.0)
        return ((q_avg - z) * s).to(x.dtype)


def _cache_file(name: str, spec: dict, out_dir: Path) -> Path:
    key = json.dumps(spec, sort_keys=True)
    digest = hashlib.sha1(key.encode()).hexdigest()[:10]
    return out_dir / "qweights" / digest / f"{name}.pt"


def _set_submodule(root: nn.Module, name: str, replacement: nn.Module) -> None:
    parts = name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], replacement)


def quantize_module_record(
    name: str, mod: nn.Module, stat: dict, spec: dict, device: str, out_dir: Path = OUT_DIR
) -> dict:
    path = _cache_file(name, spec, out_dir)
    if path.exists():
        return torch.load(path, map_location="cpu", weights_only=False)

    kind = spec["kind"]
    if kind == "w8a8":
        w = weight_matrix(mod).float().to(device)
        t = taps(mod)
        smooth_alpha = spec.get("smooth")
        s_ch = None
        if smooth_alpha is not None:
            in_ch = mod.in_features if isinstance(mod, nn.Linear) else mod.in_channels
            w_ch = w.reshape(w.shape[0], in_ch, t).permute(0, 2, 1).reshape(-1, in_ch)
            s_ch = smooth_vector(stat["amax"].to(device), w_ch, smooth_alpha)
            s_k = s_ch.repeat_interleave(t)
        else:
            s_k = None

        w_scaled = w * s_k[None, :] if s_k is not None else w
        fmt = FORMATS[spec["fmt"]]
        if spec["method"] == "gptq":
            H = stat["H"].float().to(device)
            if s_k is not None:
                inv_s = 1.0 / s_k
                H = H * inv_s[:, None] * inv_s[None, :]
            q, scales = gptq(w_scaled, H, fmt)
        else:
            q, scales = rtn(w_scaled, fmt)
        rec = {
            "kind": "w8a8",
            "w": q.cpu().float(),
            "scales": scales.cpu().float(),
            "smooth": None if s_ch is None else s_ch.cpu().float(),
        }
    elif kind == "static_int8":
        if name == "backbone.conv1.conv1_1.conv":
            # Input is exact uint8 RGB / 255.0
            s_in = torch.full((3,), 1.0 / 255.0, dtype=torch.float32)
            zp_in = torch.zeros((3,), dtype=torch.float32)
        elif "hist" in stat:
            signed = float(stat["min"].min().item()) < -1e-6
            s_in, zp_in = activation_quantizer(stat, spec["clip"], "channel", signed)
        else:
            # Linear without pre-hook histogram: per-channel min/max asymmetric uint8
            lo = stat["min"].float().clamp(max=0.0)
            hi = stat["max"].float().clamp(min=0.0)
            span = (hi - lo).clamp(min=1e-6)
            s_in = span / 255.0
            zp_in = torch.round(-lo / s_in).clamp(0.0, 255.0)
        t = taps(mod)
        w = weight_matrix(mod).double().cpu()
        codes, s_w = int8_weight_codes(w, s_in.repeat_interleave(t), stat["H"], spec["method"], device)
        w_dq = (codes * s_w[:, None] / s_in.repeat_interleave(t)[None]).reshape(mod.weight.shape).float()
        rec = {
            "kind": "static_int8",
            "w_dq": w_dq,
            "codes": codes.to(torch.int8),
            "s_w": s_w.float(),
            "act_scale": s_in.float(),
            "act_zero": zp_in.float(),
        }
    else:
        raise ValueError(f"Unknown quantization kind: {kind}")

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(rec, path)
    return rec


@torch.no_grad()
def build_recipe(
    recipe_name: str,
    weights_path: Path = WEIGHTS,
    device: str = "cuda:0",
    out_dir: Path = OUT_DIR,
    verbose: bool = False,
) -> RTDETRv2:
    precision, rules, quant_val_u8 = RECIPES[recipe_name]
    net = load_rtdetrv2(weights_path, device=device, precision=precision, deploy=True, fold_bn=True)
    if not rules and not quant_val_u8:
        return net
    stats, out_stats = load_calibration(out_dir / "calib.pt", device=device)

    device_exact = recipe_name.startswith("device_exact")
    quant_mem_u8 = recipe_name in ("device_exact_mem_u8", "device_exact_static_val")

    n_conv, n_lin = 0, 0
    targets = [(name, mod) for name, mod in net.named_modules() if isinstance(mod, (nn.Conv2d, nn.Linear))]
    for name, mod in targets:
        if name not in stats:
            continue
        spec = spec_of(rules, name)
        if spec is None:
            continue
        rec = quantize_module_record(name, mod, stats[name], spec, device=device, out_dir=out_dir)
        if rec["kind"] == "w8a8":
            smooth = None if rec["smooth"] is None else rec["smooth"].to(device)
            w_q = rec["w"].to(device)
            if isinstance(mod, nn.Conv2d):
                rep: nn.Module = ActQuantConv(mod, w_q, smooth, mode="tok").to(device)
                n_conv += 1
            else:
                rep = ActQuantLinear(mod, w_q, smooth, mode="tok").to(device)
                n_lin += 1
        elif rec["kind"] == "static_int8":
            if isinstance(mod, nn.Conv2d):
                rep = StaticInt8Conv(mod, rec["w_dq"].to(device), rec["act_scale"].to(device), rec["act_zero"].to(device)).to(
                    device
                )
                n_conv += 1
            else:
                rep = StaticInt8Linear(mod, rec["w_dq"].to(device), rec["act_scale"].to(device), rec["act_zero"].to(device)).to(
                    device
                )
                n_lin += 1
        else:
            raise ValueError(rec["kind"])
        if quant_val_u8 and name.endswith(".value_proj"):
            ost = out_stats[name]
            s_out, z_out = activation_quantizer(ost, "mse", "channel", signed=True)
            rep = QuantOutWrapper(rep, s_out.to(device), z_out.to(device), channel_dim=-1).to(device)
        elif device_exact and isinstance(mod, nn.Conv2d) and name in out_stats:
            # Quantize pre-add (branch2c, short), pre-SiLU (CCFF convs), and optionally decoder.input_proj (memory)
            is_pre_add = name.endswith(".branch2c.conv") or name.endswith(".short.conv.conv") or name.endswith(".short.conv")
            is_ccff_silu = name.startswith("encoder.") and not name.startswith("encoder.input_proj.")
            is_dec_proj = name.startswith("decoder.input_proj.") and quant_mem_u8
            if is_pre_add or is_ccff_silu or is_dec_proj:
                ost = out_stats[name]
                signed = float(ost["min"].min().item()) < -1e-6
                s_out, z_out = activation_quantizer(ost, "mse", "channel", signed=signed)
                rep = QuantOutWrapper(rep, s_out.to(device), z_out.to(device), channel_dim=1).to(device)
        _set_submodule(net, name, rep)

    if device_exact:
        # Replace shortcut AvgPool2d with exact uint8 (a+b+c+d+2)//4 pooling
        for st_idx in (1, 2, 3):
            conv_name = f"backbone.res_layers.{st_idx}.blocks.0.branch2a.conv"
            rec = quantize_module_record(conv_name, dict(targets)[conv_name], stats[conv_name], STATIC_INT8_MSE, device, out_dir)
            net.backbone.res_layers[st_idx].blocks[0].short.pool = QuantAvgPool2d(
                rec["act_scale"].to(device), rec["act_zero"].to(device)
            ).to(device)

    if verbose:
        print(f"  [{recipe_name}] quantized {n_conv} Conv2d + {n_lin} Linear", flush=True)
    return net
