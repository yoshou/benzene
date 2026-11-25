"""Quantization recipes for HorizonStream: the VGGT port's (benzene.models.vggt.recipes: specs, the W8A8 path, GPTQ,
SmoothQuant) on HorizonStream's network, with its own quantized weights and Hessians under OUT_DIR.

A recipe is the precision of everything left unquantized (agg: autocast dtype of the aggregator, head: of the camera,
metric and depth heads, None = fp32) plus the ordered (module regex, spec) list of VGGT's recipes. The layers:
  DINO, FRAME, GLOBAL  the DINOv2 blocks and the frame / global blocks: qkv, proj, fc1, fc2 (not the 16-output gate
                       projection of the headwise attention gate)
  KDA                  the KDA blocks' q / k / v / o projections and their MLP
  KDA_LOW_RANK         the KDA blocks' low-rank gate projections (f_proj, g_proj) and b_proj
  CAM                  the camera head's trunk blocks, modulation and pose_branch.fc1 (as VGGT's)
The q / k / v projections of a KDA block read the same normalized input, which the device quantizes once for their
fused GEMM: they share one SmoothQuant vector, made of their weights together (smoothing_group).

  fp32       the reference (the checkout's inference)
  fp16       the device's float floor
  w8a8_tf    every transformer Linear above but KDA_LOW_RANK as the device's W8A8 GEMM path (per-channel int8 GPTQ
             weights, per-token int8 activations, SmoothQuant 0.5), the rest fp16
  w8a8_tfc   w8a8_tf and the camera head's Linears: the device recipe (the KDA gate projections, the attention gates and
             the DPT head in fp16, as the device runs them)
  w8a8_tfcl  w8a8_tfc with the KDA gate projections in W8A8 too
  w8a8_tfc_rtn0  w8a8_tfc with round-to-nearest weights and no smoothing (no calibration data)
"""

from __future__ import annotations

import re
import time
from pathlib import Path

import torch

from ..vggt.convolution_quantization import weight_matrix
from ..vggt.recipes import F16, QUANTIZABLE, W8A8S, quantize_weight, spec_of  # noqa: F401 - spec_of re-exported
from ..vggt.recipes import cache_path as vggt_cache_path
from .paths import OUT_DIR

DINO = r"^agg_regator\.patch_embed\.blocks\."
FRAME = r"^agg_regator\.frame_blocks\.\d+\.(attn\.(qkv|proj)|mlp\.fc[12])$"
GLOBAL = r"^agg_regator\.global_blocks\.\d+\.(attn\.(qkv|proj)|mlp\.fc[12])$"
KDA = r"^agg_regator\.global_gla_blocks\.\d+\.(attn\.gla\.[qkvo]_proj|mlp\.fc[12])$"
KDA_LOW_RANK = r"^agg_regator\.global_gla_blocks\.\d+\.attn\.gla\.([fg]_proj\.[01]|b_proj)$"
CAM = r"^cam_decoder\.(trunk\.|poseLN_modulation\.|pose_branch\.fc1$)"
DPT = r"^dpt_decoder\.(projects|resize_layers|scratch)\."
TF = [DINO, FRAME, GLOBAL, KDA]


def _r(regexes, **spec):
    return [(rx, spec) for rx in regexes]


RECIPES: dict[str, tuple[dict, list]] = {
    "fp32": (dict(agg=None, head=None), []),
    "fp16": (F16, []),
    "w8a8_tf": (F16, _r(TF, **W8A8S)),
    "w8a8_tfc": (F16, _r(TF + [CAM], **W8A8S)),
    "w8a8_tfcl": (F16, _r(TF + [CAM, KDA_LOW_RANK], **W8A8S)),
    "w8a8_tfc_rtn0": (F16, _r(TF + [CAM], fmt="int8_pc", method="rtn", a8=True)),
    # ---- one part at a time
    "only_dino": (F16, _r([DINO], **W8A8S)),
    "only_frame": (F16, _r([FRAME], **W8A8S)),
    "only_global": (F16, _r([GLOBAL], **W8A8S)),
    "only_kda": (F16, _r([KDA], **W8A8S)),
    "only_cam": (F16, _r([CAM], **W8A8S)),
}
DEVICE_RECIPE = "w8a8_tfc"  # the recipe the device runs: export_hexmodel's and the checks' default


def smoothing_group(name: str) -> list[str]:
    """The modules that share `name`'s SmoothQuant vector: a KDA block's q / k / v projections (one fused GEMM on the
    device); every other module alone."""
    m = re.match(r"^(agg_regator\.global_gla_blocks\.\d+\.attn\.gla\.)[qkv]_proj$", name)
    return [m.group(1) + p for p in ("q_proj", "k_proj", "v_proj")] if m else [name]


def smooth_vector(model, name: str, amax: torch.Tensor, alpha: float) -> torch.Tensor:
    """The VGGT port's SmoothQuant vector amax^a / wmax^(1-a), wmax over the weights of name's smoothing group."""
    w = torch.cat([weight_matrix(model.get_submodule(n)).float() for n in smoothing_group(name)])
    wmax = w.abs().amax(0).clamp_min(1e-5)
    s = amax.float().to(w.device).clamp_min(1e-5).pow(alpha) / wmax.pow(1 - alpha)
    return s.clamp(1e-2, 1e3)


def cache_path(name: str, spec: dict) -> tuple[Path, dict]:
    """The VGGT port's cache_path under HorizonStream's OUT_DIR."""
    return vggt_cache_path(name, spec, OUT_DIR)


@torch.no_grad()
def apply_recipe(model, recipe_name: str, verbose: bool = True) -> dict:
    """The VGGT port's apply_recipe with HorizonStream's RECIPES, OUT_DIR and smoothing groups: quantized weights in
    place, W8A8 layers replaced by their fake-quant modules (vggt's ActQuantLinear)."""
    from benzene.quantization import ActQuantLinear

    from ..vggt.calibrate import load_hessian

    prec, recipe = RECIPES[recipe_name]
    t0 = time.time()
    replaced, params = 0, 0
    specs = {n: spec_of(recipe, n) for n, m in model.named_modules() if isinstance(m, QUANTIZABLE)}
    specs = {n: spec for n, spec in specs.items() if spec is not None}
    # every SmoothQuant vector before any layer is replaced: a smoothing group's vector is made of its members' float
    # weights (a replaced member's weight is its quantized, smoothed one)
    smooths = {}
    for name, spec in specs.items():
        if spec.get("a8") and spec.get("smooth") is not None:
            mod = model.get_submodule(name)
            amax = load_hessian(name, mod.weight.device, OUT_DIR)["amax"]
            smooths[name] = smooth_vector(model, name, amax, spec["smooth"])
    for name, spec in specs.items():
        mod = model.get_submodule(name)
        if not isinstance(mod, torch.nn.Linear):
            raise ValueError(f"{name}: the recipes quantize Linear layers only")
        smooth = smooths.get(name)
        q = quantize_weight(name, mod, spec, smooth, OUT_DIR)
        if spec.get("a8"):
            parent, _, child = name.rpartition(".")
            setattr(model.get_submodule(parent), child, ActQuantLinear(mod, q, smooth, mode="tok"))
        else:
            mod.weight.data.copy_(q.to(mod.weight.dtype))
        replaced += 1
        params += mod.weight.numel()
    if verbose:
        print(f"[{recipe_name}] quantized {replaced} layers ({params / 1e6:.0f}M weights) in {time.time() - t0:.0f}s",
              flush=True)
    return {"replaced": replaced, "params": params, "agg": str(prec["agg"]), "head": str(prec["head"])}
