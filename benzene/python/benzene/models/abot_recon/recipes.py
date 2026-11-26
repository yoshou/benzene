"""Quantization recipes for ABot-Recon: the VGGT port's (benzene.models.vggt.recipes: specs, the W8A8 path, GPTQ,
SmoothQuant) on ABot-Recon's network, with its own quantized weights and Hessians under OUT_DIR.

A recipe is the precision of everything left unquantized (trunk: autocast dtype of the DINOv2 encoder and the decoder,
head: of the point, confidence and camera decoders and the point / confidence heads' projections, None = fp32; the
adjacent pose head stays fp32, as on the device) plus the ordered (module regex, spec) list of VGGT's recipes. The
layers:
  DINO     the DINOv2 blocks: qkv, proj, fc1, fc2
  DECODER  the decoder's frame / global blocks: qkv, the attention gate's gate_proj, proj, fc1, fc2
  HEADS    the point, confidence and camera decoders: the input projection and the blocks' qkv, proj, fc1, fc2 (not the
           output projection, which the device runs in fp16 as the point / confidence heads' projections)
The qkv and gate_proj of a decoder block read the same normalized input, which the device quantizes once for their
fused GEMM: they share one SmoothQuant vector, made of their weights together (smoothing_group).

  fp32       the reference (the checkout's inference)
  fp16       the device's float floor
  w8a8_t     DINO and DECODER as the device's W8A8 GEMM path (per-channel int8 GPTQ weights, per-token int8
             activations, SmoothQuant 0.5), the rest fp16
  w8a8_th    w8a8_t and HEADS
  w8a8_th_rtn0  w8a8_th with round-to-nearest weights and no smoothing (no calibration data)
"""

from __future__ import annotations

import re
import time
from pathlib import Path

import torch

from ..vggt.convolution_quantization import weight_matrix
from ..vggt.recipes import QUANTIZABLE, W8A8S, quantize_weight, spec_of  # noqa: F401 - spec_of re-exported
from ..vggt.recipes import cache_path as vggt_cache_path
from .paths import OUT_DIR

DINO = r"^encoder\.blocks\.\d+\.(attn\.(qkv|proj)|mlp\.fc[12])$"
DECODER = r"^decoder\.\d+\.(attn\.(qkv|gate_proj|proj)|mlp\.fc[12])$"
HEADS = r"^(point|conf|camera)_decoder\.(projects|blocks\.\d+\.(attn\.(qkv|proj)|mlp\.fc[12]))$"
TRUNK = [DINO, DECODER]

F16 = dict(trunk=torch.float16, head=torch.float16)


def _r(regexes, **spec):
    return [(rx, spec) for rx in regexes]


RECIPES: dict[str, tuple[dict, list]] = {
    "fp32": (dict(trunk=None, head=None), []),
    "fp16": (F16, []),
    "w8a8_t": (F16, _r(TRUNK, **W8A8S)),
    "w8a8_th": (F16, _r(TRUNK + [HEADS], **W8A8S)),
    "w8a8_th_rtn0": (F16, _r(TRUNK + [HEADS], fmt="int8_pc", method="rtn", a8=True)),
    # ---- one part at a time
    "only_dino": (F16, _r([DINO], **W8A8S)),
    "only_decoder": (F16, _r([DECODER], **W8A8S)),
    "only_heads": (F16, _r([HEADS], **W8A8S)),
}
DEVICE_RECIPE = "w8a8_th"  # the recipe the device runs: export_hexmodel's and the checks' default


def smoothing_group(name: str) -> list[str]:
    """The modules that share `name`'s SmoothQuant vector: a decoder block's qkv and gate_proj (one fused GEMM on the
    device); every other module alone."""
    m = re.match(r"^(decoder\.\d+\.attn\.)(qkv|gate_proj)$", name)
    return [m.group(1) + p for p in ("qkv", "gate_proj")] if m else [name]


def smooth_vector(model, name: str, amax: torch.Tensor, alpha: float) -> torch.Tensor:
    """The VGGT port's SmoothQuant vector amax^a / wmax^(1-a), wmax over the weights of name's smoothing group."""
    w = torch.cat([weight_matrix(model.get_submodule(n)).float() for n in smoothing_group(name)])
    wmax = w.abs().amax(0).clamp_min(1e-5)
    s = amax.float().to(w.device).clamp_min(1e-5).pow(alpha) / wmax.pow(1 - alpha)
    return s.clamp(1e-2, 1e3)


def cache_path(name: str, spec: dict) -> tuple[Path, dict]:
    """The VGGT port's cache_path under ABot-Recon's OUT_DIR."""
    return vggt_cache_path(name, spec, OUT_DIR)


@torch.no_grad()
def apply_recipe(model, recipe_name: str, verbose: bool = True) -> dict:
    """The VGGT port's apply_recipe with ABot-Recon's RECIPES, OUT_DIR and smoothing groups: quantized weights in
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
    return {"replaced": replaced, "params": params, "trunk": str(prec["trunk"]), "head": str(prec["head"])}
