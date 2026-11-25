"""Precision recipes for SAM 2.1 and their application to the predictor.

A recipe is the autocast dtype of the whole predictor (None = fp32) plus an ordered list of (module regex, spec): the
first match wins, unmatched Linears keep their weights. spec keys (as in vggt/recipes.py):
  fmt     int8_pc (per output column int8)
  method  rtn | gptq
  a8      per-token int8 activation fake-quant (benzene.quantization.ActQuantLinear)
  smooth  SmoothQuant alpha (None = off)

  fp32                 the reference
  bf16                 the official evaluation's precision (tools/vos_inference.py runs under bf16 autocast)
  fp16                 the device's float floor (the device recipe)
  w8a8_hiera           Hiera's Linears (qkv, proj, the MLP, the pooling blocks' shortcut proj) as the HMX int8 GEMM
                       runs them (per-channel int8 GPTQ weights, per-token int8 activations, SmoothQuant 0.5), the rest
                       fp16
  w8a8_hiera_memory    w8a8_hiera and the memory attention's Linears
  w8a8_hiera_rtn0      w8a8_hiera with round-to-nearest weights and no smoothing (no calibration data)
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path

import torch

from benzene.quantization import FORMATS, ActQuantLinear, gptq, rtn, smooth_vector

from .paths import OUT_DIR

HIERA = r"^image_encoder\.trunk\.blocks\.\d+\.(attn\.qkv|attn\.proj|mlp\.layers\.[01]|proj)$"
MEMORY = (r"^memory_attention\.layers\.\d+\.(self_attn|cross_attn_image)\.(q_proj|k_proj|v_proj|out_proj)$|"
          r"^memory_attention\.layers\.\d+\.linear[12]$")
CALIBRATED = [HIERA, MEMORY]  # the layers calibrate.py collects statistics for

W8A8S = dict(fmt="int8_pc", method="gptq", a8=True, smooth=0.5)

RECIPES: dict[str, dict] = {
    "fp32": dict(dtype=None, layers=[]),
    "bf16": dict(dtype=torch.bfloat16, layers=[]),
    "fp16": dict(dtype=torch.float16, layers=[]),
    "w8a8_hiera": dict(dtype=torch.float16, layers=[(HIERA, W8A8S)]),
    "w8a8_hiera_memory": dict(dtype=torch.float16, layers=[(HIERA, W8A8S), (MEMORY, W8A8S)]),
    "w8a8_hiera_rtn0": dict(dtype=torch.float16, layers=[(HIERA, dict(fmt="int8_pc", method="rtn", a8=True))]),
}
DEVICE_RECIPE = "fp16"  # the recipe the device runs: export_hexmodel's and the checks' default


def spec_of(layers: list, name: str) -> dict | None:
    for rx, spec in layers:
        if re.search(rx, name):
            return spec
    return None


def cache_path(name: str, spec: dict) -> Path:
    """The cache file of a layer's quantized weight (its key: the spec's weight fields)."""
    key = {k: spec.get(k) for k in ("fmt", "method", "smooth")}
    digest = hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()[:10]
    return OUT_DIR / "qweights" / digest / f"{name}.pt"


@torch.no_grad()
def quantize_weight(name: str, linear: torch.nn.Linear, spec: dict, smooth: torch.Tensor | None) -> torch.Tensor:
    """The dequantized fp32 weight (times the smoothing vector), cached on disk."""
    from .calibrate import load_hessian

    path = cache_path(name, spec)
    if path.exists():
        return torch.load(path, map_location=linear.weight.device)["w"].float()
    fmt = FORMATS[spec["fmt"]]
    w = linear.weight.float()
    H = load_hessian(name, w.device)["H"].float() if spec["method"] == "gptq" else None
    if smooth is not None:
        w = w * smooth[None, :]
        if H is not None:
            H = H / smooth[:, None] / smooth[None, :]
    q, scales = gptq(w, H, fmt) if spec["method"] == "gptq" else rtn(w, fmt)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp{os.getpid()}")
    torch.save({"w": q.cpu(), "scales": scales.cpu(), "smooth": None if smooth is None else smooth.cpu()}, tmp)
    os.replace(tmp, path)
    return q


@torch.no_grad()
def apply_recipe(model, recipe_name: str, verbose: bool = True) -> dict:
    """Replaces the recipe's W8A8 Linears of the predictor by their fake-quant modules (ActQuantLinear)."""
    from .calibrate import load_hessian

    layers = RECIPES[recipe_name]["layers"]
    t0 = time.time()
    replaced = 0
    for name, module in list(model.named_modules()):
        spec = spec_of(layers, name)
        if spec is None or not isinstance(module, torch.nn.Linear):
            continue
        smooth = None
        if spec.get("smooth") is not None:
            smooth = smooth_vector(load_hessian(name, module.weight.device)["amax"], module.weight, spec["smooth"])
        q = quantize_weight(name, module, spec, smooth)
        parent, _, child = name.rpartition(".")
        setattr(model.get_submodule(parent), child, ActQuantLinear(module, q, smooth, mode="tok"))
        replaced += 1
    if verbose:
        print(f"[{recipe_name}] {replaced} W8A8 layers in {time.time() - t0:.0f}s", flush=True)
    return {"replaced": replaced}
