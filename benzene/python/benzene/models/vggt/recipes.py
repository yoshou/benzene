"""Quantization recipes for VGGT and their application to the model.

A recipe is a precision setting for everything left unquantized (agg: autocast dtype of the aggregator, head: of the
camera / depth / point heads, None = fp32) plus an ordered list of (module regex, spec); the first match wins,
unmatched Linear / Conv layers keep their weights. spec keys (as in cosmos3_edge/recipes.py):
  fmt        int8_pc (per output column int8) | q8_0 | q4_0 | int4_g128 | iq4_nl | int4_pc
  method     rtn | gptq
  act_order  GPTQ column order by diag(H)                                       [True]
  a8         activation fake-quant (Linear: ActQuantLinear; convolution: vgq.ActQuantConv)  [False]
  amode      Linear: "tok" (int8) | "tok4" | "blk32_4" | "blk128_4" (int4)      ["tok"]
             convolutions: "tok" (one scale per GEMM row = output pixel over its receptive field) | "tens" (per frame)
  rot        Hadamard input rotation for Linear layers: None (off) | "full" (full K) | "hw64" (full K for qkv/fc1,
             64 for proj/fc2) | int block size                                  [None]
  clip       activation clip ratio before quantization (e.g. 0.90 for rotated 4-bit)  [1.0]
  smooth     SmoothQuant alpha (applied after rotation when rot is set; None = off)
  skip       leave the module as it is (to exempt a layer from a later, broader regex)

The device recipe w8a8_tfc quantizes every Linear of the transformer (DINOv2 patch embedding blocks, frame and global
blocks) and of the camera head as the Cosmos 3 Edge W8A8 path (per-channel int8 GPTQ weights, per-token int8
activations, SmoothQuant 0.5 folded into the preceding norm / output stage); the DPT heads stay fp16 (the device runs
them on the fp16 HMX GEMM). The int8 DPT recipes (w8a8_all, only_dpt*) quantize the DPT heads as well.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path

import torch

from benzene.quantization import (
    FORMATS,
    ActQuantLinear,
    apply_hadamard,
    gptq,
    hadamard_signs,
    rotate_hessian,
    rtn,
    smooth_vector as linear_smooth_vector,
)

from .convolution_quantization import ActQuantConv, taps, weight_matrix
from .paths import OUT_DIR

PATCH = r"^aggregator\.patch_embed\.patch_embed\.proj$"
DINO = r"^aggregator\.patch_embed\.blocks\."
FRAME = r"^aggregator\.frame_blocks\."
GLOBAL = r"^aggregator\.global_blocks\."
CAM = r"^camera_head\.(trunk\.|poseLN_modulation\.|pose_branch\.fc1$)"
DPT = r"^(depth|point)_head\.(projects|resize_layers|scratch)\."
DPT_LAST = r"^(depth|point)_head\.scratch\.output_conv2\.2$"
TF = [DINO, FRAME, GLOBAL]
QUANTIZABLE = (torch.nn.Linear, torch.nn.Conv2d, torch.nn.ConvTranspose2d)

F16 = dict(agg=torch.float16, head=torch.float16)


def _r(regexes, **spec):
    return [(rx, spec) for rx in regexes]


W8A8S = dict(fmt="int8_pc", method="gptq", a8=True, smooth=0.5)
SKIP_LAST = [(DPT_LAST, dict(skip=True))]

RECIPES: dict[str, tuple[dict, list]] = {
    "fp32": (dict(agg=None, head=None), []),             # the reference
    "bf16": (dict(agg=torch.bfloat16, head=None), []),   # official mixed precision
    "fp16": (F16, []),                                  # the device's float floor
    # ---- W8A8 as the HMX int8 GEMM runs it
    "w8a8_tf": (F16, _r(TF, **W8A8S)),
    "w8a8_tfc": (F16, _r(TF + [CAM], **W8A8S)),
    "w8a8_tfc_dfc2": (F16, [(DINO + r".*\.mlp\.fc2$", dict(skip=True))] + _r(TF + [CAM], **W8A8S)),  # DINOv2 fc2 fp16
    "w8a8_all": (F16, _r(TF + [CAM], **W8A8S) + SKIP_LAST + _r([DPT], **W8A8S, amode="tok")),
    "w8a8_all_tens": (F16, _r(TF + [CAM], **W8A8S) + SKIP_LAST + _r([DPT], **W8A8S, amode="tens")),
    "w8a8_all_last": (F16, _r(TF + [CAM, DPT], **W8A8S, amode="tok")),
    "w8a8_all_patch": (F16, _r(TF + [CAM, PATCH], **W8A8S) + SKIP_LAST + _r([DPT], **W8A8S, amode="tok")),
    # ---- ablations of the transformer part
    "w8a8_tf_rtn": (F16, _r(TF, fmt="int8_pc", method="rtn", a8=True, smooth=0.5)),
    "w8a8_tf_sq0": (F16, _r(TF, fmt="int8_pc", method="gptq", a8=True)),
    "w8_tf": (F16, _r(TF, fmt="int8_pc", method="gptq")),  # weights only
    # ---- one part at a time
    "only_dino": (F16, _r([DINO], **W8A8S)),
    "only_frame": (F16, _r([FRAME], **W8A8S)),
    "only_global": (F16, _r([GLOBAL], **W8A8S)),
    "only_cam": (F16, _r([CAM], **W8A8S)),
    "only_dino_qkv": (F16, _r([DINO + r".*\.attn\.qkv$"], **W8A8S)),
    "only_dino_proj": (F16, _r([DINO + r".*\.attn\.proj$"], **W8A8S)),
    "only_dino_fc1": (F16, _r([DINO + r".*\.mlp\.fc1$"], **W8A8S)),
    "only_dino_fc2": (F16, _r([DINO + r".*\.mlp\.fc2$"], **W8A8S)),
    "only_dpt": (F16, SKIP_LAST + _r([DPT], **W8A8S, amode="tok")),
    "only_dpt_tens": (F16, SKIP_LAST + _r([DPT], **W8A8S, amode="tens")),
    # ---- without calibration data (RTN, no smoothing): the DPT activation modes
    "only_dpt_rtn0": (F16, SKIP_LAST + _r([DPT], fmt="int8_pc", method="rtn", a8=True, amode="tok")),
    "only_dpt_rtn0_tens": (F16, SKIP_LAST + _r([DPT], fmt="int8_pc", method="rtn", a8=True, amode="tens")),
    # ---- Hadamard rotation (QuaRot / QuantVGGT DS-FGQ) on the transformer: W8A8, W4A8, W4A4
    "w8a8_tf_rot": (F16, _r(TF, fmt="int8_pc", method="gptq", a8=True, rot="full")),
    "w8a8_tf_rot_hw64": (F16, _r(TF, fmt="int8_pc", method="gptq", a8=True, rot="hw64")),
    "w8a8_tf_dsfgq_hw64": (F16, _r(TF, fmt="int8_pc", method="gptq", a8=True, rot="hw64", smooth=0.5)),
    "w4pc_a8_tf_sq05": (F16, _r(TF, fmt="int4_pc", method="gptq", a8=True, smooth=0.5)),
    "w4pc_a8_tf_rot": (F16, _r(TF, fmt="int4_pc", method="gptq", a8=True, rot="full")),
    "w4pc_a8_tf_rot_hw64": (F16, _r(TF, fmt="int4_pc", method="gptq", a8=True, rot="hw64")),
    "w4g128_a8_tf_rot": (F16, _r(TF, fmt="int4_g128", method="gptq", act_order=False, a8=True, rot="full")),
    "w4g128_a8_tf_dsfgq_hw64": (F16, _r(TF, fmt="int4_g128", method="gptq", a8=True, rot="hw64", smooth=0.5)),
    "w4g32_a8_tf_sq05": (F16, _r(TF, fmt="q4_0", method="gptq", a8=True, smooth=0.5)),
    "w4g32_a8_tf_rot": (F16, _r(TF, fmt="q4_0", method="gptq", a8=True, rot="full")),
    "w4g32_a8_tf_rot_hw64": (F16, _r(TF, fmt="q4_0", method="gptq", a8=True, rot="hw64")),
    "w4g128_a4t_tf_rot": (F16, _r(TF, fmt="int4_g128", method="gptq", a8=True, amode="tok4", rot="full", clip=0.90)),
    "w4g128_a4g128_tf_rot": (F16, _r(TF, fmt="int4_g128", method="gptq", a8=True, amode="blk128_4", rot="full", clip=0.90)),
    "w4g32_a4g32_tf_rot": (F16, _r(TF, fmt="q4_0", method="gptq", a8=True, amode="blk32_4", rot="full", clip=0.90)),
}
DEVICE_RECIPE = "w8a8_tfc"  # the recipe the device runs: export_hexmodel's and the checks' default


def spec_of(recipe: list, name: str) -> dict | None:
    for rx, spec in recipe:
        if re.search(rx, name):
            return None if spec.get("skip") else spec
    return None


def rotation_block(rot, name: str, cols: int) -> int:
    """Hadamard block size for Linear `name` with K=`cols` (1 = no rotation)."""
    if not rot or rot in (1, "none"):
        return 1
    if rot == "full":
        return cols
    if rot == "hw64":
        return 64 if name.endswith((".attn.proj", ".mlp.fc2")) else cols
    if isinstance(rot, int):
        return min(rot, cols)
    raise ValueError(f"unknown rot spec: {rot!r}")


def cache_path(name: str, spec: dict, out_dir: Path) -> tuple[Path, dict]:
    """The cache file of a layer's quantized weight under a port's out_dir, and its key (the spec's weight fields)."""
    key = {k: spec.get(k) for k in ("fmt", "method", "act_order", "smooth")}
    if spec.get("rot"):
        key["rot"] = spec["rot"]
    h = hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()[:10]
    return out_dir / "qweights" / h / f"{name}.pt", key


def smooth_vector(mod: torch.nn.Module, amax: torch.Tensor, alpha: float) -> torch.Tensor:
    """SmoothQuant vector per input channel: amax^a / wmax^(1-a), wmax over every weight reading the channel."""
    w = weight_matrix(mod).float()
    if isinstance(mod, torch.nn.Conv2d):
        w = w.reshape(w.shape[0], -1, taps(mod)).abs().amax(2)  # (ci, ky, kx) columns -> ci
    wmax = w.abs().amax(0).clamp_min(1e-5)
    s = amax.float().to(w.device).clamp_min(1e-5).pow(alpha) / wmax.pow(1 - alpha)
    return s.clamp(1e-2, 1e3)


@torch.inference_mode()
def _post_rotation_amax(model, target_specs: dict[str, dict], rot, out_dir: Path,
                        calib_count: int = 16) -> dict[str, torch.Tensor]:
    """Per-channel |x| max after Hadamard rotation `rot` over `calib_count` calibration samples; cached under out_dir."""
    path = out_dir / "hessians" / f".post_amax_{rot}_c{calib_count}.pt"
    if path.exists():
        return torch.load(path, map_location="cpu", weights_only=False)
    from .calibrate import calibration_files
    from .runner import load_sample, predict

    device = next(model.parameters()).device
    amax: dict[str, torch.Tensor] = {}
    handles = []
    for name, spec in target_specs.items():
        if spec.get("rot") != rot or spec.get("smooth") is None:
            continue
        mod = model.get_submodule(name)
        if not isinstance(mod, torch.nn.Linear):
            continue
        bs = rotation_block(rot, name, mod.in_features)
        if bs <= 1:
            continue
        signs = hadamard_signs(name, mod.in_features, device)
        amax[name] = torch.zeros(mod.in_features, device=device, dtype=torch.float32)

        def _hook(n=name, b=bs, s=signs):
            def fn(_m, inp):
                x = apply_hadamard(inp[0].detach().float().reshape(-1, inp[0].shape[-1]) * s, b)
                amax[n] = torch.maximum(amax[n], x.abs().amax(0))
            return fn

        handles.append(mod.register_forward_pre_hook(_hook()))
    for f in calibration_files(calib_count):
        predict(model, load_sample(f, str(device))["x"], agg=torch.float16, head=None)
    for h in handles:
        h.remove()
    out = {k: v.cpu() for k, v in amax.items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp{os.getpid()}")
    torch.save(out, tmp)
    os.replace(tmp, path)
    return out


@torch.no_grad()
def quantize_weight(name: str, mod: torch.nn.Module, spec: dict, smooth: torch.Tensor | None,
                    out_dir: Path, rot_block: int = 1, rot_signs: torch.Tensor | None = None) -> torch.Tensor:
    """Dequantized fp32 GEMM weight (weight_matrix layout, optionally Hadamard-rotated and times the smoothing vector);
    cached on disk under out_dir (the port's: its Hessians are there too)."""
    from .calibrate import load_hessian

    path, key = cache_path(name, spec, out_dir)
    if path.exists():
        return torch.load(path, map_location=mod.weight.device)["w"].float()
    fmt = FORMATS[spec["fmt"]]
    w = weight_matrix(mod).float()
    H = load_hessian(name, w.device, out_dir)["H"].float() if spec["method"] == "gptq" or fmt.group else None
    if rot_block > 1:
        assert isinstance(mod, torch.nn.Linear) and rot_signs is not None
        w = apply_hadamard(w * rot_signs[None, :], rot_block)
        if H is not None:
            H = rotate_hessian(H, rot_signs, rot_block)
    if smooth is not None:
        ks = smooth.repeat_interleave(taps(mod)) if isinstance(mod, torch.nn.Conv2d) else smooth
        w = w * ks[None, :]
        if H is not None:
            H = H / ks[:, None] / ks[None, :]
    assert fmt.group == 0 or w.shape[1] % fmt.group == 0, f"{name}: K {w.shape[1]} not a multiple of the block"
    if spec["method"] == "gptq":
        q, scales = gptq(w, H, fmt, act_order=spec.get("act_order", True))
    else:
        q, scales = rtn(w, fmt, None if H is None else torch.diag(H))
    path.parent.mkdir(parents=True, exist_ok=True)
    (path.parent / "spec.json").write_text(json.dumps(key))
    tmp = path.with_suffix(f".tmp{os.getpid()}")
    torch.save({"w": q.cpu(), "scales": scales.cpu(), "fmt": fmt.name, "smooth": None if smooth is None else smooth.cpu()},
               tmp)
    os.replace(tmp, path)
    return q


@torch.no_grad()
def apply_recipe(model, recipe_name: str, verbose: bool = True, recipes: dict | None = None,
                 out_dir: Path | None = None) -> dict:
    """Quantizes the model's layers by the recipe: quantized weights in place, activation-quantized layers replaced by
    their fake-quant modules (ActQuantLinear, ActQuantConv). recipes and out_dir (its quantized weights and Hessians):
    VGGT's RECIPES and OUT_DIR, or both another VGGT-architecture port's."""
    from .calibrate import load_hessian

    if (recipes is None) != (out_dir is None):
        raise ValueError("a port's recipes go with its out_dir")
    recipes, out_dir = (RECIPES, OUT_DIR) if recipes is None else (recipes, out_dir)
    prec, recipe = recipes[recipe_name]
    t0 = time.time()
    names = [n for n, m in model.named_modules() if isinstance(m, QUANTIZABLE)]
    specs = {n: spec for n in names if (spec := spec_of(recipe, n)) is not None}
    # Collect post-rotation activation maxima before replacing any layers (for DS-FGQ recipes: rot + smooth)
    post_amax: dict[object, dict[str, torch.Tensor]] = {}
    for spec in specs.values():
        rot = spec.get("rot")
        if rot and spec.get("a8") and spec.get("smooth") is not None and rot not in post_amax:
            post_amax[rot] = _post_rotation_amax(model, specs, rot, out_dir)
    replaced, params = 0, 0
    for name, spec in specs.items():
        mod = model.get_submodule(name)
        rot_bs = rotation_block(spec.get("rot"), name, mod.in_features) if isinstance(mod, torch.nn.Linear) else 1
        rot_signs = hadamard_signs(name, mod.in_features, mod.weight.device) if rot_bs > 1 else None
        smooth = None
        if spec.get("a8") and spec.get("smooth") is not None:
            if rot_bs > 1:
                w_rot = apply_hadamard(mod.weight.detach().float() * rot_signs[None, :], rot_bs)
                smooth = linear_smooth_vector(post_amax[spec["rot"]][name], w_rot, spec["smooth"])
            else:
                smooth = smooth_vector(mod, load_hessian(name, mod.weight.device, out_dir)["amax"], spec["smooth"])
        q = quantize_weight(name, mod, spec, smooth, out_dir, rot_block=rot_bs, rot_signs=rot_signs)
        if spec.get("a8"):
            new = (ActQuantLinear(mod, q, smooth, mode=spec.get("amode", "tok"),
                                  rot_block=rot_bs, rot_signs=rot_signs, clip=spec.get("clip", 1.0))
                   if isinstance(mod, torch.nn.Linear)
                   else ActQuantConv(mod, q, smooth, mode=spec.get("amode", "tok")))
            parent, _, child = name.rpartition(".")
            setattr(model.get_submodule(parent), child, new)
        else:
            from .convolution_quantization import weight_from_matrix

            assert rot_bs == 1, f"{name}: weight-only recipe cannot apply input rotation without ActQuantLinear"
            mod.weight.data.copy_(weight_from_matrix(mod, q).to(mod.weight.dtype))
        replaced += 1
        params += mod.weight.numel()
    if verbose:
        print(f"[{recipe_name}] quantized {replaced} layers ({params / 1e6:.0f}M weights) in {time.time() - t0:.0f}s",
              flush=True)
    return {"replaced": replaced, "params": params, "agg": str(prec["agg"]), "head": str(prec["head"])}
