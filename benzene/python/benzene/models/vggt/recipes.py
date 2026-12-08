"""Quantization recipes for VGGT and their application to the model.

A recipe is a precision setting for everything left unquantized (agg: autocast dtype of the aggregator, head: of the
camera / depth / point heads, None = fp32) plus an ordered list of (module regex, spec); the first match wins,
unmatched Linear / Conv layers keep their weights. spec keys (as in cosmos3_edge/recipes.py):
  fmt          int8_pc (per output column int8) | q8_0 | q4_0 | int4_g128 | iq4_nl | int4_pc
  method       rtn | gptq | gptaq (sequential block-wise asymmetric GPTAQ; fixed scales from original W)
  act_order    GPTQ column order by diag(H)                                     [True]
  gptaq_alpha  GPTAQ asymmetric shift weight (0 = GPTQ with quantized inputs)   [0.25]
  gptaq_damp   GPTAQ relative diagonal damping for asymmetric shift solve       [0.05]
  gptaq_calib  number of calibration samples for sequential GPTAQ               [16]
  a8           activation fake-quant (Linear: ActQuantLinear; convolution: vgq.ActQuantConv)  [False]
  amode        Linear: "tok" (int8) | "tok4" | "blk32_4" | "blk128_4" (int4)    ["tok"]
               convolutions: "tok" (one scale per GEMM row = output pixel over its receptive field) | "tens" (per frame)
  rot          Hadamard input rotation for Linear layers: None (off) | "full" (full K) | "hw64" (full K for qkv/fc1,
               64 for proj/fc2) | int block size                                [None]
  clip         activation clip ratio before quantization (e.g. 0.90 for rotated 4-bit)  [1.0]
  smooth       SmoothQuant alpha (applied after rotation when rot is set; None = off)
  skip         leave the module as it is (to exempt a layer from a later, broader regex)

The device recipe w8a8_tfc quantizes every Linear of the transformer (DINOv2 patch embedding blocks, frame and global
blocks) and of the camera head as the Cosmos 3 Edge W8A8 path (per-channel int8 GPTQ weights, per-token int8
activations, SmoothQuant 0.5 folded into the preceding norm / output stage); the DPT heads stay fp16 (the device runs
them on the fp16 HMX GEMM). The int8 DPT recipes (w8a8_all, only_dpt*) quantize the DPT heads as well.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import time
from collections.abc import Callable
from pathlib import Path

import torch

from benzene.quantization import (
    FORMATS,
    ActQuantLinear,
    _fp16,
    apply_hadamard,
    gptaq,
    gptq,
    hadamard_signs,
    padded_cols,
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
W8A8S_GPTAQ = dict(fmt="int8_pc", method="gptaq", a8=True, smooth=0.5, gptaq_alpha=0.25)
SKIP_LAST = [(DPT_LAST, dict(skip=True))]

RECIPES: dict[str, tuple[dict, list]] = {
    "fp32": (dict(agg=None, head=None), []),             # the reference
    "bf16": (dict(agg=torch.bfloat16, head=None), []),   # official mixed precision
    "fp16": (F16, []),                                  # the device's float floor
    # ---- W8A8 as the HMX int8 GEMM runs it
    "w8a8_tf": (F16, _r(TF, **W8A8S)),
    "w8a8_tfc": (F16, _r(TF + [CAM], **W8A8S)),
    "w8a8_tf_gptaq": (F16, _r(TF, **W8A8S_GPTAQ)),
    "w8a8_tfc_gptaq": (F16, _r(TF, **W8A8S_GPTAQ) + _r([CAM], **W8A8S)),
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
    "w4pc_a8_tf_gptaq": (F16, _r(TF, fmt="int4_pc", method="gptaq", a8=True, smooth=0.5, gptaq_alpha=0.25)),
    "w4pc_a8_tf_rot": (F16, _r(TF, fmt="int4_pc", method="gptq", a8=True, rot="full")),
    "w4pc_a8_tf_rot_hw64": (F16, _r(TF, fmt="int4_pc", method="gptq", a8=True, rot="hw64")),
    "w4g128_a8_tf_rot": (F16, _r(TF, fmt="int4_g128", method="gptq", act_order=False, a8=True, rot="full")),
    "w4g128_a8_tf_dsfgq_hw64": (F16, _r(TF, fmt="int4_g128", method="gptq", a8=True, rot="hw64", smooth=0.5)),
    "w4g32_a8_tf_sq05": (F16, _r(TF, fmt="q4_0", method="gptq", a8=True, smooth=0.5)),
    "w4g32_a8_tf_gptaq": (F16, _r(TF, fmt="q4_0", method="gptaq", a8=True, smooth=0.5, gptaq_alpha=0.25)),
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
    if spec.get("method") == "gptaq":
        key["gptaq_alpha"] = spec.get("gptaq_alpha", 0.25)
        key["gptaq_calib"] = spec.get("gptaq_calib", 16)
        if spec.get("gptaq_damp", 0.05) != 0.05:
            key["gptaq_damp"] = spec["gptaq_damp"]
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


def _save_qweight(path: Path, key: dict, q: torch.Tensor, scales: torch.Tensor,
                  fmt_name: str, smooth: torch.Tensor | None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    (path.parent / "spec.json").write_text(json.dumps(key))
    tmp = path.with_suffix(f".tmp{os.getpid()}")
    torch.save({"w": q.cpu(), "scales": scales.cpu(), "fmt": fmt_name,
                "smooth": None if smooth is None else smooth.cpu()}, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def quantize_weight(name: str, mod: torch.nn.Module, spec: dict, smooth: torch.Tensor | None,
                    out_dir: Path, rot_block: int = 1, rot_signs: torch.Tensor | None = None) -> torch.Tensor:
    """Dequantized fp32 GEMM weight (weight_matrix layout, optionally Hadamard-rotated and times the smoothing vector);
    cached on disk under out_dir (the port's: its Hessians are there too)."""
    from .calibrate import load_hessian

    path, key = cache_path(name, spec, out_dir)
    if path.exists():
        return torch.load(path, map_location=mod.weight.device)["w"].float()
    if spec["method"] == "gptaq":
        raise ValueError(f"{name}: gptaq weight was not precomputed (only aggregator transformer blocks support gptaq)")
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
    _save_qweight(path, key, q, scales, fmt.name, smooth)
    return q


@torch.no_grad()
def _fake_quant_act(x: torch.Tensor, smooth: torch.Tensor | None, mode: str = "tok", clip: float = 1.0) -> torch.Tensor:
    """Activation fake-quantization matching ActQuantLinear, returned in unscaled space for GPTAQ covariance."""
    xf = x / smooth[None, :] if smooth is not None else x
    if mode == "tok":
        d = _fp16(xf.abs().amax(-1, keepdim=True).clamp_min(1e-8) * clip / 127.0)
        d = torch.where(d == 0, torch.ones_like(d), d)
        xq = (xf / d).round().clamp(-127, 127) * d
    elif mode == "tok4":
        d = _fp16(xf.abs().amax(-1, keepdim=True).clamp_min(1e-8) * clip / 7.0)
        d = torch.where(d == 0, torch.ones_like(d), d)
        xq = (xf / d).round().clamp(-7, 7) * d
    elif mode == "blk32":
        k = xf.shape[-1]
        pad = padded_cols(k) - k
        xb = torch.nn.functional.pad(xf, (0, pad)).unflatten(-1, (-1, 32))
        d = _fp16(xb.abs().amax(-1, keepdim=True) * clip / 127.0)
        d = torch.where(d == 0, torch.ones_like(d), d)
        xq = ((xb / d).round().clamp(-127, 127) * d).flatten(-2)[..., :k]
    elif mode in ("blk32_4", "blk128_4"):
        g = 32 if mode == "blk32_4" else 128
        k = xf.shape[-1]
        pad = padded_cols(k, g) - k
        xb = torch.nn.functional.pad(xf, (0, pad)).unflatten(-1, (-1, g))
        d = _fp16(xb.abs().amax(-1, keepdim=True).clamp_min(1e-8) * clip / 7.0)
        d = torch.where(d == 0, torch.ones_like(d), d)
        xq = ((xb / d).round().clamp(-7, 7) * d).flatten(-2)[..., :k]
    else:
        raise ValueError(f"unsupported GPTAQ activation mode: {mode!r}")
    return xq * smooth[None, :] if smooth is not None else xq


@torch.no_grad()
def _fit_block_linear_gptaq(lin_fp: torch.nn.Linear, full_name: str, spec: dict,
                            xs_f: list[torch.Tensor], xs_q: list[torch.Tensor],
                            out_dir: Path, post_amax: dict[object, dict[str, torch.Tensor]],
                            device: torch.device) -> torch.nn.Module:
    """Fit one Linear layer with sequential fixed-scale GPTAQ (or load from cache) and return its quantized module."""
    from .calibrate import load_hessian

    rot_bs = rotation_block(spec.get("rot"), full_name, lin_fp.in_features)
    rot_signs = hadamard_signs(full_name, lin_fp.in_features, device) if rot_bs > 1 else None
    smooth = None
    if spec.get("a8") and spec.get("smooth") is not None:
        if rot_bs > 1:
            w_rot = apply_hadamard(lin_fp.weight.detach().float() * rot_signs[None, :], rot_bs)
            smooth = linear_smooth_vector(post_amax[spec["rot"]][full_name], w_rot, spec["smooth"])
        else:
            smooth = smooth_vector(lin_fp, load_hessian(full_name, device, out_dir)["amax"], spec["smooth"])

    path, key = cache_path(full_name, spec, out_dir)
    if path.exists():
        q = torch.load(path, map_location=device)["w"].float()
    elif spec["method"] == "gptaq":
        K = lin_fp.in_features
        fmt = FORMATS[spec["fmt"]]
        w = lin_fp.weight.detach().float()
        if rot_bs > 1:
            w = apply_hadamard(w * rot_signs[None, :], rot_bs)
        H_qq = torch.zeros(K, K, device=device, dtype=torch.float32)
        C_fq = torch.zeros(K, K, device=device, dtype=torch.float32)
        n_total = 0
        use_a8 = bool(spec.get("a8"))
        amode = spec.get("amode", "tok")
        clip = spec.get("clip", 1.0)
        for xf_t, xq_t in zip(xs_f, xs_q):
            xf = xf_t.to(device).float().reshape(-1, K)
            xq = xq_t.to(device).float().reshape(-1, K)
            if rot_bs > 1:
                xf = apply_hadamard(xf * rot_signs[None, :], rot_bs)
                xq = apply_hadamard(xq * rot_signs[None, :], rot_bs)
            if use_a8:
                xq = _fake_quant_act(xq, smooth, mode=amode, clip=clip)
            H_qq.addmm_(xq.T, xq)
            C_fq.addmm_(xf.T, xq)
            n_total += xf.shape[0]
        H_qq /= n_total
        C_fq /= n_total
        assert fmt.group == 0 or w.shape[1] % fmt.group == 0, f"{full_name}: K {w.shape[1]} not a multiple of block"
        q, scales = gptaq(
            w, H_qq, C_fq, fmt,
            alpha=spec.get("gptaq_alpha", 0.25),
            gptaq_damp=spec.get("gptaq_damp", 0.05),
            act_order=spec.get("act_order", True),
            input_scale=smooth,
        )
        _save_qweight(path, key, q, scales, fmt.name, smooth)
    else:
        q = quantize_weight(full_name, lin_fp, spec, smooth, out_dir, rot_block=rot_bs, rot_signs=rot_signs)

    if spec.get("a8"):
        return ActQuantLinear(lin_fp, q, smooth, mode=spec.get("amode", "tok"),
                              rot_block=rot_bs, rot_signs=rot_signs, clip=spec.get("clip", 1.0))
    lin_q = copy.deepcopy(lin_fp)
    lin_q.weight.data.copy_(q.to(lin_q.weight.dtype))
    return lin_q


@torch.no_grad()
def _quantize_block_gptaq(bf: torch.nn.Module, bq: torch.nn.Module, prefix: str, specs: dict[str, dict],
                          xs_fp: list[torch.Tensor], xs_q: list[torch.Tensor], pos_list: list[torch.Tensor | None],
                          out_dir: Path, post_amax: dict[object, dict[str, torch.Tensor]],
                          device: torch.device) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Run one ViT block (DINOv2 / frame / global) sequentially with paired FP and quantized activations."""
    ac = lambda: torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda")

    n1_fp, n1_q = [], []
    for xf, xq in zip(xs_fp, xs_q):
        with ac():
            n1_fp.append(bf.norm1(xf.to(device)).half().cpu())
            n1_q.append(bq.norm1(xq.to(device)).half().cpu())
    qkv_name = f"{prefix}.attn.qkv"
    if qkv_name in specs:
        bq.attn.qkv = _fit_block_linear_gptaq(
            bf.attn.qkv, qkv_name, specs[qkv_name], n1_fp, n1_q, out_dir, post_amax, device
        )

    p_fp, p_q = [], []

    def _cap(buf: list[torch.Tensor]):
        def fn(_m, inp):
            buf.append(inp[0].detach().half().cpu())
        return fn

    h1 = bf.attn.proj.register_forward_pre_hook(_cap(p_fp))
    h2 = bq.attn.proj.register_forward_pre_hook(_cap(p_q))
    for nf, nq, pos in zip(n1_fp, n1_q, pos_list):
        pos_d = None if pos is None else pos.to(device)
        with ac():
            _ = bf.attn(nf.to(device), pos=pos_d) if pos_d is not None else bf.attn(nf.to(device))
            _ = bq.attn(nq.to(device), pos=pos_d) if pos_d is not None else bq.attn(nq.to(device))
    h1.remove()
    h2.remove()
    proj_name = f"{prefix}.attn.proj"
    if proj_name in specs:
        bq.attn.proj = _fit_block_linear_gptaq(
            bf.attn.proj, proj_name, specs[proj_name], p_fp, p_q, out_dir, post_amax, device
        )

    mid_fp, mid_q, n2_fp, n2_q = [], [], [], []
    for xf, xq, pf, pq in zip(xs_fp, xs_q, p_fp, p_q):
        with ac():
            mf = xf.to(device) + bf.ls1(bf.attn.proj(pf.to(device)))
            mq = xq.to(device) + bq.ls1(bq.attn.proj(pq.to(device)))
            mid_fp.append(mf.half().cpu())
            mid_q.append(mq.half().cpu())
            n2_fp.append(bf.norm2(mf).half().cpu())
            n2_q.append(bq.norm2(mq).half().cpu())
    fc1_name = f"{prefix}.mlp.fc1"
    if fc1_name in specs:
        bq.mlp.fc1 = _fit_block_linear_gptaq(
            bf.mlp.fc1, fc1_name, specs[fc1_name], n2_fp, n2_q, out_dir, post_amax, device
        )

    h_fp, h_q = [], []
    for nf, nq in zip(n2_fp, n2_q):
        with ac():
            h_fp.append(bf.mlp.act(bf.mlp.fc1(nf.to(device))).half().cpu())
            h_q.append(bq.mlp.act(bq.mlp.fc1(nq.to(device))).half().cpu())
    fc2_name = f"{prefix}.mlp.fc2"
    if fc2_name in specs:
        bq.mlp.fc2 = _fit_block_linear_gptaq(
            bf.mlp.fc2, fc2_name, specs[fc2_name], h_fp, h_q, out_dir, post_amax, device
        )

    out_fp, out_q = [], []
    for mf, mq, hf, hq in zip(mid_fp, mid_q, h_fp, h_q):
        with ac():
            out_fp.append((mf.to(device) + bf.ls2(bf.mlp.fc2(hf.to(device)))).half().cpu())
            out_q.append((mq.to(device) + bq.ls2(bq.mlp.fc2(hq.to(device)))).half().cpu())
    return out_fp, out_q


@torch.no_grad()
def _prepare_vggt_gptaq(model, specs: dict[str, dict], out_dir: Path,
                        post_amax: dict[object, dict[str, torch.Tensor]],
                        calib_files_fn: Callable[[int], list[str]] | None,
                        load_sample_fn: Callable[[str | Path, str], dict] | None,
                        verbose: bool) -> None:
    """Sequentially compute and cache all uncached method='gptaq' transformer block weights."""
    uncached = [n for n, s in specs.items()
                if s.get("method") == "gptaq" and not cache_path(n, s, out_dir)[0].exists()]
    if not uncached:
        return
    os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
    if calib_files_fn is None:
        from .calibrate import calibration_files as calib_files_fn
    if load_sample_fn is None:
        from .runner import load_sample as load_sample_fn

    n_calib = max(specs[n].get("gptaq_calib", 16) for n in uncached)
    device = next(model.parameters()).device
    agg = model.aggregator
    t0 = time.time()
    files = calib_files_fn(n_calib)
    ac = lambda: torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda")

    xs_fp, xs_q, hw_list = [], [], []
    for f in files:
        images = load_sample_fn(f, str(device))["x"][None]
        B, S, C_in, H, W = images.shape
        hw_list.append((B, S, H, W))
        with ac():
            imgs = (images - agg._resnet_mean) / agg._resnet_std
            imgs = imgs.view(B * S, C_in, H, W)
            x = agg.patch_embed.prepare_tokens_with_masks(imgs, None)
        xs_fp.append(x.half().cpu())
        xs_q.append(x.half().cpu())

    none_pos = [None] * len(files)
    n_dino = len(agg.patch_embed.blocks)
    for i in range(n_dino):
        bf = agg.patch_embed.blocks[i]
        bq = copy.deepcopy(bf)
        xs_fp, xs_q = _quantize_block_gptaq(
            bf, bq, f"aggregator.patch_embed.blocks.{i}", specs, xs_fp, xs_q, none_pos, out_dir, post_amax, device
        )
        del bq
        if verbose and (i + 1) % 12 == 0:
            print(f"  [gptaq] DINO {i + 1}/{n_dino} ({time.time() - t0:.0f}s)", flush=True)

    need_aa = any(re.search(FRAME, n) or re.search(GLOBAL, n) for n in uncached)
    if not need_aa:
        return

    from vggt.models.aggregator import slice_expand_and_flatten

    tokens_fp, tokens_q, pos_frame, pos_global = [], [], [], []
    n_reg = agg.patch_embed.num_register_tokens
    for xf, xq, (B, S, H, W) in zip(xs_fp, xs_q, hw_list):
        with ac():
            pf = agg.patch_embed.norm(xf.to(device))[:, 1 + n_reg:]
            pq = agg.patch_embed.norm(xq.to(device))[:, 1 + n_reg:]
            cam_tok = slice_expand_and_flatten(agg.camera_token, B, S)
            reg_tok = slice_expand_and_flatten(agg.register_token, B, S)
            tf = torch.cat([cam_tok, reg_tok, pf], dim=1)
            tq = torch.cat([cam_tok, reg_tok, pq], dim=1)
            pos = agg.position_getter(B * S, H // agg.patch_size, W // agg.patch_size, device=device)
            if agg.patch_start_idx > 0:
                pos = pos + 1
                pos_sp = torch.zeros(B * S, agg.patch_start_idx, 2, device=device, dtype=pos.dtype)
                pos = torch.cat([pos_sp, pos], dim=1)
            _, P, _ = tf.shape
            tokens_fp.append(tf.half().cpu())
            tokens_q.append(tq.half().cpu())
            pos_frame.append(pos.cpu())
            pos_global.append(pos.view(B, S * P, 2).cpu())

    for i in range(agg.aa_block_num):
        bf = agg.frame_blocks[i]
        bq = copy.deepcopy(bf)
        tokens_fp, tokens_q = _quantize_block_gptaq(
            bf, bq, f"aggregator.frame_blocks.{i}", specs, tokens_fp, tokens_q, pos_frame, out_dir, post_amax, device
        )
        del bq

        g_fp = [t.view(hw[0], hw[1] * t.shape[1], t.shape[2]) for t, hw in zip(tokens_fp, hw_list)]
        g_q = [t.view(hw[0], hw[1] * t.shape[1], t.shape[2]) for t, hw in zip(tokens_q, hw_list)]
        bgf = agg.global_blocks[i]
        bgq = copy.deepcopy(bgf)
        g_fp, g_q = _quantize_block_gptaq(
            bgf, bgq, f"aggregator.global_blocks.{i}", specs, g_fp, g_q, pos_global, out_dir, post_amax, device
        )
        del bgq
        tokens_fp = [t.view(hw[0] * hw[1], t.shape[1] // hw[1], -1) for t, hw in zip(g_fp, hw_list)]
        tokens_q = [t.view(hw[0] * hw[1], t.shape[1] // hw[1], -1) for t, hw in zip(g_q, hw_list)]
        if verbose and (i + 1) % 12 == 0:
            print(f"  [gptaq] AA {i + 1}/{agg.aa_block_num} ({time.time() - t0:.0f}s)", flush=True)


@torch.no_grad()
def apply_recipe(model, recipe_name: str, verbose: bool = True, recipes: dict | None = None,
                 out_dir: Path | None = None,
                 calib_files_fn: Callable[[int], list[str]] | None = None,
                 load_sample_fn: Callable[[str | Path, str], dict] | None = None) -> dict:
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
    if any(s.get("method") == "gptaq" for s in specs.values()):
        _prepare_vggt_gptaq(model, specs, out_dir, post_amax, calib_files_fn, load_sample_fn, verbose)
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
