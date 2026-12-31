"""Calibration statistics for RT-DETRv2-R50 quantization on COCO val2017 (disjoint 128-image calib split).

Collects on 128 calibration images (indices disjoint from the 500-image dev subset):
  - Per-input-channel |x| max (amax), min, max
  - Input Gram matrix H = X^T X / N for GPTQ on every Conv2d and Linear
  - Per-channel 2048-bin histograms for Conv2d inputs (and value_proj outputs for VTCM uint8 value testing)

Cached under OUT_DIR/calib.pt.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from benzene.coco import load_coco_gt
from benzene.models.vggt.convolution_quantization import channel_amax, gemm_rows

from .evaluate import load_resized_rgb_u8
from .network import FP32, load_rtdetrv2
from .paths import COCO_ANN, COCO_IMAGES, OUT_DIR

QUANTIZABLE = (nn.Linear, nn.Conv2d)
HIST_BINS = 2048


def select_calib_images(images_meta: list[dict], n_calib: int = 128) -> list[dict]:
    """Deterministic 128 images disjoint from select_eval_subset(500) (indices 0, 10, 20, ...)."""
    eval_idx = set(np.linspace(0, len(images_meta) - 1, 500, dtype=int).tolist())
    pool = [i for i in range(len(images_meta)) if i not in eval_idx]
    pick = np.linspace(0, len(pool) - 1, n_calib, dtype=int)
    return [images_meta[pool[int(p)]] for p in pick]


@torch.no_grad()
def calibrate(
    device: str = "cuda:0",
    n_calib: int = 128,
    batch_size: int = 8,
    out_path: Path = OUT_DIR / "calib.pt",
) -> Path:
    t0 = time.time()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    images_meta, _, _ = load_coco_gt(COCO_ANN)
    calib_meta = select_calib_images(images_meta, n_calib=n_calib)

    arrs = [load_resized_rgb_u8(COCO_IMAGES / m["file_name"])[0] for m in calib_meta]

    net = load_rtdetrv2(device=device, precision=FP32, deploy=True, fold_bn=True)
    mods = {name: mod for name, mod in net.named_modules() if isinstance(mod, QUANTIZABLE)}

    # Pass 1: H = X^T X / N, amax, min, max (plus output min/max for value_proj)
    state: dict[str, dict] = {}
    out_stats: dict[str, dict] = {}

    def make_pass1_hook(name: str, mod: nn.Module):
        is_conv = isinstance(mod, nn.Conv2d)

        def hook(_m, inputs):
            x = inputs[0].detach()
            if x.numel() == 0:
                return
            am = channel_amax(mod, x).float()
            if is_conv:
                cmin = x.float().amin(dim=(0, 2, 3))
                cmax = x.float().amax(dim=(0, 2, 3))
            else:
                xf = x.float().reshape(-1, x.shape[-1])
                cmin = xf.amin(dim=0)
                cmax = xf.amax(dim=0)

            rec = state.get(name)
            if rec is None:
                k = (
                    mod.in_features
                    if isinstance(mod, nn.Linear)
                    else mod.in_channels * mod.kernel_size[0] * mod.kernel_size[1]
                )
                rec = {
                    "amax": am.clone(),
                    "min": cmin.clone(),
                    "max": cmax.clone(),
                    "H": torch.zeros((k, k), dtype=torch.float64, device=x.device),
                    "n": 0,
                }
                state[name] = rec
            else:
                rec["amax"] = torch.maximum(rec["amax"], am)
                rec["min"] = torch.minimum(rec["min"], cmin)
                rec["max"] = torch.maximum(rec["max"], cmax)

            for rows in gemm_rows(mod, x, max_rows=16384):
                r32 = rows.float()
                rec["H"].add_((r32.T @ r32).double())
                rec["n"] += r32.shape[0]

        return hook

    def make_out_hook(name: str):
        def hook(_m, _inputs, output):
            y = output.detach().float()
            if y.ndim == 4:
                cmin = y.amin(dim=(0, 2, 3))
                cmax = y.amax(dim=(0, 2, 3))
            else:
                yf = y.reshape(-1, y.shape[-1])
                cmin = yf.amin(dim=0)
                cmax = yf.amax(dim=0)
            rec = out_stats.get(name)
            if rec is None:
                out_stats[name] = {"min": cmin.clone(), "max": cmax.clone()}
            else:
                rec["min"] = torch.minimum(rec["min"], cmin)
                rec["max"] = torch.maximum(rec["max"], cmax)

        return hook

    hooks = [mod.register_forward_pre_hook(make_pass1_hook(name, mod)) for name, mod in mods.items()]
    out_hooks = [
        mod.register_forward_hook(make_out_hook(name))
        for name, mod in mods.items()
        if isinstance(mod, nn.Conv2d) or name.endswith(".value_proj")
    ]
    for start in range(0, n_calib, batch_size):
        chunk = arrs[start : start + batch_size]
        x = torch.from_numpy(np.stack(chunk, axis=0)).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32) / 255.0
        net(x)
    for h in hooks + out_hooks:
        h.remove()
    print(f"  pass1 done ({len(state)} modules, {n_calib} imgs) in {time.time() - t0:.1f}s", flush=True)

    # Pass 2: 2048-bin per-channel histograms for all Conv2d inputs and value_proj/conv outputs
    cnn_mods = {name: mod for name, mod in mods.items() if isinstance(mod, nn.Conv2d) and name in state}
    hist_state: dict[str, torch.Tensor] = {}
    bounds: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for name in cnn_mods:
        rec = state[name]
        lo = rec["min"].float().clamp(max=0.0)
        hi = rec["max"].float().clamp(min=0.0)
        hi = torch.where(hi <= lo, lo + 1e-6, hi)
        bounds[name] = (lo, hi)
        hist_state[name] = torch.zeros((lo.shape[0], HIST_BINS), dtype=torch.int64, device=device)

    out_hist: dict[str, torch.Tensor] = {}
    out_bounds: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for name, rec in out_stats.items():
        lo = rec["min"].float().clamp(max=0.0)
        hi = rec["max"].float().clamp(min=0.0)
        hi = torch.where(hi <= lo, lo + 1e-6, hi)
        out_bounds[name] = (lo, hi)
        out_hist[name] = torch.zeros((lo.shape[0], HIST_BINS), dtype=torch.int64, device=device)

    def make_hist_pre_hook(name: str):
        lo, hi = bounds[name]
        inv_span = (HIST_BINS / (hi - lo)).to(device)
        lo_d = lo.to(device)
        c = lo.shape[0]
        offsets = torch.arange(c, device=device, dtype=torch.int64) * HIST_BINS

        def hook(_m, inputs):
            x = inputs[0].detach().float()
            xf = x.permute(1, 0, 2, 3).reshape(c, -1)
            bins = torch.floor((xf - lo_d[:, None]) * inv_span[:, None]).long().clamp(0, HIST_BINS - 1)
            flat = (bins + offsets[:, None]).reshape(-1)
            hist_state[name] += torch.bincount(flat, minlength=c * HIST_BINS).reshape(c, HIST_BINS)

        return hook

    def make_hist_out_hook(name: str):
        lo, hi = out_bounds[name]
        inv_span = (HIST_BINS / (hi - lo)).to(device)
        lo_d = lo.to(device)
        c = lo.shape[0]
        offsets = torch.arange(c, device=device, dtype=torch.int64) * HIST_BINS

        def hook(_m, _inputs, output):
            y = output.detach().float()
            yf = y.permute(1, 0, 2, 3).reshape(c, -1) if y.ndim == 4 else y.reshape(-1, c).T
            bins = torch.floor((yf - lo_d[:, None]) * inv_span[:, None]).long().clamp(0, HIST_BINS - 1)
            flat = (bins + offsets[:, None]).reshape(-1)
            out_hist[name] += torch.bincount(flat, minlength=c * HIST_BINS).reshape(c, HIST_BINS)

        return hook

    hooks2 = [mod.register_forward_pre_hook(make_hist_pre_hook(name)) for name, mod in cnn_mods.items()]
    hooks2_out = [mods[name].register_forward_hook(make_hist_out_hook(name)) for name in out_stats]
    for start in range(0, n_calib, batch_size):
        chunk = arrs[start : start + batch_size]
        x = torch.from_numpy(np.stack(chunk, axis=0)).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32) / 255.0
        net(x)
    for h in hooks2 + hooks2_out:
        h.remove()

    saved: dict[str, dict] = {}
    for name, rec in state.items():
        n = max(rec["n"], 1)
        entry = {
            "amax": rec["amax"].cpu().float(),
            "min": rec["min"].cpu().float(),
            "max": rec["max"].cpu().float(),
            "H": (rec["H"] / n).float().cpu(),
            "n": rec["n"],
        }
        if name in hist_state:
            entry["hist"] = hist_state[name].cpu()
        saved[name] = entry

    saved_out: dict[str, dict] = {}
    for name, rec in out_stats.items():
        saved_out[name] = {
            "min": rec["min"].cpu().float(),
            "max": rec["max"].cpu().float(),
            "hist": out_hist[name].cpu(),
        }

    torch.save({"n_frames": n_calib, "stats": saved, "out_stats": saved_out}, out_path)
    print(f"Saved calibration stats ({len(saved)} modules, {n_calib} imgs) -> {out_path} in {time.time() - t0:.1f}s")
    return out_path


def load_calibration(path: Path = OUT_DIR / "calib.pt", device: str = "cuda:0") -> tuple[dict[str, dict], dict[str, dict]]:
    if not path.exists():
        calibrate(device=device, out_path=path)
    d = torch.load(path, map_location="cpu", weights_only=False)
    return d["stats"], d["out_stats"]


if __name__ == "__main__":
    calibrate()
