"""Calibration statistics for RTMDet-m (coco-person, 640x640) on 128 disjoint COCO val2017 images.

Collects per-module:
  - Input amax, min, max, 2048-bin per-channel histograms, and Gram matrix H = X^T X / N
    (regular Conv2d: [K, K]; depthwise 5x5 Conv2d: per-channel [C, 25, 25])
  - Pre-SiLU (Conv2d output) min, max, and 2048-bin per-channel histograms for every ConvBNAct
  - Post-add (CSPNeXtBlock output) and post-ChannelAttention output histograms for exact integer fusion

Cached under OUT_DIR/calib.pt.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from benzene.models.rtdetrv2.metrics import load_coco_gt
from benzene.models.vggt.convolution_quantization import channel_amax, gemm_rows

from .cspnext import CSPNeXtBlock, ChannelAttention
from .network import FP32, load_letterbox_rgb_u8, load_rtmdet
from .paths import COCO_ANN, COCO_IMAGES, OUT_DIR

HIST_BINS = 2048


def select_calib_images(images_meta: list[dict], n_calib: int = 128) -> list[dict]:
    """Deterministic 128 images disjoint from select_eval_subset(500)."""
    eval_idx = set(np.linspace(0, len(images_meta) - 1, 500, dtype=int).tolist())
    pool = [i for i in range(len(images_meta)) if i not in eval_idx]
    pick = np.linspace(0, len(pool) - 1, n_calib, dtype=int)
    return [images_meta[pool[int(p)]] for p in pick]


def _hist_add(hist: torch.Tensor, vals: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor) -> None:
    """Accumulate per-channel 1D histograms for [C, N] float tensor vals into [C, BINS] int64 hist."""
    c, bins = hist.shape
    span = (hi - lo).clamp(min=1e-6)
    idx = torch.floor((vals - lo[:, None]) / span[:, None] * bins).clamp(0, bins - 1).long()
    ones = torch.ones_like(idx, dtype=torch.int64)
    hist.scatter_add_(1, idx, ones)


def _dw_gram_add(H_dw: torch.Tensor, x: torch.Tensor, k: int, pad: int) -> None:
    """Accumulate per-channel [C, k*k, k*k] Gram matrix for depthwise Conv2d."""
    b, c, h, w = x.shape
    # Unfold per channel: [B, C, k*k, H*W]
    u = F.unfold(x.float(), kernel_size=k, padding=pad).reshape(b, c, k * k, -1)
    # Subsample spatial locations if huge so pass1 stays fast
    n_sp = u.shape[-1]
    if n_sp > 4096:
        step = max(1, n_sp // 4096)
        u = u[..., ::step]
    # [C, k*k, B*S] @ [C, B*S, k*k] -> [C, k*k, k*k]
    u_c = u.permute(1, 2, 0, 3).reshape(c, k * k, -1)
    H_dw.add_(torch.bmm(u_c, u_c.transpose(1, 2)).double())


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
    arrs = [load_letterbox_rgb_u8(COCO_IMAGES / m["file_name"])[0] for m in calib_meta]

    net = load_rtmdet(device=device, precision=FP32, fold_bn=True, rgb_input=True)
    convs = {name: mod for name, mod in net.named_modules() if isinstance(mod, nn.Conv2d)}
    extra_mods = {
        name: mod
        for name, mod in net.named_modules()
        if isinstance(mod, (CSPNeXtBlock, ChannelAttention))
    }

    state: dict[str, dict] = {}
    out_stats: dict[str, dict] = {}

    def make_p1_conv(name: str, mod: nn.Conv2d):
        is_dw = mod.groups == mod.in_channels and mod.groups > 1
        skip_H = name.endswith(".attention.fc")

        def hook(_m, inputs, output):
            x = inputs[0].detach()
            y = output.detach().float()
            am = channel_amax(mod, x).float()
            cmin = x.float().amin(dim=(0, 2, 3))
            cmax = x.float().amax(dim=(0, 2, 3))
            ymin = y.amin(dim=(0, 2, 3))
            ymax = y.amax(dim=(0, 2, 3))

            rec = state.get(name)
            if rec is None:
                rec = {"amax": am.clone(), "min": cmin.clone(), "max": cmax.clone(), "n": 0, "is_dw": is_dw}
                if not skip_H:
                    if is_dw:
                        kk = mod.kernel_size[0] * mod.kernel_size[1]
                        rec["H"] = torch.zeros((mod.in_channels, kk, kk), dtype=torch.float64, device=x.device)
                    else:
                        k = mod.in_channels * mod.kernel_size[0] * mod.kernel_size[1]
                        rec["H"] = torch.zeros((k, k), dtype=torch.float64, device=x.device)
                state[name] = rec
            else:
                rec["amax"] = torch.maximum(rec["amax"], am)
                rec["min"] = torch.minimum(rec["min"], cmin)
                rec["max"] = torch.maximum(rec["max"], cmax)

            if not skip_H:
                if is_dw:
                    _dw_gram_add(rec["H"], x, mod.kernel_size[0], mod.padding[0])
                    rec["n"] += x.shape[0] * min(x.shape[2] * x.shape[3], 4096)
                else:
                    for rows in gemm_rows(mod, x, max_rows=16384):
                        rec["H"].add_((rows.T @ rows).double())
                        rec["n"] += rows.shape[0]

            orec = out_stats.get(name)
            if orec is None:
                out_stats[name] = {"min": ymin.clone(), "max": ymax.clone()}
            else:
                orec["min"] = torch.minimum(orec["min"], ymin)
                orec["max"] = torch.maximum(orec["max"], ymax)

        return hook

    def make_p1_extra(name: str):
        def hook(_m, _inputs, output):
            y = output.detach().float()
            ymin = y.amin(dim=(0, 2, 3))
            ymax = y.amax(dim=(0, 2, 3))
            orec = out_stats.get(name)
            if orec is None:
                out_stats[name] = {"min": ymin.clone(), "max": ymax.clone()}
            else:
                orec["min"] = torch.minimum(orec["min"], ymin)
                orec["max"] = torch.maximum(orec["max"], ymax)

        return hook

    hooks = [mod.register_forward_hook(make_p1_conv(n, mod)) for n, mod in convs.items()]
    hooks += [mod.register_forward_hook(make_p1_extra(n)) for n, mod in extra_mods.items()]
    for i in range(0, len(arrs), batch_size):
        x = torch.from_numpy(np.stack(arrs[i : i + batch_size], axis=0)).permute(0, 3, 1, 2).to(device, dtype=torch.float32)
        net(x)
    for h in hooks:
        h.remove()
    print(f"  [rtmdet calib] pass1 done ({len(state)} convs, {len(arrs)} imgs, {time.time() - t0:.1f}s)", flush=True)

    # Pass 2: 2048-bin input & output histograms
    for rec in state.values():
        rec["hist"] = torch.zeros((rec["min"].shape[0], HIST_BINS), dtype=torch.int64, device=device)
    for orec in out_stats.values():
        orec["hist"] = torch.zeros((orec["min"].shape[0], HIST_BINS), dtype=torch.int64, device=device)

    def make_p2_conv(name: str):
        rec = state[name]
        orec = out_stats[name]
        lo_i, hi_i = rec["min"].clamp(max=0.0), rec["max"].clamp(min=0.0)
        lo_o, hi_o = orec["min"].clamp(max=0.0), orec["max"].clamp(min=0.0)

        def hook(_m, inputs, output):
            x = inputs[0].detach().float()
            _hist_add(rec["hist"], x.permute(1, 0, 2, 3).reshape(x.shape[1], -1), lo_i, hi_i)
            y = output.detach().float()
            _hist_add(orec["hist"], y.permute(1, 0, 2, 3).reshape(y.shape[1], -1), lo_o, hi_o)

        return hook

    def make_p2_extra(name: str):
        orec = out_stats[name]
        lo_o, hi_o = orec["min"].clamp(max=0.0), orec["max"].clamp(min=0.0)

        def hook(_m, _inputs, output):
            y = output.detach().float()
            _hist_add(orec["hist"], y.permute(1, 0, 2, 3).reshape(y.shape[1], -1), lo_o, hi_o)

        return hook

    hooks = [mod.register_forward_hook(make_p2_conv(n)) for n, mod in convs.items()]
    hooks += [mod.register_forward_hook(make_p2_extra(n)) for n, mod in extra_mods.items()]
    for i in range(0, len(arrs), batch_size):
        x = torch.from_numpy(np.stack(arrs[i : i + batch_size], axis=0)).permute(0, 3, 1, 2).to(device, dtype=torch.float32)
        net(x)
    for h in hooks:
        h.remove()

    payload = {"state": {}, "out_stats": {}}
    for n, rec in state.items():
        d = {
            "amax": rec["amax"].cpu(),
            "min": rec["min"].cpu(),
            "max": rec["max"].cpu(),
            "hist": rec["hist"].cpu(),
            "is_dw": rec["is_dw"],
        }
        if "H" in rec:
            d["H"] = (rec["H"] / max(rec["n"], 1)).float().cpu()
        payload["state"][n] = d
    for n, orec in out_stats.items():
        payload["out_stats"][n] = {
            "min": orec["min"].cpu(),
            "max": orec["max"].cpu(),
            "hist": orec["hist"].cpu(),
        }
    torch.save(payload, out_path)
    print(f"  [rtmdet calib] saved {out_path} ({time.time() - t0:.1f}s)", flush=True)
    return out_path


def load_calibration(path: Path = OUT_DIR / "calib.pt", device: str = "cuda:0") -> tuple[dict, dict]:
    if not path.exists():
        calibrate(device=device, out_path=path)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    return payload["state"], payload["out_stats"]


if __name__ == "__main__":
    calibrate()
