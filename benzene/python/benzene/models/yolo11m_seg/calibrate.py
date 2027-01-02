"""Calibration statistics for YOLO11-m-seg (640x640) on 128 disjoint COCO val2017 images.

Collects per-module:
  - Input amax, min, max, 2048-bin per-channel histograms, and Gram matrix H = X^T X / N
    for every Conv2d (regular, depthwise 3x3) and ConvTranspose2d (proto.upsample as 1x1 K=256)
  - Output (pre-activation / post-add) min, max, and 2048-bin per-channel histograms for:
    - every Conv2d / ConvTranspose2d
    - every Bottleneck (post-residual add)
    - PSABlock attention output, post-attn residual, and post-ffn residual

Cached under OUT_DIR/calib.pt.
"""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from benzene.coco import load_coco_gt

from .network import FP32, Attention, Bottleneck, PSABlock, load_letterbox_rgb_u8, load_yolo11m_seg
from .paths import COCO_ANN, COCO_IMAGES, OUT_DIR

HIST_BINS = 2048


def select_calib_images(images_meta: list[dict], n_calib: int = 128, eval_limit: int = 500) -> list[dict]:
    """Deterministic calibration subset strictly disjoint from select_eval_subset(eval_limit)."""
    eval_idx = set(np.linspace(0, len(images_meta) - 1, eval_limit, dtype=int).tolist())
    pool = [i for i in range(len(images_meta)) if i not in eval_idx]
    pick = np.linspace(0, len(pool) - 1, n_calib, dtype=int)
    return [images_meta[pool[int(p)]] for p in pick]


def _hist_add(hist: torch.Tensor, vals: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor) -> None:
    _, bins = hist.shape
    span = (hi - lo).clamp(min=1e-6)
    idx = torch.floor((vals - lo[:, None]) / span[:, None] * bins).clamp(0, bins - 1).long()
    ones = torch.ones_like(idx, dtype=torch.int64)
    hist.scatter_add_(1, idx, ones)


def _dw_gram_add(H_dw: torch.Tensor, x: torch.Tensor, k: int, pad: int) -> None:
    b, c, _, _ = x.shape
    u = F.unfold(x.float(), kernel_size=k, padding=pad).reshape(b, c, k * k, -1)
    n_sp = u.shape[-1]
    if n_sp > 4096:
        step = max(1, n_sp // 4096)
        u = u[..., ::step]
    u_c = u.permute(1, 2, 0, 3).reshape(c, k * k, -1)
    H_dw.add_(torch.bmm(u_c, u_c.transpose(1, 2)).double())


def _gemm_rows(mod: nn.Conv2d | nn.ConvTranspose2d, x: torch.Tensor, max_rows: int = 16384):
    """Yield [rows, K] float32 input matrices matching the conv/conv_transpose im2col order."""
    xf = x.float()
    if isinstance(mod, nn.ConvTranspose2d) or (mod.kernel_size == (1, 1) and mod.stride == (1, 1) and mod.padding == (0, 0)):
        # [B, C, H, W] -> [B*H*W, C]
        rows = xf.permute(0, 2, 3, 1).reshape(-1, xf.shape[1])
        step = max(1, rows.shape[0] // max_rows)
        if step > 1:
            rows = rows[::step]
        yield rows
        return
    u = F.unfold(xf, kernel_size=mod.kernel_size, dilation=mod.dilation, padding=mod.padding, stride=mod.stride)
    # u: [B, C*Kh*Kw, L] -> [B*L, C*Kh*Kw]
    rows = u.transpose(1, 2).reshape(-1, u.shape[1])
    if rows.shape[0] > max_rows:
        step = max(1, rows.shape[0] // max_rows)
        rows = rows[::step]
    yield rows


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

    net = load_yolo11m_seg(device=device, precision=FP32, fold_bn=True)
    convs: dict[str, nn.Conv2d | nn.ConvTranspose2d] = {}
    for name, mod in net.named_modules():
        if name == "model.23.dfl.conv":
            continue
        if isinstance(mod, (nn.Conv2d, nn.ConvTranspose2d)):
            convs[name] = mod

    extra_mods: dict[str, nn.Module] = {}
    for name, mod in net.named_modules():
        if isinstance(mod, (Bottleneck, Attention, PSABlock)):
            extra_mods[name] = mod

    state: dict[str, dict] = {}
    out_stats: dict[str, dict] = {}

    def _update_out_minmax(key: str, y: torch.Tensor) -> None:
        ymin = y.amin(dim=(0, 2, 3))
        ymax = y.amax(dim=(0, 2, 3))
        orec = out_stats.get(key)
        if orec is None:
            out_stats[key] = {"min": ymin.clone(), "max": ymax.clone()}
        else:
            orec["min"] = torch.minimum(orec["min"], ymin)
            orec["max"] = torch.maximum(orec["max"], ymax)

    def make_p1_conv(name: str, mod: nn.Conv2d | nn.ConvTranspose2d):
        is_dw = isinstance(mod, nn.Conv2d) and mod.groups == mod.in_channels and mod.groups > 1

        def hook(_m, inputs, output):
            x = inputs[0].detach().float()
            y = output.detach().float()
            am = x.abs().amax(dim=(0, 2, 3))
            cmin = x.amin(dim=(0, 2, 3))
            cmax = x.amax(dim=(0, 2, 3))

            rec = state.get(name)
            if rec is None:
                rec = {"amax": am.clone(), "min": cmin.clone(), "max": cmax.clone(), "n": 0, "is_dw": is_dw}
                if is_dw:
                    kk = mod.kernel_size[0] * mod.kernel_size[1]
                    rec["H"] = torch.zeros((mod.in_channels, kk, kk), dtype=torch.float64, device=x.device)
                elif isinstance(mod, nn.ConvTranspose2d):
                    k = mod.in_channels
                    rec["H"] = torch.zeros((k, k), dtype=torch.float64, device=x.device)
                else:
                    k = mod.in_channels * mod.kernel_size[0] * mod.kernel_size[1]
                    rec["H"] = torch.zeros((k, k), dtype=torch.float64, device=x.device)
                state[name] = rec
            else:
                rec["amax"] = torch.maximum(rec["amax"], am)
                rec["min"] = torch.minimum(rec["min"], cmin)
                rec["max"] = torch.maximum(rec["max"], cmax)

            if is_dw:
                _dw_gram_add(rec["H"], x, mod.kernel_size[0], mod.padding[0])
                rec["n"] += x.shape[0] * min(x.shape[2] * x.shape[3], 4096)
            else:
                for rows in _gemm_rows(mod, x, max_rows=16384):
                    rec["H"].add_((rows.T @ rows).double())
                    rec["n"] += rows.shape[0]

            _update_out_minmax(name, y)

        return hook

    def make_p1_extra(name: str):
        def hook(_m, _inputs, output):
            _update_out_minmax(name, output.detach().float())

        return hook

    hooks = [mod.register_forward_hook(make_p1_conv(n, mod)) for n, mod in convs.items()]
    hooks += [mod.register_forward_hook(make_p1_extra(n)) for n, mod in extra_mods.items()]
    for i in range(0, len(arrs), batch_size):
        x = torch.from_numpy(np.stack(arrs[i : i + batch_size], axis=0)).permute(0, 3, 1, 2).to(device, dtype=torch.float32)
        net(x)
    for h in hooks:
        h.remove()
    print(f"  [yolo11m_seg calib] pass1 done ({len(state)} convs, {len(arrs)} imgs, {time.time() - t0:.1f}s)", flush=True)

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
    print(f"  [yolo11m_seg calib] saved {out_path} ({time.time() - t0:.1f}s)", flush=True)
    return out_path


def load_calibration(path: Path = OUT_DIR / "calib.pt", device: str = "cuda:0") -> tuple[dict, dict]:
    if not path.exists():
        calibrate(device=device, out_path=path)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    return payload["state"], payload["out_stats"]


if __name__ == "__main__":
    calibrate()
