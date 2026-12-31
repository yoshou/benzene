"""Calibration statistics for RTMPose-l (coco-wholebody, 384x288) on 128 disjoint person crops.

Collects per-module:
  - Input amax, min, max, 2048-bin per-channel histograms, and Gram matrix H = X^T X / N
    (regular Conv2d K<=8192 & Linear: [K, K]; depthwise 5x5: [C, 25, 25]; final_layer 7x7: skipped H, uses RTN)
  - Output (pre-SiLU) min, max, and 2048-bin per-channel histograms for every Conv2d

Cached under OUT_DIR/calib.pt.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from benzene.models.rtmdet.calibrate import HIST_BINS, _dw_gram_add, _hist_add
from benzene.models.rtmdet.cspnext import FP32
from benzene.models.vggt.convolution_quantization import channel_amax, gemm_rows

from .evaluate import preload_crops
from .metrics import load_wholebody_gt
from .network import load_rtmpose
from .paths import COCO_IMAGES, COCO_WHOLEBODY_ANN, OUT_DIR


def select_calib_instances(anns: list[dict], n_calib: int = 128) -> list[dict]:
    """Deterministic 128 person crops disjoint from select_eval_instances(500)."""
    valid = [a for a in anns if not a.get("iscrowd", 0) and a.get("num_keypoints", 0) > 0 and a["area"] > 0]
    eval_idx = set(np.linspace(0, len(valid) - 1, 500, dtype=int).tolist())
    pool = [i for i in range(len(valid)) if i not in eval_idx]
    pick = np.linspace(0, len(pool) - 1, n_calib, dtype=int)
    return [valid[pool[int(p)]] for p in pick]


@torch.no_grad()
def calibrate(
    device: str = "cuda:0",
    n_calib: int = 128,
    batch_size: int = 16,
    out_path: Path = OUT_DIR / "calib.pt",
) -> Path:
    t0 = time.time()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img_by_id, anns = load_wholebody_gt(COCO_WHOLEBODY_ANN)
    calib_anns = select_calib_instances(anns, n_calib=n_calib)
    crops, _, _ = preload_crops(calib_anns, img_by_id, COCO_IMAGES)

    net = load_rtmpose(device=device, precision=FP32, fold_bn=True)
    mods = {name: mod for name, mod in net.named_modules() if isinstance(mod, (nn.Conv2d, nn.Linear))}

    state: dict[str, dict] = {}
    out_stats: dict[str, dict] = {}

    def make_p1(name: str, mod: nn.Module):
        is_conv = isinstance(mod, nn.Conv2d)
        is_dw = is_conv and mod.groups == mod.in_channels and mod.groups > 1
        k_dim = (
            mod.in_features
            if isinstance(mod, nn.Linear)
            else mod.in_channels * mod.kernel_size[0] * mod.kernel_size[1]
        )
        skip_H = name.endswith(".attention.fc") or (is_conv and not is_dw and k_dim > 8192)

        def hook(_m, inputs, output):
            x = inputs[0].detach()
            y = output.detach().float()
            am = channel_amax(mod, x).float()
            if is_conv:
                cmin = x.float().amin(dim=(0, 2, 3))
                cmax = x.float().amax(dim=(0, 2, 3))
                ymin = y.amin(dim=(0, 2, 3))
                ymax = y.amax(dim=(0, 2, 3))
            else:
                xf = x.float().reshape(-1, x.shape[-1])
                cmin = xf.amin(dim=0)
                cmax = xf.amax(dim=0)
                yf = y.reshape(-1, y.shape[-1])
                ymin = yf.amin(dim=0)
                ymax = yf.amax(dim=0)

            rec = state.get(name)
            if rec is None:
                rec = {"amax": am.clone(), "min": cmin.clone(), "max": cmax.clone(), "n": 0, "is_dw": is_dw}
                if not skip_H:
                    if is_dw:
                        kk = mod.kernel_size[0] * mod.kernel_size[1]
                        rec["H"] = torch.zeros((mod.in_channels, kk, kk), dtype=torch.float64, device=x.device)
                    else:
                        rec["H"] = torch.zeros((k_dim, k_dim), dtype=torch.float64, device=x.device)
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

    hooks = [mod.register_forward_hook(make_p1(n, mod)) for n, mod in mods.items()]
    for i in range(0, len(crops), batch_size):
        x = torch.from_numpy(np.stack(crops[i : i + batch_size], axis=0)).permute(0, 3, 1, 2).to(device, dtype=torch.float32)
        net(x)
    for h in hooks:
        h.remove()
    print(f"  [rtmpose calib] pass1 done ({len(state)} mods, {len(crops)} crops, {time.time() - t0:.1f}s)", flush=True)

    # Pass 2: 2048-bin input & output histograms for Conv2d layers
    for n, mod in mods.items():
        if isinstance(mod, nn.Conv2d):
            state[n]["hist"] = torch.zeros((state[n]["min"].shape[0], HIST_BINS), dtype=torch.int64, device=device)
            out_stats[n]["hist"] = torch.zeros((out_stats[n]["min"].shape[0], HIST_BINS), dtype=torch.int64, device=device)

    def make_p2(name: str):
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

    hooks = [mod.register_forward_hook(make_p2(n)) for n, mod in mods.items() if isinstance(mod, nn.Conv2d)]
    for i in range(0, len(crops), batch_size):
        x = torch.from_numpy(np.stack(crops[i : i + batch_size], axis=0)).permute(0, 3, 1, 2).to(device, dtype=torch.float32)
        net(x)
    for h in hooks:
        h.remove()

    payload = {"state": {}, "out_stats": {}}
    for n, rec in state.items():
        d = {
            "amax": rec["amax"].cpu(),
            "min": rec["min"].cpu(),
            "max": rec["max"].cpu(),
            "is_dw": rec["is_dw"],
        }
        if "hist" in rec:
            d["hist"] = rec["hist"].cpu()
        if "H" in rec:
            d["H"] = (rec["H"] / max(rec["n"], 1)).float().cpu()
        payload["state"][n] = d
    for n, orec in out_stats.items():
        od = {"min": orec["min"].cpu(), "max": orec["max"].cpu()}
        if "hist" in orec:
            od["hist"] = orec["hist"].cpu()
        payload["out_stats"][n] = od
    torch.save(payload, out_path)
    print(f"  [rtmpose calib] saved {out_path} ({time.time() - t0:.1f}s)", flush=True)
    return out_path


def load_calibration(path: Path = OUT_DIR / "calib.pt", device: str = "cuda:0") -> tuple[dict, dict]:
    if not path.exists():
        calibrate(device=device, out_path=path)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    return payload["state"], payload["out_stats"]


if __name__ == "__main__":
    calibrate()
