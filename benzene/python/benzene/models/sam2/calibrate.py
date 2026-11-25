"""Calibration statistics for SAM 2.1's W8A8 recipes: per Linear the Hessian H = X^T X / n of its input rows and the
per-input-channel |x| maximum (SmoothQuant), over the official predictor tracking the first frames of DAVIS 2017 train
sequences from their first frame's masks (prepare_data calib split).

The predictor runs on --device under fp16 autocast (the device recipe's floor); the statistics accumulate in fp32 on
--hessian-device and go to OUT_DIR/hessians/<module>.pt.

  python -m benzene.models.sam2.calibrate --frames 8
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import sys
import time

import torch

from .paths import DATA_DIR, OUT_DIR
from .recipes import CALIBRATED
from .runner import load_predictor, load_sample, track


def calibration_files(count: int | None = None) -> list[str]:
    files = sorted(glob.glob(str(DATA_DIR / "cache/calib/*.pt")))
    return files[:count] if count else files


def load_hessian(name: str, device) -> dict:
    return torch.load(OUT_DIR / "hessians" / f"{name}.pt", map_location=device)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=None, help="calibration sequences (default all)")
    parser.add_argument("--frames", type=int, default=8, help="frames tracked per sequence")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--hessian-device", default="cuda:1")
    args = parser.parse_args()

    predictor = load_predictor(args.device)
    pattern = re.compile("|".join(CALIBRATED))
    accumulated: dict[str, dict] = {}

    def hook(name):
        def collect(module, inputs, output):
            a = accumulated[name]
            x = inputs[0].detach().reshape(-1, module.in_features).float().to(args.hessian_device)
            a["H"].addmm_(x.T, x)
            a["n"] += x.shape[0]
            a["amax"] = torch.maximum(a["amax"], x.abs().amax(0))
        return collect

    for name, module in predictor.named_modules():
        if isinstance(module, torch.nn.Linear) and pattern.search(name):
            k = module.in_features
            accumulated[name] = {"H": torch.zeros(k, k, device=args.hessian_device), "n": 0,
                                 "amax": torch.zeros(k, device=args.hessian_device)}
            module.register_forward_hook(hook(name))
    print(f"{len(accumulated)} layers", flush=True)

    files = calibration_files(args.count)
    t0 = time.time()
    for i, f in enumerate(files):
        s = load_sample(f)
        frames = s["frames"][: args.frames]
        frames_dir = s["frames_dir"]
        # the first frames only: a sample whose frame directory holds just those (the predictor loads a directory)
        clipped = OUT_DIR / "calibration_frames" / s["name"]
        clipped.mkdir(parents=True, exist_ok=True)
        for frame in frames:
            target = clipped / f"{frame}.jpg"
            if not target.exists():
                target.symlink_to(frames_dir / f"{frame}.jpg")
        track(predictor, {**s, "frames_dir": clipped}, "mask", torch.float16)
        print(f"  {time.strftime('%H:%M:%S')} {i + 1}/{len(files)} sequences {time.time() - t0:.0f}s", flush=True)

    out = OUT_DIR / "hessians"
    out.mkdir(parents=True, exist_ok=True)
    for name, a in accumulated.items():
        torch.save({"H": (a["H"] / a["n"]).cpu(), "n": a["n"], "amax": a["amax"].cpu()}, out / f"{name}.pt")
    print(f"saved {len(accumulated)} to {out} ({time.time() - t0:.0f}s)", flush=True)
    sys.stdout.flush()
    os._exit(0)  # skip ROCm teardown (it can segfault after all work is saved)


if __name__ == "__main__":
    main()
