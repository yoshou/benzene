"""Calibration statistics for ABot-Recon's W8A8 layers (the VGGT port's collect_hessians): per Linear the Hessian
X^T X / n of its input and the per-input-channel |x| maximum, over the frames of the calibration streams.

The model runs on --device as runner.predict streams it, the trunk under fp16 autocast and the heads in fp32; the
statistics accumulate in fp32 on --hessian-device and go to OUT_DIR/hessians/<module>.pt.

  python -m benzene.models.abot_recon.calibrate --group trunk   # DINOv2 and decoder blocks
  python -m benzene.models.abot_recon.calibrate --group heads   # point, confidence and camera decoders
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import torch

from ..vggt.calibrate import collect_hessians
from .paths import DATA_DIR, OUT_DIR
from .recipes import HEADS, TRUNK
from .runner import load_model, load_sample, predict

GROUPS = {"all": TRUNK + [HEADS], "trunk": TRUNK, "heads": [HEADS]}


def calibration_files(count: int | None = None) -> list[str]:
    files = sorted(glob.glob(str(DATA_DIR / "cache/calib/*.pt")))
    return files[:count] if count else files


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", choices=list(GROUPS), required=True)
    parser.add_argument("--count", type=int, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--hessian-device", default="cuda:1")
    args = parser.parse_args()

    def run(model, f):
        predict(model, load_sample(f, args.device)["x"], trunk=torch.float16, head=None)

    collect_hessians(load_model(args.device), GROUPS[args.group], calibration_files(args.count), run,
                     args.hessian_device, OUT_DIR, args.group)
    sys.stdout.flush()
    os._exit(0)  # skip ROCm teardown (it can segfault after all work is saved)


if __name__ == "__main__":
    main()
