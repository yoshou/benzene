"""Calibration statistics for HorizonStream's W8A8 layers (the VGGT port's collect_hessians): per Linear the Hessian
X^T X / n of its input and the per-input-channel |x| maximum, over the frames of the calibration streams.

The model runs on --device as runner.predict streams it, the aggregator under fp16 autocast and the heads in fp32; the
statistics accumulate in fp32 on --hessian-device and go to OUT_DIR/hessians/<module>.pt.

  python -m benzene.models.horizonstream.calibrate --group tf      # DINOv2, frame, global and KDA blocks
  python -m benzene.models.horizonstream.calibrate --group heads   # camera head
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import torch

from ..vggt.calibrate import collect_hessians
from .paths import DATA_DIR, OUT_DIR
from .recipes import CAM, KDA_LOW_RANK, TF
from .runner import load_model, load_sample, predict

GROUPS = {"all": TF + [KDA_LOW_RANK, CAM], "tf": TF + [KDA_LOW_RANK], "heads": [CAM]}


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
        predict(model, load_sample(f, args.device)["x"], agg=torch.float16, head=None)

    collect_hessians(load_model(args.device), GROUPS[args.group], calibration_files(args.count), run,
                     args.hessian_device, OUT_DIR, args.group)
    sys.stdout.flush()
    os._exit(0)  # skip ROCm teardown (it can segfault after all work is saved)


if __name__ == "__main__":
    main()
