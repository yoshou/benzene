"""Build cached streams for the accuracy evaluation of the quantized ABot-Recon.

A sample is a stream of --frames frames of one TUM RGB-D sequence: every STRIDE-th frame that has a depth image and a
motion-capture pose within 20 ms (10 frames per second of the 30 Hz camera), from a random start; the sequences,
starts and lengths of the HorizonStream port's streams (the same seeds). The frames are preprocessed exactly as the
checkout's inference loads them (runner.preprocess: the width resized to 504 by an antialiased bicubic resize of the
float image, then a centre crop to 280 rows; 640 x 480 -> 504 x 378 -> 504 x 280) and stored as that fp32 model
input, with the ground truth (benzene.models.vggt.prepare_data.Tum):
  gt_extri  [S, 3, 4] world-to-camera (OpenCV axes), gt_intri [S, 3, 3] for the preprocessed image size,
  gt_depth  [S, H, W] fp16 metres (0 = no measurement, nearest-resampled to the preprocessed grid).
The sequences are split between calibration and evaluation as in the VGGT port (no sequence in both).

  python -m benzene.models.abot_recon.prepare_data --split calib --count 16
  python -m benzene.models.abot_recon.prepare_data --split eval --count 10
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ..horizonstream.prepare_data import FRAMES, STRIDE
from ..vggt.prepare_data import SPLITS, Tum
from .paths import DATA_DIR
from .runner import HEIGHT, WIDTH, preprocess


def preprocess_frame(path: Path) -> tuple[np.ndarray, tuple[float, float], tuple[int, int]]:
    """runner.preprocess for one image -> (fp32 [3, H, W], (sx, sy) resize factors, (left, top) crop offsets)."""
    with Image.open(path) as img:
        w, h = img.size
        x = preprocess(img).numpy()
    resized_height = max(1, round(h * WIDTH / max(w, 1)))  # preprocess_image's width-locked resize
    top = round((resized_height - HEIGHT) * 0.5) if resized_height > HEIGHT else -((HEIGHT - resized_height) // 2)
    return x, (WIDTH / w, resized_height / h), (0, top)


def build(split: str, count: int, frames: int, seed: int) -> None:
    out_dir = DATA_DIR / "cache" / split
    out_dir.mkdir(parents=True, exist_ok=True)
    scenes = SPLITS[split]["tum"]
    loaded: dict = {}
    for k in range(count):
        scene = scenes[k % len(scenes)]  # round-robin over the sequences
        out = out_dir / f"{k:03d}_{scene.replace('rgbd_dataset_', '')}.pt"
        if out.exists():
            continue
        if scene not in loaded:
            loaded[scene] = Tum(scene)
        tum = loaded[scene]
        rng = np.random.default_rng([seed, k])  # per sample: a larger --count keeps the existing samples
        start = int(rng.integers(0, len(tum.valid) - (frames - 1) * STRIDE))
        fr = [tum.frame(int(tum.valid[start + i * STRIDE]), preprocess_frame) for i in range(frames)]
        rec = {"dataset": "tum", "scene": scene, "frames": [f["name"] for f in fr],
               "images": torch.from_numpy(np.stack([f["img"] for f in fr])),
               "gt_extri": torch.from_numpy(np.stack([f["extri"] for f in fr])),
               "gt_intri": torch.from_numpy(np.stack([f["intri"] for f in fr])),
               "gt_depth": torch.from_numpy(np.stack([f["depth"] for f in fr]))}
        tmp = out.with_suffix(f".tmp{os.getpid()}")
        torch.save(rec, tmp)
        os.replace(tmp, out)
        print(f"{out.name} {tuple(rec['images'].shape)} frames {rec['frames'][0]} .. {rec['frames'][-1]}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=list(SPLITS), required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--frames", type=int, default=FRAMES)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    seed = args.seed if args.seed is not None else {"calib": 1, "eval": 2}[args.split]
    build(args.split, args.count, args.frames, seed)


if __name__ == "__main__":
    main()
