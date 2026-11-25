"""Build cached streams for the accuracy evaluation of the quantized HorizonStream.

A sample is a stream of --frames frames of one TUM RGB-D sequence: every STRIDE-th frame that has a depth image and a
motion-capture pose within 20 ms (10 frames per second of the 30 Hz camera), from a random start. The frames are
preprocessed exactly as the checkout's inference loads them (load_images_for_eval with the inference config: the long
edge resized to 518, LANCZOS when shrinking, then a centre crop to multiples of the 14-pixel patch; 640 x 480 ->
518 x 378) and stored as the exact uint8 values (the loader's tensor is the image / 255, up to float rounding), with
the ground truth (benzene.models.vggt.prepare_data.Tum):
  gt_extri  [S, 3, 4] world-to-camera (OpenCV axes), gt_intri [S, 3, 3] for the preprocessed image size,
  gt_depth  [S, H, W] fp16 metres (0 = no measurement, nearest-resampled to the preprocessed grid).
The default length, 52 frames, is the first chunk and two chunks of 21 (runner.chunk_schedule). The sequences are
split between calibration and evaluation as in the VGGT port (no sequence in both).

  python -m benzene.models.horizonstream.prepare_data --split calib --count 16
  python -m benzene.models.horizonstream.prepare_data --split eval --count 10
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from ..vggt.prepare_data import SPLITS, Tum
from .paths import DATA_DIR

SIZE = 518  # the inference config's data.size (long edge)
PATCH = 14
STRIDE = 3
FRAMES = 52


def preprocess(path: Path) -> tuple[np.ndarray, tuple[float, float], tuple[int, int]]:
    """load_images_for_eval (size 518, crop) for one image -> (uint8 [3, H, W], (sx, sy) resize factors, (left, top)
    crop offsets)."""
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    w, h = img.size
    longest = max(w, h)
    interpolation = Image.Resampling.LANCZOS if longest > SIZE else Image.Resampling.BICUBIC
    img = img.resize(tuple(int(round(x * SIZE / longest)) for x in img.size), interpolation)
    nw, nh = img.size
    cx, cy = nw // 2, nh // 2
    half_w, half_h = (2 * cx) // PATCH * (PATCH // 2), (2 * cy) // PATCH * (PATCH // 2)
    if nw == nh:  # square images: the checkout's 4:3 crop on the patch grid
        half_h = max(int(3 * half_w / 4) // (PATCH // 2) * (PATCH // 2), PATCH // 2)
    left, top = cx - half_w, cy - half_h
    a = np.asarray(img.crop((left, top, cx + half_w, cy + half_h)), dtype=np.uint8).transpose(2, 0, 1)
    return np.ascontiguousarray(a), (nw / w, nh / h), (left, top)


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
        fr = [tum.frame(int(tum.valid[start + i * STRIDE]), preprocess) for i in range(frames)]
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
