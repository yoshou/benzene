"""Index the DAVIS 2017 sequences for the accuracy evaluation of the quantized SAM 2.1 and for its calibration.

A sample is one DAVIS 2017 TrainVal 480p sequence (benzene.workspace.DAVIS2017), whose frames and ground truth stay in
the dataset (the predictor reads the JPEGs itself; the evaluation reads the annotation PNGs):
  sequence, frames     the sequence name and its frame names in order
  height, width        the video size
  objects              the object ids of the first frame's annotation, 1 .. its largest id (DAVIS's semi-supervised
                       protocol: the objects to track)
  first_masks          [objects, height, width] bool: the first frame's object masks (the "mask" prompt)
  boxes                [objects, 4] float32: x_min, y_min, x_max, y_max of each first-frame mask's pixels (the "box"
                       prompt; an object without pixels gets no box)
Splits: eval = DAVIS 2017 val (30 sequences), calib = DAVIS 2017 train (60 sequences).

  python -m benzene.models.sam2.prepare_data --split eval
  python -m benzene.models.sam2.prepare_data --split calib
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import torch
from PIL import Image

from benzene.workspace import DAVIS2017

from .paths import DATA_DIR

SPLITS = {"eval": "val", "calib": "train"}  # DAVIS 2017 ImageSets


def sequences(split: str) -> list[str]:
    return (DAVIS2017 / "ImageSets/2017" / f"{SPLITS[split]}.txt").read_text().split()


def annotation(sequence: str, frame: str) -> np.ndarray:
    """A frame's annotation as object ids [height, width] uint8 (the palette PNG's indices)."""
    return np.array(Image.open(DAVIS2017 / "Annotations/480p" / sequence / f"{frame}.png"))


def index(sequence: str) -> dict:
    frames = sorted(p.stem for p in (DAVIS2017 / "JPEGImages/480p" / sequence).glob("*.jpg"))
    first = annotation(sequence, frames[0])
    objects = list(range(1, int(first.max()) + 1))
    masks = np.stack([first == k for k in objects])
    boxes = np.zeros((len(objects), 4), np.float32)
    for i, mask in enumerate(masks):
        ys, xs = np.nonzero(mask)
        if len(xs):
            boxes[i] = (xs.min(), ys.min(), xs.max(), ys.max())
    return {"sequence": sequence, "frames": frames, "height": first.shape[0], "width": first.shape[1],
            "objects": objects, "first_masks": torch.from_numpy(masks), "boxes": torch.from_numpy(boxes)}


def build(split: str) -> None:
    out_dir = DATA_DIR / "cache" / split
    out_dir.mkdir(parents=True, exist_ok=True)
    for k, sequence in enumerate(sequences(split)):
        out = out_dir / f"{k:03d}_{sequence}.pt"
        if out.exists():
            continue
        rec = index(sequence)
        tmp = out.with_suffix(f".tmp{os.getpid()}")
        torch.save(rec, tmp)
        os.replace(tmp, out)
        print(f"{out.name}: {len(rec['frames'])} frames {rec['width']}x{rec['height']}, objects {rec['objects']}",
              flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=list(SPLITS), required=True)
    args = parser.parse_args()
    build(args.split)


if __name__ == "__main__":
    main()
