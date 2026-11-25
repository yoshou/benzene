"""Device input bundles for SAM 2.1 (benzene sam2): a DAVIS sequence's frames and its prompts (runner.track's: the
evaluation's first-frame prompts, or a list of runner.VideoPrompt), in the model's coordinates as the predictor makes
them (network.resize_frame, network.model_mask, network.model_points).

Files:
  meta.txt     "frames objects"
  frames.u8    [frames][1024][1024][3] RGB, PIL's resize of each frame (load_video_frames)
  prompts.txt  per prompt "frame object mask" (its mask the next of masks.u8) or "frame object points n x y label ..."
               (model coordinates; a box: its corners labelled 2 and 3 first), in the order the predictor receives them,
               one per frame and object
  masks.u8     [mask prompts][1024][1024] 0 / 1

  python -m benzene.models.sam2.prepare_bundle <sample.pt> <out_dir> [--prompt mask|box] [--frames n]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from . import network
from .runner import PROMPTS, VideoPrompt, first_frame_prompts, load_sample


def model_prompt(prompt: VideoPrompt, width: int, height: int) -> network.Prompt:
    """A prompt in the model's coordinates as the predictor converts it: add_new_mask's mask resized to 1024 x 1024;
    add_new_points_or_box's box corners (labels 2, 3), then its points, scaled to the model's image size."""
    if prompt.mask is not None:
        return network.Prompt(mask=network.model_mask(prompt.mask))
    points, labels = [], []
    if prompt.box is not None:
        points.append(prompt.box.float().reshape(2, 2))
        labels.append(torch.tensor([2, 3]))
    if prompt.points is not None:
        points.append(prompt.points.float().reshape(-1, 2))
        labels.append(prompt.labels.int().reshape(-1))
    return network.Prompt(points=network.model_points(torch.cat(points), width, height), labels=torch.cat(labels))


def write_bundle(sample_path: str | Path, out: Path, prompt: str | list[VideoPrompt] = "mask",
                 frames: int | None = None) -> dict:
    sample = load_sample(sample_path)
    paths = sorted(sample["frames_dir"].glob("*.jpg"))[:frames]
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "frames.u8", "wb") as f:
        for path in paths:
            f.write(network.resize_frame(path).tobytes())

    lines, masks = [], []
    for video_prompt in first_frame_prompts(sample, prompt) if isinstance(prompt, str) else prompt:
        p = model_prompt(video_prompt, sample["width"], sample["height"])
        if p.mask is not None:
            lines.append(f"{video_prompt.frame} {video_prompt.obj} mask")
            masks.append(p.mask.numpy().astype(np.uint8))
        else:
            values = " ".join(f"{float(x):.9g} {float(y):.9g} {int(label)}"
                              for (x, y), label in zip(p.points.tolist(), p.labels.tolist()))
            lines.append(f"{video_prompt.frame} {video_prompt.obj} points {len(p.labels)} {values}")
    (out / "prompts.txt").write_text("\n".join(lines) + "\n")
    with open(out / "masks.u8", "wb") as f:
        for mask in masks:
            f.write(mask.tobytes())
    (out / "meta.txt").write_text(f"{len(paths)} {len(sample['objects'])}\n")
    return {"sample": sample, "frames": len(paths), "objects": len(sample["objects"])}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("sample")
    parser.add_argument("out")
    parser.add_argument("--prompt", choices=PROMPTS, default="mask")
    parser.add_argument("--frames", type=int, default=None)
    args = parser.parse_args()
    meta = write_bundle(args.sample, Path(args.out), args.prompt, args.frames)
    print(f"{args.out}: {meta['frames']} frames, {meta['objects']} objects")


if __name__ == "__main__":
    main()
