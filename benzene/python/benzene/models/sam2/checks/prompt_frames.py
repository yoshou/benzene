"""SAM 2.1 on the board against the official predictor with prompts on several frames: the host's bookkeeping beyond
the evaluation's first-frame prompts (an object's conditioning frames, the propagation from the earliest prompted frame
with objects whose only prompt is still ahead, clicks with their multimask output). Per DAVIS 2017 val sequence a fixed
scenario from its annotations, in the order the predictor receives it:
  object 0        its mask on frame 0, a click on its center on the middle frame (a second conditioning frame)
  object 1        a click on its center on frame 3 (tracked on frames 0 .. 2 from that conditioning frame alone)
  object 2        its box on frame 6
  the others      their masks on frame 0
(the center: the object's pixel farthest from its boundary; an object without pixels on its frame keeps its frame-0
mask). The reference is the predictor in fp32 with the same prompts, both scored as evaluate.py scores a recipe. Its
memory attention gets its memories as fp32 (memories_as_fp32): it stores them in bf16 and relies on torch.cat with the
fp32 object pointers to promote them, so on frames before an object's first prompt, with no pointer yet, its fp32
cross-attention would get bf16 and reject it (autocast's cast hides that in the official bf16 runs).

  python -m benzene.models.sam2.checks.prompt_frames --samples 0 10 16
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt

from benzene.command_line import Indices

from ..evaluate import eval_files, score
from ..prepare_data import annotation
from ..recipes import DEVICE_RECIPE
from ..runner import VideoPrompt, load_predictor, load_sample, track
from .end_to_end import push_model, run_device


def memories_as_fp32(predictor) -> None:
    """The predictor's memory attention with its memories as fp32 (the values the pointers' promotion gives)."""
    forward = predictor.memory_attention.forward

    def fp32_memories(curr, memory, curr_pos=None, memory_pos=None, num_obj_ptr_tokens=0):
        return forward(curr, memory.float(), curr_pos, memory_pos, num_obj_ptr_tokens)

    predictor.memory_attention.forward = fp32_memories


def center_click(mask: np.ndarray) -> torch.Tensor:
    """[1][2]: the (x, y) of the mask's pixel farthest from its boundary (the first of equals)."""
    distance = distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    y, x = np.unravel_index(np.argmax(distance), distance.shape)
    return torch.tensor([[float(x), float(y)]])


def box_of(mask: np.ndarray) -> torch.Tensor:
    ys, xs = np.nonzero(mask)
    return torch.tensor([xs.min(), ys.min(), xs.max(), ys.max()], dtype=torch.float32)


def scenario(sample: dict) -> list[VideoPrompt]:
    frames = sample["frames"]

    def mask_on(frame: int, i: int) -> np.ndarray:
        return annotation(sample["sequence"], frames[frame]) == sample["objects"][i]

    middle = len(frames) // 2
    prompts = []
    for i, first in enumerate(sample["first_masks"]):
        if i == 1 and mask_on(3, 1).any():
            prompts.append(VideoPrompt(3, 1, points=center_click(mask_on(3, 1)), labels=torch.tensor([1])))
        elif i == 2 and mask_on(6, 2).any():
            prompts.append(VideoPrompt(6, 2, box=box_of(mask_on(6, 2))))
        else:
            prompts.append(VideoPrompt(0, i, mask=first))
        if i == 0 and mask_on(middle, 0).any():
            prompts.append(VideoPrompt(middle, 0, points=center_click(mask_on(middle, 0)), labels=torch.tensor([1])))
    return prompts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("recipe", nargs="?", default=DEVICE_RECIPE)
    parser.add_argument("--samples", nargs="+", action=Indices, default=[0, 10, 16])
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    model = push_model(args.recipe)
    predictor = load_predictor(args.device)
    memories_as_fp32(predictor)
    files = eval_files(None)
    for i in args.samples:
        s = load_sample(files[i])
        prompts = scenario(s)
        reference = track(predictor, s, prompts)
        with tempfile.TemporaryDirectory() as td:
            dev, log = run_device(model, files[i], prompts, Path(td), 0)
        print(log)
        if dev["start"] != 0 or reference.shape != dev["low_res"].shape:
            sys.exit(f"{s['name']}: device frames {dev['start']} + {dev['frames']}, reference {tuple(reference.shape)}")
        row = score(predictor, dev["low_res"], s, reference)
        ref_row = score(predictor, reference, s, None)
        kinds = ", ".join(f"object {p.obj} frame {p.frame} " + ("mask" if p.mask is not None else
                                                              "box" if p.box is not None else "click")
                          for p in prompts)
        print(f"{s['name']} ({kinds}): device J {row['J']:.4f} F {row['F']:.4f} (fp32 {ref_row['J']:.4f} "
              f"{ref_row['F']:.4f}); vs fp32 masks IoU {row['iou']:.4f}, flipped {100 * row['flip']:.3f}%", flush=True)
    sys.stdout.flush()
    os._exit(0)  # skip ROCm teardown (it can segfault after all work is saved)


if __name__ == "__main__":
    main()
