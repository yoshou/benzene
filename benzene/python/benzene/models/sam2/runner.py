"""SAM 2.1 inference with the official video predictor (sam2.sam2_video_predictor.SAM2VideoPredictor) with controlled
precision.

The predictor is built as tools/vos_inference.py builds it for DAVIS: no post-processing (apply_postprocessing=False,
as in the SAM 2 evaluation) and non-overlapping output masks. track() gives the predictor its prompts (the evaluation's:
the first frame's objects by their masks, DAVIS's semi-supervised protocol, or by their boxes) and propagates forward
from the earliest prompted frame, under `dtype` autocast (None = fp32; the official evaluation runs in bf16). Outputs
per frame and object: the predictor's low-res mask logits [256, 256] (pred_masks), from which video_masks() makes the
output masks at the video resolution exactly as the predictor does (bilinear, then the non-overlapping constraint, then
> 0).
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from benzene.workspace import DAVIS2017

from .paths import CHECKPOINT, CONFIG

PROMPTS = ("mask", "box")


def load_predictor(device: str = "cuda:0", hydra_overrides: list[str] | None = None):
    import tqdm

    import sam2.sam2_video_predictor
    import sam2.utils.misc
    from sam2.build_sam import build_sam2_video_predictor

    for module in (sam2.sam2_video_predictor, sam2.utils.misc):  # no progress bars (TQDM_* is read at tqdm's import)
        module.tqdm = functools.partial(tqdm.tqdm, disable=True)
    overrides = ["++model.non_overlap_masks=true"] + (hydra_overrides or [])
    return build_sam2_video_predictor(CONFIG, str(CHECKPOINT), device=device, apply_postprocessing=False,
                                      hydra_overrides_extra=overrides)


def load_sample(path: str | Path) -> dict[str, Any]:
    """An indexed sequence (prepare_data) with its frame directory."""
    rec = torch.load(path, map_location="cpu", weights_only=False)
    rec["frames_dir"] = DAVIS2017 / "JPEGImages/480p" / rec["sequence"]
    rec["name"] = Path(path).stem
    return rec


@dataclass
class VideoPrompt:
    """A prompt as the predictor's API takes it, in video pixels: on `frame`, for the sample's object index `obj`, a
    mask [height][width] bool (add_new_mask), or points [n][2] (x, y) with labels (1 positive, 0 negative) and / or a
    box (x0, y0, x1, y1) (add_new_points_or_box)."""

    frame: int
    obj: int
    mask: torch.Tensor | None = None
    points: torch.Tensor | None = None
    labels: torch.Tensor | None = None
    box: torch.Tensor | None = None


def first_frame_prompts(sample: dict, prompt: str) -> list[VideoPrompt]:
    """The evaluation's prompts on frame 0: every object's mask ("mask") or box ("box"; an object without pixels on
    frame 0 gets its empty mask, as the semi-supervised protocol has it)."""
    prompts = []
    for i, mask in enumerate(sample["first_masks"]):
        if prompt == "box" and (sample["boxes"][i].any() or mask.any()):
            prompts.append(VideoPrompt(0, i, box=sample["boxes"][i]))
        else:
            prompts.append(VideoPrompt(0, i, mask=mask))
    return prompts


@torch.inference_mode()
def track(predictor, sample: dict, prompt: str | list[VideoPrompt], dtype: torch.dtype | None = None) -> torch.Tensor:
    """The low-res mask logits [frames, objects, 256, 256] fp32 (CPU) of the sequence's objects from the earliest
    prompted frame on; prompt: first_frame_prompts' name, or the prompts in the order the predictor receives them (one
    per frame and object)."""
    prompts = first_frame_prompts(sample, prompt) if isinstance(prompt, str) else prompt
    device = predictor.device
    with torch.autocast(device.type, dtype=dtype or torch.float32, enabled=dtype is not None):
        state = predictor.init_state(str(sample["frames_dir"]), async_loading_frames=False)
        for p in prompts:
            obj_id = sample["objects"][p.obj]
            if p.mask is not None:
                predictor.add_new_mask(state, p.frame, obj_id, p.mask)
            else:
                predictor.add_new_points_or_box(state, p.frame, obj_id, points=p.points, labels=p.labels, box=p.box)
        logits = []
        for t, _, _ in predictor.propagate_in_video(state):
            per_object = []
            for obj_idx in range(len(sample["objects"])):
                outputs = state["output_dict_per_obj"][obj_idx]
                out = outputs["cond_frame_outputs"].get(t) or outputs["non_cond_frame_outputs"][t]
                per_object.append(out["pred_masks"][0, 0].float())
            logits.append(torch.stack(per_object).cpu())
    return torch.stack(logits)


def video_masks(predictor, low_res: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """The predictor's output masks [frames, objects, height, width] bool of low-res logits [frames, objects, 256,
    256]: bilinear to the video size, the non-overlapping constraint across the objects, > 0."""
    out = []
    for frame in low_res:
        m = torch.nn.functional.interpolate(frame[:, None].to(predictor.device), size=(height, width), mode="bilinear",
                                            align_corners=False)
        out.append((predictor._apply_non_overlapping_constraints(m) > 0)[:, 0].cpu())
    return torch.stack(out)
