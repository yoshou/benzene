"""Accuracy of SAM 2.1 recipes on DAVIS 2017 val (J&F) and their fidelity against the fp32 reference, with the official
video predictor (runner.track).

  python -m benzene.models.sam2.evaluate ref
      # fp32 low-res mask logits of the eval samples (OUT_DIR/ref/<prompt>)
  python -m benzene.models.sam2.evaluate run bf16 fp16 ...
      # recipes -> OUT_DIR/results/<recipe>.json
  python -m benzene.models.sam2.evaluate table

Prompts on the first frame: "mask" (its ground-truth object masks: DAVIS's semi-supervised protocol, as SAM 2's
tools/vos_inference.py runs it) and "box" (the boxes of those masks).
Ground truth (davis2017-evaluation's semi-supervised metrics, per object over the frames but the first and the last):
  J      region similarity: the IoU with the annotation (1 when both are empty)
  F      boundary F-measure: precision / recall of the boundary pixels (seg2bmap) within a disk of ceil(0.008 x the
         image diagonal) pixels of the other's boundary
  J&F    the mean of the per-object means of J and of F
Deviation from the fp32 reference (per object and frame, all frames, at the video resolution):
  iou    the IoU of the output mask with fp32's (1 when both are empty)
  flip   the share of the pixels whose mask value differs from fp32's
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
import warnings

import numpy as np
import torch
from scipy.ndimage import binary_dilation

from .paths import DATA_DIR, OUT_DIR
from .prepare_data import annotation
from .runner import PROMPTS

REF_DIR = OUT_DIR / "ref"
RES_DIR = OUT_DIR / "results"


def eval_files(count: int | None) -> list[str]:
    files = sorted(glob.glob(str(DATA_DIR / "cache/eval/*.pt")))
    return files[:count] if count else files


def disk(radius: float) -> np.ndarray:
    """skimage.morphology.disk(radius)."""
    grid = np.arange(-radius, radius + 1)
    x, y = np.meshgrid(grid, grid)
    return x**2 + y**2 <= radius**2


def boundary_map(seg: np.ndarray) -> np.ndarray:
    """davis2017-evaluation's _seg2bmap at the mask's own size: 1-pixel boundaries, offset by half a pixel towards the
    origin."""
    seg = seg.astype(bool)
    e, s, se = np.zeros_like(seg), np.zeros_like(seg), np.zeros_like(seg)
    e[:, :-1] = seg[:, 1:]
    s[:-1, :] = seg[1:, :]
    se[:-1, :-1] = seg[1:, 1:]
    b = seg ^ e | seg ^ s | seg ^ se
    b[-1, :] = seg[-1, :] ^ e[-1, :]
    b[:, -1] = seg[:, -1] ^ s[:, -1]
    b[-1, -1] = 0
    return b


def region_similarity(gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """db_eval_iou of [frames, H, W] masks: per frame."""
    inters = (gt & pred).sum(axis=(-2, -1))
    union = (gt | pred).sum(axis=(-2, -1))
    with np.errstate(invalid="ignore", divide="ignore"):
        j = inters / union
    j[np.isclose(union, 0)] = 1
    return j


def boundary_measure(pred: np.ndarray, gt: np.ndarray, bound_th: float = 0.008) -> float:
    """f_measure of one frame (cv2.dilate with a disk = binary dilation with zeros outside)."""
    bound_pix = bound_th if bound_th >= 1 else np.ceil(bound_th * np.linalg.norm(pred.shape))
    fg_boundary, gt_boundary = boundary_map(pred), boundary_map(gt)
    footprint = disk(bound_pix)
    fg_dil = binary_dilation(fg_boundary, structure=footprint)
    gt_dil = binary_dilation(gt_boundary, structure=footprint)
    n_fg, n_gt = fg_boundary.sum(), gt_boundary.sum()
    if n_fg == 0 and n_gt > 0:
        precision, recall = 1, 0
    elif n_fg > 0 and n_gt == 0:
        precision, recall = 0, 1
    elif n_fg == 0 and n_gt == 0:
        precision, recall = 1, 1
    else:
        precision = (fg_boundary & gt_dil).sum() / float(n_fg)
        recall = (gt_boundary & fg_dil).sum() / float(n_gt)
    return 0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def statistics(per_frame: np.ndarray) -> tuple[float, float, float]:
    """db_statistics: mean, recall (share > 0.5), decay (first quarter's mean - the last's)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        mean = np.nanmean(per_frame)
        recall = np.nanmean(per_frame > 0.5)
    ids = (np.round(np.linspace(1, len(per_frame), 5) + 1e-10) - 1).astype(np.uint8)
    bins = [per_frame[ids[i]:ids[i + 1] + 1] for i in range(4)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        decay = np.nanmean(bins[0]) - np.nanmean(bins[3])
    return float(mean), float(recall), float(decay)


def ground_truth(s: dict) -> np.ndarray:
    """The annotation of every frame as object ids [frames, H, W] (void, 255, as background: get_all_masks)."""
    gt = np.stack([annotation(s["sequence"], f) for f in s["frames"]])
    gt[gt == 255] = 0
    return gt


def label_map(masks: torch.Tensor, objects: list[int]) -> np.ndarray:
    """vos_inference's put_per_obj_mask per frame: [frames, objects, H, W] bool -> object ids [frames, H, W] (the lower
    ids over the higher)."""
    m = masks.numpy()
    labels = np.zeros(m.shape[:1] + m.shape[2:], np.uint8)
    for i in sorted(range(len(objects)), key=lambda i: objects[i], reverse=True):
        labels[m[:, i]] = objects[i]
    return labels


def davis_metrics(labels: np.ndarray, gt: np.ndarray) -> list[dict]:
    """The semi-supervised evaluation of one sequence: per ground-truth object of the first frame, J and F over frames
    1 .. T - 2 (a missing predicted object counts as empty masks)."""
    gt, labels = gt[1:-1], labels[1:-1]
    rows = []
    for k in range(1, int(gt[0].max()) + 1) if len(gt) else []:
        g, p = gt == k, labels == k
        j = region_similarity(g, p)
        f = np.array([boundary_measure(p[t], g[t]) for t in range(len(g))])
        (jm, jr, jd), (fm, fr, fd) = statistics(j), statistics(f)
        rows.append({"object": k, "J": jm, "J_recall": jr, "J_decay": jd, "F": fm, "F_recall": fr, "F_decay": fd})
    return rows


def deviation(masks: torch.Tensor, ref_masks: torch.Tensor) -> dict:
    """masks against the reference's, both [frames, objects, H, W] bool."""
    inters = (masks & ref_masks).flatten(2).sum(-1).double()
    union = (masks | ref_masks).flatten(2).sum(-1).double()
    iou = torch.where(union > 0, inters / union.clamp_min(1), torch.ones_like(union))
    return {"iou": iou.mean().item(), "flip": (masks ^ ref_masks).double().mean().item()}


def score(predictor, low_res: torch.Tensor, s: dict, ref_low_res: torch.Tensor | None) -> dict:
    """One sequence's row: its DAVIS metrics (per object and their means) and the deviation from the reference."""
    from .runner import video_masks

    masks = video_masks(predictor, low_res, s["height"], s["width"])
    objects = davis_metrics(label_map(masks, s["objects"]), ground_truth(s))
    row = {"sample": s["name"], "frames": len(s["frames"]), "objects": objects,
           "J": float(np.mean([o["J"] for o in objects])), "F": float(np.mean([o["F"] for o in objects]))}
    if ref_low_res is not None:
        row.update(deviation(masks, video_masks(predictor, ref_low_res, s["height"], s["width"])))
    return row


def load_ref(prompt: str, s: dict) -> torch.Tensor:
    return torch.load(REF_DIR / prompt / f"{s['name']}.pt")["low_res"].float()


def command_reference(args) -> None:
    """The fp32 reference outputs (REF_DIR/<prompt>/<sample>.pt; existing ones are kept), then the fp32 row from them
    (RES_DIR/fp32.json)."""
    from .runner import load_predictor, load_sample, track

    predictor = load_predictor(args.device)
    rows = []
    for prompt in PROMPTS:
        (REF_DIR / prompt).mkdir(parents=True, exist_ok=True)
        for i, f in enumerate(eval_files(args.count)):
            s = load_sample(f)
            out = REF_DIR / prompt / f"{s['name']}.pt"
            if args.shard and i % int(args.shard.split("/")[1]) != int(args.shard.split("/")[0]):
                continue
            if out.exists():
                low_res = load_ref(prompt, s)
            else:
                t0 = time.time()
                low_res = track(predictor, s, prompt)
                tmp = out.with_suffix(f".tmp{os.getpid()}")
                torch.save({"low_res": low_res.half(), "objects": s["objects"]}, tmp)
                os.replace(tmp, out)
                print(f"{prompt} {i} {s['name']} {len(s['frames'])} frames {time.time() - t0:.1f}s", flush=True)
            rows.append({"prompt": prompt, **score(predictor, low_res, s, low_res)})
    if args.shard is None:
        summ = summarize(rows)
        summ.update(recipe="fp32")
        RES_DIR.mkdir(parents=True, exist_ok=True)
        (RES_DIR / "fp32.json").write_text(json.dumps({"summary": summ, "rows": rows}, indent=1))
        print(HEADER)
        print(format_row(summ), flush=True)


KEYS = ["J", "F", "iou", "flip"]


def summarize(rows: list[dict]) -> dict:
    out = {"n": len({r["sample"] for r in rows})}
    for prompt in PROMPTS:
        objects = [o for r in rows if r["prompt"] == prompt for o in r["objects"]]
        if not objects:
            continue
        j, f = np.mean([o["J"] for o in objects]), np.mean([o["F"] for o in objects])
        out[f"{prompt}_jf"] = float((j + f) / 2)
        out[f"{prompt}_J"], out[f"{prompt}_F"] = float(j), float(f)
        for k in ("iou", "flip"):
            v = [r[k] for r in rows if r["prompt"] == prompt and k in r]
            out[f"{prompt}_{k}"] = float(np.mean(v)) if v else float("nan")
        out[f"{prompt}_iou_p5"] = float(np.percentile([r["iou"] for r in rows if r["prompt"] == prompt], 5))
    return out


def command_run(args) -> None:
    from .recipes import RECIPES, apply_recipe
    from .runner import load_predictor, load_sample, track

    RES_DIR.mkdir(parents=True, exist_ok=True)
    for recipe in args.recipes:
        spec = RECIPES[recipe]
        predictor = load_predictor(args.device)
        if spec["layers"]:
            apply_recipe(predictor, recipe)
        rows, t0 = [], time.time()
        files = eval_files(args.count)
        for prompt in PROMPTS:
            for i, f in enumerate(files):
                if i % 10 == 0:
                    print(f"[{recipe} {prompt}] {time.strftime('%H:%M:%S')} sample {i}/{len(files)}", flush=True)
                s = load_sample(f)
                low_res = track(predictor, s, prompt, spec["dtype"])
                rows.append({"prompt": prompt, **score(predictor, low_res, s, load_ref(prompt, s))})
        summ = summarize(rows)
        summ.update(recipe=recipe, eval_seconds=time.time() - t0)
        (RES_DIR / f"{recipe}.json").write_text(json.dumps({"summary": summ, "rows": rows}, indent=1))
        print(HEADER)
        print(format_row(summ), flush=True)


HEADER = (f"{'recipe':16s} {'n':>3s} | {'J&F':>6s} {'J':>6s} {'F':>6s} {'iou':>6s} {'p5':>6s} {'flip%':>6s} | "
          f"{'J&F':>6s} {'iou':>6s} {'p5':>6s}   (mask prompt | box prompt)")


def format_row(s: dict) -> str:
    return (f"{s['recipe']:16s} {s['n']:3d} | {s['mask_jf']:6.4f} {s['mask_J']:6.4f} {s['mask_F']:6.4f} "
            f"{s['mask_iou']:6.4f} {s['mask_iou_p5']:6.4f} {100 * s['mask_flip']:6.3f} | {s['box_jf']:6.4f} "
            f"{s['box_iou']:6.4f} {s['box_iou_p5']:6.4f}")


def command_table(args) -> None:
    print(HEADER)
    for f in sorted(RES_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime):
        print(format_row(json.loads(f.read_text())["summary"]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["ref", "run", "table"])
    parser.add_argument("recipes", nargs="*")
    parser.add_argument("--count", type=int, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--shard", default=None, help="k/n: ref only for samples with index %% n == k")
    args = parser.parse_args()
    {"ref": command_reference, "run": command_run, "table": command_table}[args.command](args)
    sys.stdout.flush()
    os._exit(0)  # skip ROCm teardown (it can segfault after all work is saved)


if __name__ == "__main__":
    main()
