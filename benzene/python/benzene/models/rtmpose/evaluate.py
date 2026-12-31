"""Evaluate RTMPose-l (coco-wholebody, 384x288) on COCO-WholeBody val2017 GT boxes.

Usage:
  python -m benzene.models.rtmpose.evaluate fp32 --limit 500
  python -m benzene.models.rtmpose.evaluate fp32 --limit 500 --flip
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .metrics import evaluate_wholebody, load_wholebody_gt
from .network import FLIP_INDICES, bbox_xywh_to_cs, crop_topdown_rgb_u8, decode_simcc, load_rtmpose
from .paths import COCO_IMAGES, COCO_WHOLEBODY_ANN, WEIGHTS


def select_eval_instances(anns: list[dict], limit: int = 500) -> list[dict]:
    """Select valid non-crowd person annotations with keypoints for deterministic evaluation."""
    valid = [a for a in anns if not a.get("iscrowd", 0) and a.get("num_keypoints", 0) > 0 and a["area"] > 0]
    if not limit or limit >= len(valid):
        return valid
    idx = np.linspace(0, len(valid) - 1, limit, dtype=int)
    return [valid[int(i)] for i in idx]


def preload_crops(
    eval_anns: list[dict], img_by_id: dict[int, dict], images_dir: Path = COCO_IMAGES
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    img_cache: dict[int, np.ndarray] = {}
    crops: list[np.ndarray] = []
    centers: list[np.ndarray] = []
    scales: list[np.ndarray] = []
    for ann in eval_anns:
        img_id = ann["image_id"]
        rgb = img_cache.get(img_id)
        if rgb is None:
            with Image.open(images_dir / img_by_id[img_id]["file_name"]) as im:
                rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
            img_cache[img_id] = rgb
        c, s = bbox_xywh_to_cs(tuple(ann["bbox"]))
        crops.append(crop_topdown_rgb_u8(rgb, c, s))
        centers.append(c)
        scales.append(s)
    return crops, np.stack(centers, axis=0), np.stack(scales, axis=0)


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    eval_anns: list[dict],
    preloaded: tuple[list[np.ndarray], np.ndarray, np.ndarray],
    device: str = "cuda:0",
    batch_size: int = 32,
    flip_test: bool = False,
) -> dict[str, float]:
    model.eval()
    crops, centers, scales = preloaded
    n = len(crops)
    all_sx: list[np.ndarray] = []
    all_sy: list[np.ndarray] = []
    flip_idx = torch.tensor(FLIP_INDICES, dtype=torch.long, device=device)
    t0 = time.time()
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        x = torch.from_numpy(np.stack(crops[start:end], axis=0)).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32)
        sx, sy = model(x)
        if flip_test:
            sx_f, sy_f = model(torch.flip(x, dims=[3]))
            sx_f = torch.flip(sx_f[:, flip_idx, :], dims=[2])
            sy_f = sy_f[:, flip_idx, :]
            sx = 0.5 * (sx + sx_f)
            sy = 0.5 * (sy + sy_f)
        all_sx.append(sx.float().cpu().numpy())
        all_sy.append(sy.float().cpu().numpy())
    inf_s = time.time() - t0
    simcc_x = np.concatenate(all_sx, axis=0)
    simcc_y = np.concatenate(all_sy, axis=0)
    kpts, scores = decode_simcc(simcc_x, simcc_y, centers, scales)
    preds = [{"keypoints": kpts[i], "scores": scores[i], "bbox_score": 1.0} for i in range(n)]
    t1 = time.time()
    metrics = evaluate_wholebody(eval_anns, preds)
    metrics["inf_s"] = inf_s
    metrics["eval_s"] = time.time() - t1
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("recipes", nargs="*", default=["fp32"])
    parser.add_argument("--limit", type=int, default=500, help="0 for all valid COCO-WholeBody val instances")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--flip", action="store_true", help="Enable horizontal flip TTA")
    parser.add_argument("--verify-fold", action="store_true")
    args = parser.parse_args()

    img_by_id, anns = load_wholebody_gt(COCO_WHOLEBODY_ANN)
    eval_anns = select_eval_instances(anns, limit=args.limit)
    preloaded = preload_crops(eval_anns, img_by_id, COCO_IMAGES)

    if args.verify_fold:
        m_raw = load_rtmpose(WEIGHTS, device=args.device, fold_bn=False)
        m_fld = load_rtmpose(WEIGHTS, device=args.device, fold_bn=True)
        x = torch.from_numpy(preloaded[0][0][None]).permute(0, 3, 1, 2).to(args.device, dtype=torch.float32)
        with torch.no_grad():
            o1, o2 = m_raw(x), m_fld(x)
        print(
            f"BN fold diff: sx={float((o1[0] - o2[0]).abs().max()):.2e}  "
            f"sy={float((o1[1] - o2[1]).abs().max()):.2e}"
        )

    header = f"{'Recipe':30s} | {'Whole':>6s} {'Body':>6s} {'Foot':>6s} {'Face':>6s} {'Hand':>6s} | {'Inf':>5s} {'Eval':>5s}"
    print(f"\nEvaluating RTMPose-l WholeBody AP on {len(eval_anns)} GT person crops (flip={args.flip}, {args.device}):")
    print(header)
    print("-" * len(header))

    from .recipes import TABLE_RECIPES, build_recipe

    recipes = list(TABLE_RECIPES) if args.recipes == ["table"] else args.recipes
    for name in recipes:
        model = build_recipe(name, device=args.device)
        m = evaluate_model(model, eval_anns, preloaded, device=args.device, batch_size=args.batch_size, flip_test=args.flip)
        print(
            f"{name:30s} | {m['whole']*100:6.2f} {m['body']*100:6.2f} {m['foot']*100:6.2f} "
            f"{m['face']*100:6.2f} {m['hand']*100:6.2f} | {m['inf_s']:4.1f}s {m['eval_s']:4.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
