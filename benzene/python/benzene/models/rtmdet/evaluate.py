"""Evaluate RTMDet-m (coco-person) quantization recipes on COCO val2017 person detection.

Usage:
  python -m benzene.models.rtmdet.evaluate fp32 --limit 500
  python -m benzene.models.rtmdet.evaluate fp32 --limit 0     # full 5000 val2017
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from benzene.models.rtdetrv2.evaluate import select_eval_subset
from benzene.models.rtdetrv2.metrics import evaluate_coco, load_coco_gt

from .network import decode_rtmdet, load_letterbox_rgb_u8, load_rtmdet
from .paths import COCO_ANN, COCO_IMAGES, WEIGHTS


def preload_images(
    images_meta: list[dict], images_dir: Path = COCO_IMAGES
) -> tuple[list[np.ndarray], list[tuple[int, int]], list[float]]:
    arrs: list[np.ndarray] = []
    sizes: list[tuple[int, int]] = []
    scales: list[float] = []
    for meta in images_meta:
        arr, sz, sc = load_letterbox_rgb_u8(images_dir / meta["file_name"])
        arrs.append(arr)
        sizes.append(sz)
        scales.append(sc)
    return arrs, sizes, scales


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    images_meta: list[dict],
    gt_by_img: dict[int, list[dict]],
    images_dir: Path = COCO_IMAGES,
    device: str = "cuda:0",
    batch_size: int = 16,
    preloaded: tuple[list[np.ndarray], list[tuple[int, int]], list[float]] | None = None,
) -> dict[str, float]:
    model.eval()
    preds: dict[int, dict[str, np.ndarray]] = {}
    t0 = time.time()
    n = len(images_meta)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        chunk = images_meta[start:end]
        if preloaded is not None:
            arrs = preloaded[0][start:end]
            sizes = preloaded[1][start:end]
            scales = preloaded[2][start:end]
        else:
            arrs, sizes, scales = preload_images(chunk, images_dir)
        x = torch.from_numpy(np.stack(arrs, axis=0)).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32)
        out = model(x)
        decoded = decode_rtmdet(
            out["cls_logits"].float().cpu().numpy(),
            out["reg_dists"].float().cpu().numpy(),
            sizes,
            scales,
        )
        for meta, det in zip(chunk, decoded):
            preds[meta["id"]] = det
    inf_s = time.time() - t0
    t1 = time.time()
    metrics = evaluate_coco([m["id"] for m in images_meta], preds, gt_by_img, [1], remap_label_to_cat=True)
    metrics["inf_s"] = inf_s
    metrics["eval_s"] = time.time() - t1
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("recipes", nargs="*", default=["fp32"])
    parser.add_argument("--limit", type=int, default=500, help="0 for full 5000 COCO val2017")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--verify-fold", action="store_true")
    args = parser.parse_args()

    images_meta, gt_by_img, _ = load_coco_gt(COCO_ANN)
    subset = select_eval_subset(images_meta, args.limit)
    preloaded = preload_images(subset, COCO_IMAGES) if len(subset) <= 1000 else None

    if args.verify_fold:
        m_bgr = load_rtmdet(WEIGHTS, device=args.device, fold_bn=False, rgb_input=False)
        m_rgb = load_rtmdet(WEIGHTS, device=args.device, fold_bn=True, rgb_input=True)
        arr = preloaded[0][0] if preloaded else load_letterbox_rgb_u8(COCO_IMAGES / subset[0]["file_name"])[0]
        x_rgb = torch.from_numpy(arr[None]).permute(0, 3, 1, 2).to(args.device, dtype=torch.float32)
        x_bgr = x_rgb[:, [2, 1, 0], :, :].contiguous()
        with torch.no_grad():
            o1, o2 = m_bgr(x_bgr), m_rgb(x_rgb)
        print(
            f"BGR-unfolded vs RGB-folded diff: cls={float((o1['cls_logits'] - o2['cls_logits']).abs().max()):.2e}  "
            f"reg={float((o1['reg_dists'] - o2['reg_dists']).abs().max()):.2e}"
        )

    header = (
        f"{'Recipe':30s} | {'AP':>6s} {'AP50':>6s} {'AP75':>6s} | "
        f"{'APs':>6s} {'APm':>6s} {'APl':>6s} | {'Inf':>5s} {'Eval':>5s}"
    )
    print(f"\nEvaluating RTMDet-m person AP on {len(subset)} COCO val2017 images ({args.device}):")
    print(header)
    print("-" * len(header))

    from .recipes import TABLE_RECIPES, build_recipe

    recipes = list(TABLE_RECIPES) if args.recipes == ["table"] else args.recipes
    for name in recipes:
        model = build_recipe(name, device=args.device)
        m = evaluate_model(model, subset, gt_by_img, device=args.device, batch_size=args.batch_size, preloaded=preloaded)
        print(
            f"{name:30s} | {m['AP']*100:6.2f} {m['AP50']*100:6.2f} {m['AP75']*100:6.2f} | "
            f"{m['APs']*100:6.2f} {m['APm']*100:6.2f} {m['APl']*100:6.2f} | "
            f"{m['inf_s']:4.1f}s {m['eval_s']:4.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
