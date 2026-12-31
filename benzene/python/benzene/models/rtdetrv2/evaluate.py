"""Evaluate RT-DETRv2-R50 quantization recipes on COCO val2017.

Usage:
  python -m benzene.models.rtdetrv2.evaluate fp32 --limit 500
  python -m benzene.models.rtdetrv2.evaluate table --limit 500
  python -m benzene.models.rtdetrv2.evaluate fp32 --limit 0   # full 5000 val2017
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .metrics import evaluate_coco, load_coco_gt
from .network import load_rtdetrv2, postprocess
from .paths import COCO_ANN, COCO_IMAGES, OUT_DIR, WEIGHTS


def load_resized_rgb_u8(image_path: Path, size: int = 640) -> tuple[np.ndarray, tuple[int, int]]:
    """Load RGB image, return (writable resized [H, W, 3] uint8, (orig_w, orig_h))."""
    with Image.open(image_path) as im:
        rgb = im.convert("RGB")
        orig_w, orig_h = rgb.size
        resized = rgb.resize((size, size), Image.BILINEAR)
        arr = np.array(resized, dtype=np.uint8, copy=True)
    return arr, (orig_w, orig_h)


def preload_images(
    images_meta: list[dict], images_dir: Path = COCO_IMAGES, size: int = 640
) -> tuple[list[np.ndarray], list[tuple[int, int]]]:
    arrs: list[np.ndarray] = []
    sizes: list[tuple[int, int]] = []
    for meta in images_meta:
        arr, sz = load_resized_rgb_u8(images_dir / meta["file_name"], size=size)
        arrs.append(arr)
        sizes.append(sz)
    return arrs, sizes


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    images_meta: list[dict],
    gt_by_img: dict[int, list[dict]],
    cat_ids: list[int],
    images_dir: Path = COCO_IMAGES,
    device: str = "cuda:0",
    batch_size: int = 16,
    preloaded: tuple[list[np.ndarray], list[tuple[int, int]]] | None = None,
) -> tuple[dict[str, float], dict[int, dict[str, np.ndarray]]]:
    model.eval()
    preds: dict[int, dict[str, np.ndarray]] = {}
    t0 = time.time()
    n = len(images_meta)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        chunk = images_meta[start:end]
        if preloaded is not None:
            arrs = preloaded[0][start:end]
            orig_sizes = [[ow, oh] for ow, oh in preloaded[1][start:end]]
        else:
            arrs = []
            orig_sizes = []
            for meta in chunk:
                arr, (ow, oh) = load_resized_rgb_u8(images_dir / meta["file_name"])
                arrs.append(arr)
                orig_sizes.append([ow, oh])
        x = torch.from_numpy(np.stack(arrs, axis=0)).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32) / 255.0
        sizes_t = torch.tensor(orig_sizes, dtype=torch.float32, device=device)
        out = model(x)
        res = postprocess(out["pred_logits"].float(), out["pred_boxes"].float(), sizes_t)
        for meta, r in zip(chunk, res):
            preds[meta["id"]] = {
                "boxes": r["boxes"].cpu().numpy(),
                "scores": r["scores"].cpu().numpy(),
                "labels": r["labels"].cpu().numpy(),
            }
    inf_s = time.time() - t0
    t1 = time.time()
    image_ids = [m["id"] for m in images_meta]
    metrics = evaluate_coco(image_ids, preds, gt_by_img, cat_ids, remap_label_to_cat=True)
    metrics["inf_s"] = inf_s
    metrics["eval_s"] = time.time() - t1
    return metrics, preds


def select_eval_subset(images_meta: list[dict], limit: int | None) -> list[dict]:
    """Deterministic evenly-spaced subset of COCO val2017 (or full 5000 if limit is None/0)."""
    if not limit or limit >= len(images_meta):
        return images_meta
    idx = np.linspace(0, len(images_meta) - 1, limit, dtype=int)
    return [images_meta[int(i)] for i in idx]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("recipes", nargs="*", default=["fp32"])
    parser.add_argument("--limit", type=int, default=500, help="0 for full 5000 COCO val2017")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--verify-deploy", action="store_true")
    args = parser.parse_args()

    images_meta, gt_by_img, cat_ids = load_coco_gt(COCO_ANN)
    subset = select_eval_subset(images_meta, args.limit)

    from .recipes import TABLE_RECIPES, build_recipe

    recipes = list(TABLE_RECIPES) if args.recipes == ["table"] else args.recipes
    preloaded = preload_images(subset, COCO_IMAGES) if len(subset) <= 1000 and len(recipes) > 1 else None

    if args.verify_deploy:
        m_raw = load_rtdetrv2(WEIGHTS, device=args.device, deploy=False)
        m_dep = load_rtdetrv2(WEIGHTS, device=args.device, deploy=True)
        arr, _ = load_resized_rgb_u8(COCO_IMAGES / subset[0]["file_name"])
        x = torch.from_numpy(arr[None]).permute(0, 3, 1, 2).to(args.device, dtype=torch.float32) / 255.0
        with torch.no_grad():
            o1, o2 = m_raw(x), m_dep(x)
        print(
            f"Deploy diff: logits max={float((o1['pred_logits'] - o2['pred_logits']).abs().max()):.2e}  "
            f"boxes max={float((o1['pred_boxes'] - o2['pred_boxes']).abs().max()):.2e}"
        )

    header = (
        f"{'Recipe':30s} | {'AP':>6s} {'AP50':>6s} {'AP75':>6s} | "
        f"{'APs':>6s} {'APm':>6s} {'APl':>6s} | {'Inf':>5s} {'Eval':>5s}"
    )
    print(f"\nEvaluating on {len(subset)} COCO val2017 images ({args.device}):")
    print(header)
    print("-" * len(header))

    for name in recipes:
        model = build_recipe(name, device=args.device)
        m, _ = evaluate_model(
            model,
            subset,
            gt_by_img,
            cat_ids,
            device=args.device,
            batch_size=args.batch_size,
            preloaded=preloaded,
        )
        print(
            f"{name:30s} | {m['AP']*100:6.2f} {m['AP50']*100:6.2f} {m['AP75']*100:6.2f} | "
            f"{m['APs']*100:6.2f} {m['APm']*100:6.2f} {m['APl']*100:6.2f} | "
            f"{m['inf_s']:4.1f}s {m['eval_s']:4.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
