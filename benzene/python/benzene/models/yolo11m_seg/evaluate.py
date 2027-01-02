"""Evaluate YOLO11-m-seg (FP32 / Q-sim) on COCO val2017 Box AP and Mask AP.

Usage:
  python -m benzene.models.yolo11m_seg.evaluate fp32 --limit 500
  python -m benzene.models.yolo11m_seg.evaluate fp32 --limit 500 --verify-fold
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import torch

from benzene.coco import evaluate_coco, load_coco_gt, select_eval_subset

from .metrics import evaluate_coco_masks
from .network import FP16, FP32, decode_yolo11_seg, load_letterbox_rgb_u8, load_yolo11m_seg
from .paths import COCO_ANN, COCO_IMAGES, WEIGHTS


def preload_images(
    images_meta: list[dict], images_dir: Path = COCO_IMAGES
) -> tuple[list[np.ndarray], list[tuple[int, int]], list[float], list[tuple[int, int]]]:
    arrs: list[np.ndarray] = []
    sizes: list[tuple[int, int]] = []
    scales: list[float] = []
    pads: list[tuple[int, int]] = []
    for meta in images_meta:
        arr, sz, sc, pd = load_letterbox_rgb_u8(images_dir / meta["file_name"])
        arrs.append(arr)
        sizes.append(sz)
        scales.append(sc)
        pads.append(pd)
    return arrs, sizes, scales, pads


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    images_meta: list[dict],
    gt_by_img: dict[int, list[dict]],
    cat_ids: list[int],
    images_dir: Path = COCO_IMAGES,
    device: str = "cuda:0",
    batch_size: int = 16,
    preloaded: tuple[list[np.ndarray], list[tuple[int, int]], list[float], list[tuple[int, int]]] | None = None,
    eval_masks: bool = True,
    gt_mask_cache: dict | None = None,
) -> dict[str, dict[str, float] | float]:
    model.eval()
    preds: dict[int, dict] = {}
    t0 = time.time()
    n = len(images_meta)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        chunk = images_meta[start:end]
        if preloaded is not None:
            arrs = preloaded[0][start:end]
            sizes = preloaded[1][start:end]
            scales = preloaded[2][start:end]
            pads = preloaded[3][start:end]
        else:
            arrs, sizes, scales, pads = preload_images(chunk, images_dir)
        x = torch.from_numpy(np.stack(arrs, axis=0)).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32)
        cur_b = x.shape[0]
        if cur_b < batch_size and n >= batch_size:
            x_in = torch.cat([x, x[-1:].expand(batch_size - cur_b, -1, -1, -1)], dim=0)
            out_full = model(x_in)
            out = {k: v[:cur_b] for k, v in out_full.items()}
        else:
            out = model(x)
        decoded = decode_yolo11_seg(
            out["reg_dists"].float().cpu().numpy(),
            out["cls_logits"].float().cpu().numpy(),
            out["mask_coeffs"].float().cpu().numpy(),
            out["protos"].float().cpu().numpy(),
            sizes,
            scales,
            pads,
            decode_masks=False,
        )
        for meta, det in zip(chunk, decoded):
            preds[meta["id"]] = det
    inf_s = time.time() - t0
    t1 = time.time()
    box_m = evaluate_coco([m["id"] for m in images_meta], preds, gt_by_img, cat_ids, remap_label_to_cat=True)
    mask_m = (
        evaluate_coco_masks(
            images_meta, preds, gt_by_img, cat_ids, remap_label_to_cat=True, device=device, gt_mask_cache=gt_mask_cache
        )
        if eval_masks
        else {}
    )
    eval_s = time.time() - t1
    return {"box": box_m, "mask": mask_m, "inf_s": inf_s, "eval_s": eval_s}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("recipes", nargs="*", default=["fp32"])
    parser.add_argument("--limit", type=int, default=500, help="0 for full 5000 COCO val2017")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--no-masks", action="store_true")
    parser.add_argument("--verify-fold", action="store_true")
    args = parser.parse_args()

    images_meta, gt_by_img, cat_ids = load_coco_gt(COCO_ANN)
    subset = select_eval_subset(images_meta, args.limit)
    preloaded = preload_images(subset, COCO_IMAGES) if len(subset) <= 1000 else None

    if args.verify_fold:
        m_un = load_yolo11m_seg(WEIGHTS, device=args.device, precision=FP32, fold_bn=False)
        m_fd = load_yolo11m_seg(WEIGHTS, device=args.device, precision=FP32, fold_bn=True)
        arr = preloaded[0][0] if preloaded else load_letterbox_rgb_u8(COCO_IMAGES / subset[0]["file_name"])[0]
        x = torch.from_numpy(arr[None]).permute(0, 3, 1, 2).to(args.device, dtype=torch.float32)
        with torch.no_grad():
            o1, o2 = m_un(x), m_fd(x)
        diffs = {k: float((o1[k] - o2[k]).abs().max()) for k in o1}
        print("Unfolded vs folded max abs diff:", {k: f"{v:.2e}" for k, v in diffs.items()})

    print(f"\nEvaluating YOLO11-m-seg on {len(subset)} COCO val2017 images ({args.device}):")
    header = (
        f"{'Recipe':28s} | {'BoxAP':>6s} {'B50':>6s} {'B75':>6s} | "
        f"{'MskAP':>6s} {'M50':>6s} {'M75':>6s} | {'Inf':>5s} {'Eval':>5s}"
    )
    print(header)
    print("-" * len(header))

    gt_mask_cache: dict = {}
    for name in args.recipes:
        if name == "fp32":
            model = load_yolo11m_seg(WEIGHTS, device=args.device, precision=FP32, fold_bn=True)
        elif name == "fp16":
            model = load_yolo11m_seg(WEIGHTS, device=args.device, precision=FP16, fold_bn=True)
        else:
            from .recipes import build_recipe

            model = build_recipe(name, device=args.device)
        res = evaluate_model(
            model,
            subset,
            gt_by_img,
            cat_ids,
            device=args.device,
            batch_size=args.batch_size,
            preloaded=preloaded,
            eval_masks=not args.no_masks,
            gt_mask_cache=gt_mask_cache,
        )
        bm = res["box"]
        mm = res["mask"]
        assert isinstance(bm, dict) and isinstance(mm, dict)
        m_ap = mm.get("AP", 0.0) * 100
        m_50 = mm.get("AP50", 0.0) * 100
        m_75 = mm.get("AP75", 0.0) * 100
        print(
            f"{name:28s} | {bm['AP']*100:6.2f} {bm['AP50']*100:6.2f} {bm['AP75']*100:6.2f} | "
            f"{m_ap:6.2f} {m_50:6.2f} {m_75:6.2f} | {res['inf_s']:4.1f}s {res['eval_s']:4.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
