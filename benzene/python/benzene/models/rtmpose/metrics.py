"""Exact COCO-WholeBody OKS AP evaluator in pure NumPy (matches xtcocotools COCOeval)."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .paths import COCO_WHOLEBODY_ANN

OKS_THRS = np.linspace(0.50, 0.95, 10, dtype=np.float64)
REC_THRS = np.linspace(0.00, 1.00, 101, dtype=np.float64)
MAX_DETS = 20

# Official 133 COCO-WholeBody OKS sigmas (17 body + 6 foot + 68 face + 21 lefthand + 21 righthand)
WHOLEBODY_SIGMAS = np.array(
    [
        0.026, 0.025, 0.025, 0.035, 0.035, 0.079, 0.079, 0.072, 0.072, 0.062,
        0.062, 0.107, 0.107, 0.087, 0.087, 0.089, 0.089,
        0.068, 0.066, 0.066, 0.092, 0.094, 0.094,
        0.042, 0.043, 0.044, 0.043, 0.040, 0.035, 0.031, 0.025, 0.020, 0.023,
        0.029, 0.032, 0.037, 0.038, 0.043, 0.041, 0.045, 0.013, 0.012, 0.011,
        0.011, 0.012, 0.012, 0.011, 0.011, 0.013, 0.015, 0.009, 0.007, 0.007,
        0.007, 0.012, 0.009, 0.008, 0.016, 0.010, 0.017, 0.011, 0.009, 0.011,
        0.009, 0.007, 0.013, 0.008, 0.011, 0.012, 0.010, 0.034, 0.008, 0.008,
        0.009, 0.008, 0.008, 0.007, 0.010, 0.008, 0.009, 0.009, 0.009, 0.007,
        0.007, 0.008, 0.011, 0.008, 0.008, 0.008, 0.010, 0.008,
        0.029, 0.022, 0.035, 0.037, 0.047, 0.026, 0.025, 0.024, 0.035, 0.018,
        0.024, 0.022, 0.026, 0.017, 0.021, 0.021, 0.032, 0.020, 0.019, 0.022, 0.031,
        0.029, 0.022, 0.035, 0.037, 0.047, 0.026, 0.025, 0.024, 0.035, 0.018,
        0.024, 0.022, 0.026, 0.017, 0.021, 0.021, 0.032, 0.020, 0.019, 0.022, 0.031,
    ],
    dtype=np.float64,
)

PARTS = (
    ("body", slice(0, 17), "body"),
    ("foot", slice(17, 23), "foot"),
    ("face", slice(23, 91), "face"),
    ("hand", slice(91, 133), "hand"),
    ("whole", slice(0, 133), "whole"),
)


def load_wholebody_gt(ann_path: Path = COCO_WHOLEBODY_ANN) -> tuple[dict[int, dict], list[dict]]:
    """Load COCO-WholeBody val annotations. Returns (img_by_id, sorted list of non-crowd person instances)."""
    with open(ann_path, "r") as f:
        data = json.load(f)
    img_by_id = {im["id"]: im for im in data["images"]}
    anns = sorted(data["annotations"], key=lambda a: (a["image_id"], a["id"]))
    return img_by_id, anns


def _gt_kpts_133(ann: dict) -> np.ndarray:
    """Assemble [133, 3] GT keypoints from COCO-WholeBody annotation."""
    parts = [
        ann.get("keypoints", [0] * 51),
        ann.get("foot_kpts", [0] * 18),
        ann.get("face_kpts", [0] * 204),
        ann.get("lefthand_kpts", [0] * 63),
        ann.get("righthand_kpts", [0] * 63),
    ]
    return np.concatenate([np.asarray(p, dtype=np.float64) for p in parts]).reshape(133, 3)


def _gt_part_area(ann: dict, part: str) -> float:
    if part in ("body", "foot", "whole"):
        return float(ann["area"])
    if part == "face":
        bx = ann.get("face_box", [0, 0, 0, 0])
        return float(bx[2] * bx[3]) if ann.get("face_valid", False) else 0.0
    if part == "lefthand":
        bx = ann.get("lefthand_box", [0, 0, 0, 0])
        return float(bx[2] * bx[3]) if ann.get("lefthand_valid", False) else 0.0
    if part == "righthand":
        bx = ann.get("righthand_box", [0, 0, 0, 0])
        return float(bx[2] * bx[3]) if ann.get("righthand_valid", False) else 0.0
    raise ValueError(part)


def _compute_oks(dt_xy: np.ndarray, gt_xyv: np.ndarray, gt_areas: np.ndarray, gt_bboxes: np.ndarray, sigmas: np.ndarray) -> np.ndarray:
    """Compute [M_dt, N_gt] OKS matrix matching xtcocotools."""
    m, n = len(dt_xy), len(gt_xyv)
    if m == 0 or n == 0:
        return np.zeros((m, n), dtype=np.float64)
    vars_ = (sigmas * 2.0) ** 2
    out = np.zeros((m, n), dtype=np.float64)
    for j in range(n):
        g = gt_xyv[j]
        xg, yg, vg = g[:, 0], g[:, 1], g[:, 2]
        k1 = int(np.count_nonzero(vg > 0))
        bb = gt_bboxes[j]
        x0, x1 = bb[0] - bb[2], bb[0] + bb[2] * 2.0
        y0, y1 = bb[1] - bb[3], bb[1] + bb[3] * 2.0
        area = max(float(gt_areas[j]), 1e-12)
        for i in range(m):
            xd, yd = dt_xy[i, :, 0], dt_xy[i, :, 1]
            if k1 > 0:
                dx = xd - xg
                dy = yd - yg
            else:
                z = np.zeros_like(xd)
                dx = np.maximum(z, x0 - xd) + np.maximum(z, xd - x1)
                dy = np.maximum(z, y0 - yd) + np.maximum(z, yd - y1)
            e = (dx * dx + dy * dy) / vars_ / (area + np.spacing(1.0)) / 2.0
            if k1 > 0:
                e = e[vg > 0]
            out[i, j] = float(np.sum(np.exp(-e)) / e.shape[0])
    return out


def _eval_part(
    image_ids: list[int],
    dts_by_img: dict[int, list[tuple[np.ndarray, float]]],
    gts_by_img: dict[int, list[tuple[np.ndarray, float, np.ndarray, bool]]],
    sigmas: np.ndarray,
) -> float:
    """Compute COCO OKS AP@[.50:.05:.95] for one keypoint group (all areas)."""
    n_t = len(OKS_THRS)
    dt_scores_all: list[np.ndarray] = []
    dt_matches_all: list[np.ndarray] = []
    dt_ignore_all: list[np.ndarray] = []
    total_gt = 0

    for img_id in image_ids:
        gts = gts_by_img.get(img_id, [])
        dts = dts_by_img.get(img_id, [])
        if not gts and not dts:
            continue
        gts_sorted = sorted(gts, key=lambda x: int(x[3]))  # non-ignore first
        gt_ignore = np.array([g[3] for g in gts_sorted], dtype=bool)
        total_gt += int((~gt_ignore).sum())
        if not dts:
            continue
        dts_sorted = sorted(dts, key=lambda x: -x[1])[:MAX_DETS]
        d_scores = np.array([d[1] for d in dts_sorted], dtype=np.float64)
        n_d = len(dts_sorted)
        dt_m = np.zeros((n_t, n_d), dtype=np.int64)
        dt_ig = np.zeros((n_t, n_d), dtype=bool)
        if gts_sorted:
            dt_xy = np.stack([d[0] for d in dts_sorted], axis=0)
            gt_xyv = np.stack([g[0] for g in gts_sorted], axis=0)
            gt_areas = np.array([g[1] for g in gts_sorted], dtype=np.float64)
            gt_bboxes = np.stack([g[2] for g in gts_sorted], axis=0)
            oks = _compute_oks(dt_xy, gt_xyv, gt_areas, gt_bboxes, sigmas)
            n_g = len(gts_sorted)
            for t_idx, thr in enumerate(OKS_THRS):
                gt_m = np.zeros(n_g, dtype=np.int64)
                for d_idx in range(n_d):
                    best_iou = min(thr, 1.0 - 1e-10)
                    best_g = -1
                    for g_idx in range(n_g):
                        if gt_m[g_idx] > 0:
                            continue
                        if best_g > -1 and not gt_ignore[best_g] and gt_ignore[g_idx]:
                            break
                        if oks[d_idx, g_idx] < best_iou:
                            continue
                        best_iou = oks[d_idx, g_idx]
                        best_g = g_idx
                    if best_g == -1:
                        continue
                    dt_ig[t_idx, d_idx] = gt_ignore[best_g]
                    dt_m[t_idx, d_idx] = best_g + 1
                    gt_m[best_g] = d_idx + 1
        dt_scores_all.append(d_scores)
        dt_matches_all.append(dt_m)
        dt_ignore_all.append(dt_ig)

    if total_gt == 0 or not dt_scores_all:
        return 0.0
    scores_cat = np.concatenate(dt_scores_all)
    order = np.argsort(-scores_cat, kind="mergesort")
    dtm = np.concatenate(dt_matches_all, axis=1)[:, order]
    dtig = np.concatenate(dt_ignore_all, axis=1)[:, order]
    tps = (dtm > 0) & (~dtig)
    fps = (dtm == 0) & (~dtig)
    tp_sum = np.cumsum(tps, axis=1, dtype=np.float64)
    fp_sum = np.cumsum(fps, axis=1, dtype=np.float64)

    ap_per_t = np.zeros(n_t, dtype=np.float64)
    for t_idx in range(n_t):
        tp = tp_sum[t_idx]
        fp = fp_sum[t_idx]
        nd = len(tp)
        if nd == 0:
            continue
        rc = tp / total_gt
        pr = tp / (fp + tp + np.spacing(1.0))
        pr_env = np.maximum.accumulate(pr[::-1])[::-1]
        inds = np.searchsorted(rc, REC_THRS, side="left")
        q = np.zeros(len(REC_THRS), dtype=np.float64)
        valid = inds < nd
        q[valid] = pr_env[inds[valid]]
        ap_per_t[t_idx] = float(np.mean(q))
    return float(np.mean(ap_per_t))


def evaluate_wholebody(
    eval_anns: list[dict],
    predictions: list[dict[str, np.ndarray]],
) -> dict[str, float]:
    """Compute COCO-WholeBody AP for body (17), foot (6), face (68), hand (avg L/R 21), and whole (133)."""
    image_ids = sorted({a["image_id"] for a in eval_anns})
    gt_kpts_all = [_gt_kpts_133(a) for a in eval_anns]

    part_specs = (
        ("body", slice(0, 17)),
        ("foot", slice(17, 23)),
        ("face", slice(23, 91)),
        ("lefthand", slice(91, 112)),
        ("righthand", slice(112, 133)),
        ("whole", slice(0, 133)),
    )
    results: dict[str, float] = {}
    for name, sl in part_specs:
        dts_by_img: dict[int, list[tuple[np.ndarray, float]]] = defaultdict(list)
        gts_by_img: dict[int, list[tuple[np.ndarray, float, np.ndarray, bool]]] = defaultdict(list)
        for ann, gk, pred in zip(eval_anns, gt_kpts_all, predictions):
            img_id = ann["image_id"]
            g = gk[sl]
            area = float(ann["area"])
            bb = np.asarray(ann["bbox"], dtype=np.float64)
            ig = bool(ann.get("iscrowd", 0)) or (np.count_nonzero(g[:, 2] > 0) == 0) or (area <= 0.0)
            gts_by_img[img_id].append((g, area, bb, ig))
            k_xy = np.asarray(pred["keypoints"][sl], dtype=np.float64)
            inst_sc = float(pred["bbox_score"] * np.mean(pred["scores"]))
            dts_by_img[img_id].append((k_xy, inst_sc))
        results[name] = _eval_part(image_ids, dts_by_img, gts_by_img, WHOLEBODY_SIGMAS[sl])
    results["hand"] = 0.5 * (results["lefthand"] + results["righthand"])
    return results
