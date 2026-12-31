"""Shared COCO dataset metadata, subset selection, and exact pure-NumPy bbox AP evaluator."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

MSCOCO_CATEGORY_IDS: tuple[int, ...] = (
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
    11, 13, 14, 15, 16, 17, 18, 19, 20, 21,
    22, 23, 24, 25, 27, 28, 31, 32, 33, 34,
    35, 36, 37, 38, 39, 40, 41, 42, 43, 44,
    46, 47, 48, 49, 50, 51, 52, 53, 54, 55,
    56, 57, 58, 59, 60, 61, 62, 63, 64, 65,
    67, 70, 72, 73, 74, 75, 76, 77, 78, 79,
    80, 81, 82, 84, 85, 86, 87, 88, 89, 90,
)
MSCOCO_LABEL_TO_CAT: dict[int, int] = {i: cid for i, cid in enumerate(MSCOCO_CATEGORY_IDS)}
MSCOCO_CAT_TO_LABEL: dict[int, int] = {cid: i for i, cid in enumerate(MSCOCO_CATEGORY_IDS)}

IOU_THRS = np.linspace(0.50, 0.95, 10, dtype=np.float64)
REC_THRS = np.linspace(0.00, 1.00, 101, dtype=np.float64)
AREA_RANGES = (
    ("all", 0.0, 1e10),
    ("small", 0.0, 32.0**2),
    ("medium", 32.0**2, 96.0**2),
    ("large", 96.0**2, 1e10),
)
MAX_DETS = 100


def load_coco_gt(ann_path: Path) -> tuple[list[dict], dict[int, list[dict]], list[int]]:
    """Load COCO image metadata and per-image GT annotations."""
    with open(ann_path, "r") as f:
        data = json.load(f)
    images = sorted(data["images"], key=lambda x: x["id"])
    gt_by_img: dict[int, list[dict]] = defaultdict(list)
    for ann in data["annotations"]:
        gt_by_img[ann["image_id"]].append(ann)
    cat_ids = sorted(c["id"] for c in data["categories"])
    return images, gt_by_img, cat_ids


def select_eval_subset(images_meta: list[dict], limit: int | None) -> list[dict]:
    """Deterministic evenly-spaced subset of COCO val2017 (or full set if limit is None/0)."""
    if not limit or limit >= len(images_meta):
        return images_meta
    idx = np.linspace(0, len(images_meta) - 1, limit, dtype=int)
    return [images_meta[int(i)] for i in idx]


def _box_iou_xywh(dt: np.ndarray, gt: np.ndarray, iscrowd: np.ndarray) -> np.ndarray:
    if len(dt) == 0 or len(gt) == 0:
        return np.zeros((len(dt), len(gt)), dtype=np.float64)
    dx1, dy1, dw, dh = dt[:, 0:1], dt[:, 1:2], dt[:, 2:3], dt[:, 3:4]
    gx1, gy1, gw, gh = gt[None, :, 0], gt[None, :, 1], gt[None, :, 2], gt[None, :, 3]
    dx2, dy2 = dx1 + dw, dy1 + dh
    gx2, gy2 = gx1 + gw, gy1 + gh

    iw = np.maximum(0.0, np.minimum(dx2, gx2) - np.maximum(dx1, gx1))
    ih = np.maximum(0.0, np.minimum(dy2, gy2) - np.maximum(dy1, gy1))
    inter = iw * ih
    area_d = np.maximum(0.0, dw) * np.maximum(0.0, dh)
    area_g = np.maximum(0.0, gw) * np.maximum(0.0, gh)
    union = np.where(iscrowd[None, :], area_d, area_d + area_g - inter)
    return np.where(union > 0.0, inter / np.maximum(union, 1e-12), 0.0)


def evaluate_coco(
    image_ids: list[int],
    predictions: dict[int, dict[str, np.ndarray]],
    gt_by_img: dict[int, list[dict]],
    cat_ids: list[int],
    remap_label_to_cat: bool = True,
) -> dict[str, float]:
    """Compute official COCO AP, AP50, AP75, APs, APm, APl over `image_ids`."""
    dt_by_cat: dict[int, dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]] = defaultdict(dict)
    for img_id in image_ids:
        pred = predictions[img_id]
        boxes = np.asarray(pred["boxes"], dtype=np.float64)
        scores = np.asarray(pred["scores"], dtype=np.float64)
        labels = np.asarray(pred["labels"], dtype=np.int64)
        cats = np.array([MSCOCO_LABEL_TO_CAT[int(l)] for l in labels], dtype=np.int64) if remap_label_to_cat else labels
        xywh = np.empty_like(boxes)
        xywh[:, 0] = boxes[:, 0]
        xywh[:, 1] = boxes[:, 1]
        xywh[:, 2] = boxes[:, 2] - boxes[:, 0]
        xywh[:, 3] = boxes[:, 3] - boxes[:, 1]
        areas = np.maximum(0.0, xywh[:, 2]) * np.maximum(0.0, xywh[:, 3])
        for c in np.unique(cats):
            m = cats == c
            order = np.argsort(-scores[m], kind="mergesort")[:MAX_DETS]
            dt_by_cat[int(c)][img_id] = (xywh[m][order], scores[m][order], areas[m][order])

    gt_by_cat: dict[int, dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]] = defaultdict(dict)
    for img_id in image_ids:
        by_c: dict[int, list[dict]] = defaultdict(list)
        for ann in gt_by_img.get(img_id, ()):
            by_c[int(ann["category_id"])].append(ann)
        for c, anns in by_c.items():
            anns_sorted = sorted(anns, key=lambda a: int(a.get("iscrowd", 0)))
            g_boxes = np.array([a["bbox"] for a in anns_sorted], dtype=np.float64)
            g_areas = np.array([a["area"] for a in anns_sorted], dtype=np.float64)
            g_crowd = np.array([bool(a.get("iscrowd", 0)) for a in anns_sorted], dtype=bool)
            gt_by_cat[c][img_id] = (g_boxes, g_areas, g_crowd)

    n_t = len(IOU_THRS)
    n_r = len(REC_THRS)
    n_c = len(cat_ids)
    n_a = len(AREA_RANGES)
    precision = -np.ones((n_t, n_r, n_c, n_a), dtype=np.float64)

    for c_idx, c in enumerate(cat_ids):
        gts_c = gt_by_cat.get(c, {})
        dts_c = dt_by_cat.get(c, {})
        if not gts_c:
            continue
        both_imgs = set(gts_c.keys()) & set(dts_c.keys())
        ious_c = {img_id: _box_iou_xywh(dts_c[img_id][0], gts_c[img_id][0], gts_c[img_id][2]) for img_id in both_imgs}
        dt_only_imgs = [img_id for img_id in dts_c.keys() if img_id not in gts_c]

        for a_idx, (_, a_min, a_max) in enumerate(AREA_RANGES):
            dt_scores_all = []
            dt_matches_all = []
            dt_ignore_all = []
            total_gt = 0

            for img_id, (_, g_areas, g_crowd) in gts_c.items():
                gt_ignore = g_crowd | (g_areas < a_min) | (g_areas > a_max)
                total_gt += int((~gt_ignore).sum())
                dt_entry = dts_c.get(img_id)
                if dt_entry is None:
                    continue
                _, d_scores, d_areas = dt_entry
                n_d = len(d_scores)
                gt_order = np.argsort(gt_ignore.astype(np.int32), kind="mergesort")
                g_crowd_s = g_crowd[gt_order]
                gt_ignore_s = gt_ignore[gt_order]
                ious = ious_c[img_id][:, gt_order]
                n_g = len(gt_ignore_s)

                dtm = np.zeros((n_t, n_d), dtype=np.int32)
                dt_ig = np.zeros((n_t, n_d), dtype=bool)
                n_valid_g = int((~gt_ignore_s).sum())

                max_iou_per_d = ious.max(axis=1)
                active_ds = np.flatnonzero(max_iou_per_d >= 0.50)
                if active_ds.size > 0:
                    for t_idx, thr in enumerate(IOU_THRS):
                        thr_c = min(thr, 1.0 - 1e-10)
                        gtm = np.zeros(n_g, dtype=bool)
                        for d_i in active_ds:
                            if max_iou_per_d[d_i] < thr_c:
                                continue
                            row = ious[d_i]
                            best_iou = thr_c
                            best_g = -1
                            for g_i in range(n_valid_g):
                                if gtm[g_i] and not g_crowd_s[g_i]:
                                    continue
                                v = row[g_i]
                                if v >= best_iou:
                                    best_iou = v
                                    best_g = g_i
                            if best_g < 0:
                                for g_i in range(n_valid_g, n_g):
                                    if gtm[g_i] and not g_crowd_s[g_i]:
                                        continue
                                    v = row[g_i]
                                    if v >= best_iou:
                                        best_iou = v
                                        best_g = g_i
                            if best_g >= 0:
                                dt_ig[t_idx, d_i] = gt_ignore_s[best_g]
                                dtm[t_idx, d_i] = 1
                                gtm[best_g] = True

                out_of_area = (d_areas < a_min) | (d_areas > a_max)
                dt_ig |= (dtm == 0) & out_of_area[None, :]
                dt_scores_all.append(d_scores)
                dt_matches_all.append(dtm)
                dt_ignore_all.append(dt_ig)

            for img_id in dt_only_imgs:
                _, d_scores, d_areas = dts_c[img_id]
                n_d = len(d_scores)
                out_of_area = (d_areas < a_min) | (d_areas > a_max)
                dt_scores_all.append(d_scores)
                dt_matches_all.append(np.zeros((n_t, n_d), dtype=np.int32))
                dt_ignore_all.append(np.broadcast_to(out_of_area[None, :], (n_t, n_d)).copy())

            if total_gt == 0:
                continue
            if not dt_scores_all:
                precision[:, :, c_idx, a_idx] = 0.0
                continue

            scores_cat = np.concatenate(dt_scores_all)
            order = np.argsort(-scores_cat, kind="mergesort")
            dtm_cat = np.concatenate(dt_matches_all, axis=1)[:, order]
            dtig_cat = np.concatenate(dt_ignore_all, axis=1)[:, order]

            tps = (dtm_cat > 0) & (~dtig_cat)
            fps = (dtm_cat == 0) & (~dtig_cat)
            tp_sum = np.cumsum(tps, axis=1, dtype=np.float64)
            fp_sum = np.cumsum(fps, axis=1, dtype=np.float64)

            for t_idx in range(n_t):
                tp = tp_sum[t_idx]
                fp = fp_sum[t_idx]
                rc = tp / total_gt
                pr = tp / (fp + tp + np.spacing(1))
                pr = np.maximum.accumulate(pr[::-1])[::-1]
                inds = np.searchsorted(rc, REC_THRS, side="left")
                q = np.zeros(n_r, dtype=np.float64)
                valid = inds < len(pr)
                q[valid] = pr[inds[valid]]
                precision[t_idx, :, c_idx, a_idx] = q

    def mean_valid(arr: np.ndarray) -> float:
        v = arr[arr > -1]
        return float(v.mean()) if v.size > 0 else 0.0

    return {
        "AP": mean_valid(precision[:, :, :, 0]),
        "AP50": mean_valid(precision[0:1, :, :, 0]),
        "AP75": mean_valid(precision[5:6, :, :, 0]),
        "APs": mean_valid(precision[:, :, :, 1]),
        "APm": mean_valid(precision[:, :, :, 2]),
        "APl": mean_valid(precision[:, :, :, 3]),
    }
