"""Exact COCO instance segmentation (Mask AP) evaluator without pycocotools.

Supports both pre-decoded boolean masks in `predictions[img_id]["masks"]` and memory-efficient
lazy decoding from `predictions[img_id]["protos"]` / `"mask_coeffs"` (avoiding storing 40+ GB
of 500x300 full-resolution masks in RAM).
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F

from benzene.coco import AREA_RANGES, IOU_THRS, MAX_DETS, MSCOCO_LABEL_TO_CAT, REC_THRS

from .network import INPUT_SIZE, NUM_MASKS, PROTO_SIZE


def _ann_to_mask(ann: dict, h: int, w: int) -> np.ndarray:
    """Rasterize a COCO polygon list or uncompressed RLE dict into a [H, W] bool mask."""
    seg = ann["segmentation"]
    if isinstance(seg, dict):
        counts = seg["counts"]
        sh, sw = int(seg["size"][0]), int(seg["size"][1])
        flat = np.zeros(sh * sw, dtype=bool)
        pos = 0
        val = False
        for run in counts:
            if val and run > 0:
                flat[pos : pos + run] = True
            pos += run
            val = not val
        return flat.reshape((sw, sh)).T
    canvas = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(canvas)
    for poly in seg:
        if len(poly) >= 6:
            pts = [(float(poly[i]), float(poly[i + 1])) for i in range(0, len(poly), 2)]
            draw.polygon(pts, fill=1)
    return np.asarray(canvas, dtype=bool)


@torch.no_grad()
def _decode_masks_torch(
    protos: np.ndarray,
    mask_coeffs: np.ndarray,
    boxes_orig: np.ndarray,
    oh: int,
    ow: int,
    scale: float,
    pad: tuple[int, int],
    device: str = "cuda:0",
) -> torch.Tensor:
    """Decode [N, 32] coeffs + [32, 160, 160] protos into [N, oh, ow] bool tensor on `device`."""
    n = len(mask_coeffs)
    if n == 0:
        return torch.zeros((0, oh, ow), dtype=torch.bool, device=device)
    mc_t = torch.from_numpy(mask_coeffs).to(device=device, dtype=torch.float32)
    pr_t = torch.from_numpy(protos).to(device=device, dtype=torch.float32)
    masks_lr = (mc_t @ pr_t.reshape(NUM_MASKS, -1)).reshape(n, PROTO_SIZE, PROTO_SIZE)
    masks_640 = F.interpolate(masks_lr.unsqueeze(1), size=(INPUT_SIZE, INPUT_SIZE), mode="bilinear", align_corners=False)
    left, top = pad
    new_w = int(round(ow * scale))
    new_h = int(round(oh * scale))
    masks_unpad = masks_640[:, :, top : top + new_h, left : left + new_w]
    masks_orig = F.interpolate(masks_unpad, size=(oh, ow), mode="bilinear", align_corners=False).squeeze(1)

    b_t = torch.from_numpy(boxes_orig).to(device=device, dtype=torch.float32)
    ys = torch.arange(oh, device=device, dtype=torch.float32).view(1, oh, 1)
    xs = torch.arange(ow, device=device, dtype=torch.float32).view(1, 1, ow)
    x1, y1, x2, y2 = b_t[:, 0:1, None], b_t[:, 1:2, None], b_t[:, 2:3, None], b_t[:, 3:4, None]
    inside = (xs >= x1) & (xs < x2) & (ys >= y1) & (ys < y2)
    return (masks_orig > 0.0) & inside


@torch.no_grad()
def evaluate_coco_masks(
    images_meta: list[dict],
    predictions: dict[int, dict],
    gt_by_img: dict[int, list[dict]],
    cat_ids: list[int],
    remap_label_to_cat: bool = True,
    device: str = "cuda:0",
    gt_mask_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] | None = None,
) -> dict[str, float]:
    """Compute official COCO Mask AP, AP50, AP75, APs, APm, APl over `images_meta`.

    Computes mask decoding and IoU image-by-image on `device` so memory stays O(1 image).
    """
    use_dev = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    hw_by_img = {m["id"]: (int(m["height"]), int(m["width"])) for m in images_meta}
    image_ids = [m["id"] for m in images_meta]

    # Pre-group GT by (cat, img_id)
    gt_by_cat: dict[int, dict[int, tuple[list[dict], np.ndarray, np.ndarray, np.ndarray]]] = defaultdict(dict)
    gt_by_img_cat: dict[int, dict[int, tuple[list[dict], np.ndarray, np.ndarray, np.ndarray]]] = defaultdict(dict)
    for img_id in image_ids:
        by_c: dict[int, list[dict]] = defaultdict(list)
        for ann in gt_by_img.get(img_id, ()):
            by_c[int(ann["category_id"])].append(ann)
        for c, anns in by_c.items():
            anns_sorted = sorted(anns, key=lambda a: int(a.get("iscrowd", 0)))
            g_boxes = np.array([a["bbox"] for a in anns_sorted], dtype=np.float64)
            g_areas = np.array([a["area"] for a in anns_sorted], dtype=np.float64)
            g_crowd = np.array([bool(a.get("iscrowd", 0)) for a in anns_sorted], dtype=bool)
            entry = (anns_sorted, g_boxes, g_areas, g_crowd)
            gt_by_cat[c][img_id] = entry
            gt_by_img_cat[img_id][c] = entry

    # Decode masks once per image on GPU, compute areas & IoUs immediately, and discard masks
    dt_by_cat: dict[int, dict[int, tuple[np.ndarray, np.ndarray]]] = defaultdict(dict)
    ious_by_cat: dict[int, dict[int, np.ndarray]] = defaultdict(dict)

    for img_id in image_ids:
        pred = predictions[img_id]
        boxes = np.asarray(pred["boxes"], dtype=np.float64)
        scores = np.asarray(pred["scores"], dtype=np.float64)
        labels = np.asarray(pred["labels"], dtype=np.int64)
        if len(scores) == 0:
            continue
        oh, ow = hw_by_img[img_id]
        cats = np.array([MSCOCO_LABEL_TO_CAT[int(l)] for l in labels], dtype=np.int64) if remap_label_to_cat else labels

        if "masks" in pred:
            d_masks_all = torch.from_numpy(np.asarray(pred["masks"], dtype=bool)).to(use_dev)
        else:
            d_masks_all = _decode_masks_torch(
                pred["protos"],
                pred["mask_coeffs"],
                boxes.astype(np.float32),
                oh,
                ow,
                float(pred["scale"]),
                tuple(pred["pad"]),
                device=use_dev,
            )

        d_areas_all = d_masks_all.reshape(len(scores), -1).sum(dim=1).cpu().numpy().astype(np.float64)
        img_gts = gt_by_img_cat.get(img_id, {})

        for c in np.unique(cats):
            c_int = int(c)
            m = np.flatnonzero(cats == c_int)
            order = m[np.argsort(-scores[m], kind="mergesort")[:MAX_DETS]]
            d_sc = scores[order]
            d_ar = d_areas_all[order]
            dt_by_cat[c_int][img_id] = (d_sc, d_ar)

            gt_entry = img_gts.get(c_int)
            if gt_entry is None:
                continue
            g_anns, g_boxes, _, g_crowd = gt_entry
            cache_key = (img_id, c_int)
            if gt_mask_cache is not None and cache_key in gt_mask_cache:
                g_masks_np = gt_mask_cache[cache_key][0]
            else:
                g_masks_np = np.stack([_ann_to_mask(a, oh, ow) for a in g_anns], axis=0)
                if gt_mask_cache is not None:
                    gt_mask_cache[cache_key] = (g_masks_np, g_boxes, g_crowd, np.empty(0))

            d_boxes_c = boxes[order]
            nd, ng = len(order), len(g_anns)
            dx1, dy1, dx2, dy2 = d_boxes_c[:, 0:1], d_boxes_c[:, 1:2], d_boxes_c[:, 2:3], d_boxes_c[:, 3:4]
            gx1, gy1, gw, gh = g_boxes[None, :, 0], g_boxes[None, :, 1], g_boxes[None, :, 2], g_boxes[None, :, 3]
            overlap = (np.minimum(dx2, gx1 + gw) > np.maximum(dx1, gx1)) & (
                np.minimum(dy2, gy1 + gh) > np.maximum(dy1, gy1)
            )
            ious = np.zeros((nd, ng), dtype=np.float64)
            if np.any(overlap):
                active_d = np.flatnonzero(overlap.any(axis=1))
                dt_f = d_masks_all[torch.from_numpy(order[active_d]).to(use_dev)].reshape(len(active_d), -1).float()
                gt_f = torch.from_numpy(g_masks_np).to(use_dev).reshape(ng, -1).float()
                inter = (dt_f @ gt_f.T).cpu().numpy().astype(np.float64)
                gt_ar = gt_f.sum(dim=1).cpu().numpy().astype(np.float64)
                dt_ar = d_ar[active_d]
                union = np.where(g_crowd[None, :], dt_ar[:, None], dt_ar[:, None] + gt_ar[None, :] - inter)
                ious[active_d] = np.where((inter > 0.0) & (union > 0.0), inter / np.maximum(union, 1e-12), 0.0)
            ious_by_cat[c_int][img_id] = ious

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
        ious_c = ious_by_cat.get(c, {})
        dt_only_imgs = [img_id for img_id in dts_c.keys() if img_id not in gts_c]

        for a_idx, (_, a_min, a_max) in enumerate(AREA_RANGES):
            dt_scores_all = []
            dt_matches_all = []
            dt_ignore_all = []
            total_gt = 0

            for img_id, (_, _, g_areas, g_crowd) in gts_c.items():
                gt_ignore = g_crowd | (g_areas < a_min) | (g_areas > a_max)
                total_gt += int((~gt_ignore).sum())
                dt_entry = dts_c.get(img_id)
                if dt_entry is None:
                    continue
                d_scores, d_areas = dt_entry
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
                d_scores, d_areas = dts_c[img_id]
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
