"""Standalone RTMDet-m (coco-person, 640x640) PyTorch model, preprocessing, and decoding."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from benzene.models.cspnext.network import (
    FP32,
    IMAGENET_RGB_MEAN,
    IMAGENET_RGB_STD,
    ConvBNAct,
    CSPLayer,
    CSPNeXt,
    Precision,
    fold_all_bn,
    swap_stem_bgr_to_rgb,
)
from .paths import WEIGHTS

INPUT_SIZE = 640
STRIDES = (8, 16, 32)
LEVEL_SIZES = ((80, 80), (40, 40), (20, 20))
NUM_ANCHORS = 80 * 80 + 40 * 40 + 20 * 20  # 8400
LETTERBOX_PAD = 114


class CSPNeXtPAFPN(nn.Module):
    """CSPNeXt Path Aggregation FPN matching MMDetection CSPNeXtPAFPN."""

    def __init__(
        self,
        in_channels: tuple[int, ...] = (192, 384, 768),
        out_channels: int = 192,
        num_csp_blocks: int = 2,
        expand_ratio: float = 0.5,
        norm_eps: float = 1e-5,
    ):
        super().__init__()
        self.in_channels = tuple(in_channels)
        self.out_channels = out_channels
        self.reduce_layers = nn.ModuleList()
        self.top_down_blocks = nn.ModuleList()
        for idx in range(len(in_channels) - 1, 0, -1):
            self.reduce_layers.append(ConvBNAct(in_channels[idx], in_channels[idx - 1], 1, norm_eps=norm_eps))
            self.top_down_blocks.append(
                CSPLayer(
                    in_channels[idx - 1] * 2,
                    in_channels[idx - 1],
                    expand_ratio=expand_ratio,
                    num_blocks=num_csp_blocks,
                    add_identity=False,
                    channel_attention=False,
                    norm_eps=norm_eps,
                )
            )
        self.downsamples = nn.ModuleList()
        self.bottom_up_blocks = nn.ModuleList()
        for idx in range(len(in_channels) - 1):
            self.downsamples.append(ConvBNAct(in_channels[idx], in_channels[idx], 3, stride=2, padding=1, norm_eps=norm_eps))
            self.bottom_up_blocks.append(
                CSPLayer(
                    in_channels[idx] * 2,
                    in_channels[idx + 1],
                    expand_ratio=expand_ratio,
                    num_blocks=num_csp_blocks,
                    add_identity=False,
                    channel_attention=False,
                    norm_eps=norm_eps,
                )
            )
        self.out_convs = nn.ModuleList(
            [ConvBNAct(in_channels[i], out_channels, 3, stride=1, padding=1, norm_eps=norm_eps) for i in range(len(in_channels))]
        )

    def forward(self, inputs: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
        inner_outs = [inputs[-1]]
        for idx in range(len(self.in_channels) - 1, 0, -1):
            feat_high = self.reduce_layers[len(self.in_channels) - 1 - idx](inner_outs[0])
            inner_outs[0] = feat_high
            up = F.interpolate(feat_high, scale_factor=2, mode="nearest")
            inner_out = self.top_down_blocks[len(self.in_channels) - 1 - idx](torch.cat([up, inputs[idx - 1]], dim=1))
            inner_outs.insert(0, inner_out)
        outs = [inner_outs[0]]
        for idx in range(len(self.in_channels) - 1):
            down = self.downsamples[idx](outs[-1])
            outs.append(self.bottom_up_blocks[idx](torch.cat([down, inner_outs[idx + 1]], dim=1)))
        for idx, conv in enumerate(self.out_convs):
            outs[idx] = conv(outs[idx])
        return tuple(outs)


class RTMDetSepBNHead(nn.Module):
    """RTMDetSepBNHead (per-scale BN, shared conv weights before BN folding)."""

    def __init__(
        self,
        num_classes: int = 1,
        in_channels: int = 192,
        feat_channels: int = 192,
        stacked_convs: int = 2,
        strides: tuple[int, ...] = STRIDES,
        exp_on_reg: bool = True,
        norm_eps: float = 1e-5,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.strides = tuple(strides)
        self.exp_on_reg = exp_on_reg
        self.cls_convs = nn.ModuleList()
        self.reg_convs = nn.ModuleList()
        self.rtm_cls = nn.ModuleList()
        self.rtm_reg = nn.ModuleList()
        for _ in self.strides:
            c_seq = nn.ModuleList()
            r_seq = nn.ModuleList()
            for i in range(stacked_convs):
                chn = in_channels if i == 0 else feat_channels
                c_seq.append(ConvBNAct(chn, feat_channels, 3, stride=1, padding=1, norm_eps=norm_eps))
                r_seq.append(ConvBNAct(chn, feat_channels, 3, stride=1, padding=1, norm_eps=norm_eps))
            self.cls_convs.append(c_seq)
            self.reg_convs.append(r_seq)
            self.rtm_cls.append(nn.Conv2d(feat_channels, num_classes, 1))
            self.rtm_reg.append(nn.Conv2d(feat_channels, 4, 1))

    def forward(self, feats: tuple[torch.Tensor, ...]) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        cls_scores: list[torch.Tensor] = []
        bbox_preds: list[torch.Tensor] = []
        for idx, (x, stride) in enumerate(zip(feats, self.strides)):
            cls_feat = x
            reg_feat = x
            for layer in self.cls_convs[idx]:
                cls_feat = layer(cls_feat)
            cls_score = self.rtm_cls[idx](cls_feat)
            for layer in self.reg_convs[idx]:
                reg_feat = layer(reg_feat)
            reg_raw = self.rtm_reg[idx](reg_feat)
            reg_dist = reg_raw.float().exp() * float(stride) if self.exp_on_reg else reg_raw.float() * float(stride)
            cls_scores.append(cls_score.float())
            bbox_preds.append(reg_dist)
        return cls_scores, bbox_preds


class RTMDet(nn.Module):
    """RTMDet-m (coco-person, 640x640) taking RGB uint8-range float [B, 3, 640, 640] in [0, 255]."""

    def __init__(self, num_classes: int = 1, rgb_input: bool = True):
        super().__init__()
        self.rgb_input = rgb_input
        self.backbone = CSPNeXt(deepen_factor=0.67, widen_factor=0.75, out_indices=(2, 3, 4), channel_attention=True)
        self.neck = CSPNeXtPAFPN(in_channels=(192, 384, 768), out_channels=192, num_csp_blocks=2)
        self.bbox_head = RTMDetSepBNHead(
            num_classes=num_classes, in_channels=192, feat_channels=192, stacked_convs=2, strides=STRIDES, exp_on_reg=True
        )
        mean = IMAGENET_RGB_MEAN if rgb_input else IMAGENET_RGB_MEAN[::-1]
        std = IMAGENET_RGB_STD if rgb_input else IMAGENET_RGB_STD[::-1]
        self.register_buffer("img_mean", torch.tensor(mean, dtype=torch.float32).reshape(1, 3, 1, 1), persistent=False)
        self.register_buffer("img_std", torch.tensor(std, dtype=torch.float32).reshape(1, 3, 1, 1), persistent=False)

    def forward(self, rgb_u8_float: torch.Tensor) -> dict[str, torch.Tensor]:
        """Input: [B, 3, 640, 640] in [0, 255] RGB (or BGR if rgb_input=False).
        Returns flat per-anchor cls_logits [B, 8400, C] and reg_dists [B, 8400, 4] (ltrb in pixels).
        """
        x = (rgb_u8_float.float() - self.img_mean) / self.img_std
        x = x.to(self.backbone.stem[0].conv.weight.dtype)
        feats = self.neck(self.backbone(x))
        cls_list, reg_list = self.bbox_head(feats)
        cls_flat = torch.cat([c.permute(0, 2, 3, 1).reshape(x.shape[0], -1, self.bbox_head.num_classes) for c in cls_list], dim=1)
        reg_flat = torch.cat([r.permute(0, 2, 3, 1).reshape(x.shape[0], -1, 4) for r in reg_list], dim=1)
        return {"cls_logits": cls_flat, "reg_dists": reg_flat}


def load_rtmdet(
    weights_path: Path = WEIGHTS,
    device: str = "cuda:0",
    precision: Precision = FP32,
    fold_bn: bool = True,
    rgb_input: bool = True,
) -> RTMDet:
    ck = torch.load(weights_path, map_location="cpu", weights_only=False)
    sd = ck.get("state_dict", ck)
    model = RTMDet(num_classes=1, rgb_input=rgb_input)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    missing = [k for k in missing if not k.endswith("num_batches_tracked")]
    unexpected = [k for k in unexpected if not k.endswith("num_batches_tracked")]
    if missing or unexpected:
        raise RuntimeError(f"RTMDet state_dict mismatch: missing={missing[:10]}, unexpected={unexpected[:10]}")
    model.eval()
    if rgb_input:
        swap_stem_bgr_to_rgb(model.backbone.stem[0].conv)
    if fold_bn:
        fold_all_bn(model)
    model.to(device=device, dtype=precision.dtype)
    model.img_mean = model.img_mean.float()
    model.img_std = model.img_std.float()
    return model


def load_letterbox_rgb_u8(image_path: Path, size: int = INPUT_SIZE) -> tuple[np.ndarray, tuple[int, int], float]:
    """Load RGB image, resize keeping aspect ratio to fit `size`, pad bottom-right with 114."""
    with Image.open(image_path) as im:
        rgb = im.convert("RGB")
        orig_w, orig_h = rgb.size
        scale = min(size / orig_w, size / orig_h)
        new_w = int(round(orig_w * scale))
        new_h = int(round(orig_h * scale))
        resized = rgb.resize((new_w, new_h), Image.BILINEAR)
        canvas = np.full((size, size, 3), LETTERBOX_PAD, dtype=np.uint8)
        canvas[:new_h, :new_w, :] = np.asarray(resized, dtype=np.uint8)
    return canvas, (orig_w, orig_h), scale


def make_anchor_centers() -> np.ndarray:
    """Return [8400, 2] (cx, cy) anchor centers with MMDet offset=0 and strides=(8, 16, 32)."""
    pts = []
    for (h, w), s in zip(LEVEL_SIZES, STRIDES):
        ys, xs = np.meshgrid(np.arange(h, dtype=np.float32) * s, np.arange(w, dtype=np.float32) * s, indexing="ij")
        pts.append(np.stack([xs.ravel(), ys.ravel()], axis=-1))
    return np.concatenate(pts, axis=0)


ANCHOR_CENTERS = make_anchor_centers()


def nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_thr: float = 0.65) -> np.ndarray:
    """Pure NumPy greedy NMS on [N, 4] xyxy boxes sorted by score descending."""
    if len(boxes) == 0:
        return np.empty((0,), dtype=np.int64)
    order = np.argsort(-scores, kind="mergesort")
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    keep = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / np.maximum(areas[i] + areas[rest] - inter, 1e-12)
        order = rest[iou <= iou_thr]
    return np.array(keep, dtype=np.int64)


def decode_rtmdet(
    cls_logits: np.ndarray,
    reg_dists: np.ndarray,
    orig_sizes: list[tuple[int, int]],
    scales: list[float],
    score_thr: float = 0.001,
    iou_thr: float = 0.65,
    max_per_img: int = 300,
) -> list[dict[str, np.ndarray]]:
    """Decode [B, 8400, 1] logits + [B, 8400, 4] ltrb distances into per-image person xyxy detections."""
    results: list[dict[str, np.ndarray]] = []
    cx = ANCHOR_CENTERS[:, 0]
    cy = ANCHOR_CENTERS[:, 1]
    for b in range(cls_logits.shape[0]):
        lg = cls_logits[b, :, 0].astype(np.float32)
        scores = 1.0 / (1.0 + np.exp(-np.clip(lg, -40.0, 40.0)))
        keep_mask = scores > score_thr
        if not np.any(keep_mask):
            results.append(
                {
                    "boxes": np.zeros((0, 4), dtype=np.float32),
                    "scores": np.zeros((0,), dtype=np.float32),
                    "labels": np.zeros((0,), dtype=np.int64),
                }
            )
            continue
        sc = scores[keep_mask]
        d = reg_dists[b, keep_mask]
        cx_k = cx[keep_mask]
        cy_k = cy[keep_mask]
        ow, oh = orig_sizes[b]
        s = scales[b]
        x1 = np.clip((cx_k - d[:, 0]) / s, 0.0, float(ow))
        y1 = np.clip((cy_k - d[:, 1]) / s, 0.0, float(oh))
        x2 = np.clip((cx_k + d[:, 2]) / s, 0.0, float(ow))
        y2 = np.clip((cy_k + d[:, 3]) / s, 0.0, float(oh))
        boxes = np.stack([x1, y1, x2, y2], axis=-1).astype(np.float32)
        if len(sc) > 30000:
            top = np.argpartition(-sc, 30000)[:30000]
            boxes, sc = boxes[top], sc[top]
        keep = nms_xyxy(boxes, sc, iou_thr=iou_thr)[:max_per_img]
        results.append(
            {
                "boxes": boxes[keep],
                "scores": sc[keep],
                "labels": np.zeros((len(keep),), dtype=np.int64),  # class 0 -> MSCOCO cat_id 1 (person)
            }
        )
    return results
