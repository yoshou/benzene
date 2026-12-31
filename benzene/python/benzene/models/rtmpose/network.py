"""Standalone RTMPose-l (coco-wholebody, 384x288, 133 keypoints) PyTorch model, affine crop, and SimCC decode."""

from __future__ import annotations

import math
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
    CSPNeXt,
    Precision,
    fold_all_bn,
)

from .paths import WEIGHTS

INPUT_W = 288
INPUT_H = 384
FEAT_W = INPUT_W // 32  # 9
FEAT_H = INPUT_H // 32  # 12
NUM_KEYPOINTS = 133
SIMCC_SPLIT = 2.0
SIMCC_X = int(INPUT_W * SIMCC_SPLIT)  # 576
SIMCC_Y = int(INPUT_H * SIMCC_SPLIT)  # 768

FLIP_INDICES = (
    0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15,
    20, 21, 22, 17, 18, 19,
    39, 38, 37, 36, 35, 34, 33, 32, 31, 30, 29, 28, 27, 26, 25, 24, 23,
    49, 48, 47, 46, 45, 44, 43, 42, 41, 40,
    50, 51, 52, 53, 58, 57, 56, 55, 54,
    68, 67, 66, 65, 70, 69, 62, 61, 60, 59, 64, 63,
    77, 76, 75, 74, 73, 72, 71, 82, 81, 80, 79, 78, 87, 86, 85, 84, 83, 90, 89, 88,
    112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132,
    91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111,
)


class ScaleNorm(nn.Module):
    """MMPose ScaleNorm: x / max(eps, ||x||_2 * dim^-0.5) * g."""

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.scale = dim**-0.5
        self.eps = eps
        self.g = nn.Parameter(torch.ones(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        norm = torch.linalg.norm(xf, dim=-1, keepdim=True) * self.scale
        return (xf / norm.clamp(min=self.eps) * self.g.float()).to(x.dtype)


class Scale(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.scale


class RTMCCBlock(nn.Module):
    """Gated Attention Unit (GAU) matching MMPose RTMCCBlock (self-attn, SiLU, no rel_bias/pos_enc)."""

    def __init__(self, num_token: int = 133, hidden_dims: int = 256, s: int = 128, expansion_factor: int = 2):
        super().__init__()
        self.s = s
        self.e = hidden_dims * expansion_factor  # 512
        self.sqrt_s = math.sqrt(s)
        self.ln = ScaleNorm(hidden_dims, eps=1e-5)
        self.uv = nn.Linear(hidden_dims, 2 * self.e + self.s, bias=False)
        self.gamma = nn.Parameter(torch.ones((2, s)))
        self.beta = nn.Parameter(torch.zeros((2, s)))
        self.o = nn.Linear(self.e, hidden_dims, bias=False)
        self.res_scale = Scale(hidden_dims)
        self.act_fn = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = self.res_scale(x.float())
        h = self.ln(x)
        uv = self.act_fn(self.uv(h))
        u, v, base = torch.split(uv.float(), [self.e, self.e, self.s], dim=2)
        q = base * self.gamma[0].float() + self.beta[0].float()
        k = base * self.gamma[1].float() + self.beta[1].float()
        qk = torch.bmm(q, k.transpose(1, 2))
        kernel = torch.square(F.relu(qk / self.sqrt_s))
        y = u * torch.bmm(kernel, v)
        out = self.o(y.to(self.o.weight.dtype)).float()
        return (shortcut + out).to(x.dtype)


class RTMCCHead(nn.Module):
    """RTMCCHead: 7x7 conv -> flatten -> ScaleNorm + Linear -> GAU -> cls_x & cls_y."""

    def __init__(
        self,
        in_channels: int = 1024,
        out_channels: int = NUM_KEYPOINTS,
        input_size: tuple[int, int] = (INPUT_W, INPUT_H),
        in_featuremap_size: tuple[int, int] = (FEAT_W, FEAT_H),
        simcc_split_ratio: float = SIMCC_SPLIT,
        final_layer_kernel_size: int = 7,
        hidden_dims: int = 256,
        s: int = 128,
        expansion_factor: int = 2,
    ):
        super().__init__()
        flatten_dims = in_featuremap_size[0] * in_featuremap_size[1]  # 9 * 12 = 108
        self.final_layer = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=final_layer_kernel_size,
            stride=1,
            padding=final_layer_kernel_size // 2,
        )
        self.mlp = nn.Sequential(ScaleNorm(flatten_dims, eps=1e-5), nn.Linear(flatten_dims, hidden_dims, bias=False))
        self.gau = RTMCCBlock(num_token=out_channels, hidden_dims=hidden_dims, s=s, expansion_factor=expansion_factor)
        self.cls_x = nn.Linear(hidden_dims, int(input_size[0] * simcc_split_ratio), bias=False)
        self.cls_y = nn.Linear(hidden_dims, int(input_size[1] * simcc_split_ratio), bias=False)

    def forward(self, feats: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.final_layer(feats[-1])  # [B, 133, 12, 9]
        x = torch.flatten(x, 2)  # [B, 133, 108]
        x = self.mlp(x)  # [B, 133, 256]
        x = self.gau(x)  # [B, 133, 256]
        return self.cls_x(x).float(), self.cls_y(x).float()


class RTMPose(nn.Module):
    """RTMPose-l wholebody taking RGB uint8-range float [B, 3, 384, 288] in [0, 255]."""

    def __init__(self):
        super().__init__()
        self.backbone = CSPNeXt(deepen_factor=1.0, widen_factor=1.0, out_indices=(4,), channel_attention=True)
        self.head = RTMCCHead()
        self.register_buffer("img_mean", torch.tensor(IMAGENET_RGB_MEAN, dtype=torch.float32).reshape(1, 3, 1, 1), persistent=False)
        self.register_buffer("img_std", torch.tensor(IMAGENET_RGB_STD, dtype=torch.float32).reshape(1, 3, 1, 1), persistent=False)

    def forward(self, rgb_u8_float: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = (rgb_u8_float.float() - self.img_mean) / self.img_std
        x = x.to(self.backbone.stem[0].conv.weight.dtype)
        return self.head(self.backbone(x))


def load_rtmpose(
    weights_path: Path = WEIGHTS,
    device: str = "cuda:0",
    precision: Precision = FP32,
    fold_bn: bool = True,
) -> RTMPose:
    ck = torch.load(weights_path, map_location="cpu", weights_only=False)
    sd = ck.get("state_dict", ck)
    model = RTMPose()
    missing, unexpected = model.load_state_dict(sd, strict=False)
    missing = [k for k in missing if not k.endswith("num_batches_tracked")]
    unexpected = [k for k in unexpected if not k.endswith("num_batches_tracked")]
    if missing or unexpected:
        raise RuntimeError(f"RTMPose state_dict mismatch: missing={missing[:10]}, unexpected={unexpected[:10]}")
    model.eval()
    if fold_bn:
        fold_all_bn(model)
    model.to(device=device, dtype=precision.dtype)
    model.img_mean = model.img_mean.float()
    model.img_std = model.img_std.float()
    return model


def bbox_xywh_to_cs(bbox_xywh: tuple[float, float, float, float], padding: float = 1.25) -> tuple[np.ndarray, np.ndarray]:
    """MMPose GetBBoxCenterScale + TopdownAffine aspect-ratio fix for (INPUT_W, INPUT_H)."""
    x, y, w, h = bbox_xywh
    cx = x + 0.5 * w
    cy = y + 0.5 * h
    sw = max(w * padding, 1.0)
    sh = max(h * padding, 1.0)
    aspect = INPUT_W / INPUT_H
    if sw > sh * aspect:
        sh = sw / aspect
    else:
        sw = sh * aspect
    return np.array([cx, cy], dtype=np.float32), np.array([sw, sh], dtype=np.float32)


def crop_topdown_rgb_u8(
    rgb_img: np.ndarray,
    center: np.ndarray,
    scale: np.ndarray,
    out_w: int = INPUT_W,
    out_h: int = INPUT_H,
) -> np.ndarray:
    """Exact bilinear affine crop matching cv2.warpAffine(..., INTER_LINEAR, BORDER_CONSTANT=0) with rot=0."""
    img_h, img_w = rgb_img.shape[:2]
    cx, cy = float(center[0]), float(center[1])
    sw, sh = float(scale[0]), float(scale[1])
    sx = cx + (np.arange(out_w, dtype=np.float32) - 0.5 * out_w) * (sw / out_w)
    sy = cy + (np.arange(out_h, dtype=np.float32) - 0.5 * out_h) * (sh / out_h)

    x0 = np.floor(sx).astype(np.int32)
    y0 = np.floor(sy).astype(np.int32)
    fx = (sx - x0)[None, :, None]
    fy = (sy - y0)[:, None, None]

    def sample(yy: np.ndarray, xx: np.ndarray) -> np.ndarray:
        valid_y = (yy >= 0) & (yy < img_h)
        valid_x = (xx >= 0) & (xx < img_w)
        yc = np.clip(yy, 0, img_h - 1)
        xc = np.clip(xx, 0, img_w - 1)
        patch = rgb_img[yc[:, None], xc[None, :]].astype(np.float32)
        mask = (valid_y[:, None] & valid_x[None, :])[..., None]
        return patch * mask

    p00 = sample(y0, x0)
    p01 = sample(y0, x0 + 1)
    p10 = sample(y0 + 1, x0)
    p11 = sample(y0 + 1, x0 + 1)
    out = (p00 * (1.0 - fx) + p01 * fx) * (1.0 - fy) + (p10 * (1.0 - fx) + p11 * fx) * fy
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def load_crop_rgb_u8(image_path: Path, bbox_xywh: tuple[float, float, float, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with Image.open(image_path) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
    center, scale = bbox_xywh_to_cs(bbox_xywh)
    crop = crop_topdown_rgb_u8(rgb, center, scale)
    return crop, center, scale


def decode_simcc(
    simcc_x: np.ndarray,
    simcc_y: np.ndarray,
    centers: np.ndarray,
    scales: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Decode [N, 133, 576] + [N, 133, 768] into original-image keypoints [N, 133, 2] and scores [N, 133]."""
    x_idx = np.argmax(simcc_x, axis=-1).astype(np.float32)
    y_idx = np.argmax(simcc_y, axis=-1).astype(np.float32)
    mx = np.amax(simcc_x, axis=-1)
    my = np.amax(simcc_y, axis=-1)
    scores = np.minimum(mx, my).astype(np.float32)
    kx = x_idx / SIMCC_SPLIT
    ky = y_idx / SIMCC_SPLIT
    kx = np.where(scores <= 0.0, -1.0, kx)
    ky = np.where(scores <= 0.0, -1.0, ky)
    ox = centers[:, None, 0] + (kx - 0.5 * INPUT_W) * (scales[:, None, 0] / INPUT_W)
    oy = centers[:, None, 1] + (ky - 0.5 * INPUT_H) * (scales[:, None, 1] / INPUT_H)
    return np.stack([ox, oy], axis=-1).astype(np.float32), scores
