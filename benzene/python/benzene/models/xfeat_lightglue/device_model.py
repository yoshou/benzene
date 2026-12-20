"""XFeat as the device computes it (the recipe "dev"): integer convolutions with HMX sat.ub or fp32 outputs, matching
the device bit for bit.

Activations between convolutions are uint8 codes per channel scale: of ReLU outputs with zero point 0, of the two
signed convolution inputs (block2.0: block1's output plus the skip branch; heatmap.0: the descriptor map) with zero
point 128 (padding = 128). Every uint8 layer writes its output via one HMX sat.ub store (saturated_uint8); fp32 heads
(fusion.2, heatmap.2, keypoint.3) write fp32(fp32(acc) * scale) + bias.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from benzene.kernels.convolution_int8 import saturated_uint8, saturated_words

ZERO_POINT = 128  # of the signed inputs
LAYERS = ("block1.0", "block1.1", "block1.2", "block1.3", "block2.0", "block2.1", "block3.0", "block3.1", "block3.2",
          "block4.0", "block4.1", "block4.2", "block5.0", "block5.1", "block5.2", "block5.3", "fusion.0", "fusion.1",
          "fusion.2", "heatmap.0", "heatmap.1", "heatmap.2", "keypoint.0", "keypoint.1", "keypoint.2", "keypoint.3")
SIGNED_INPUTS = ("block2.0", "heatmap.0")
STRIDE2 = ("block1.1", "block1.3", "block3.0", "block4.0", "block5.0")


def image_statistics(x: torch.Tensor) -> tuple[float, float]:
    """(mean, inv_std) fp32 values of the uint8 image [H, W] (the device's normalization)."""
    n = x.numel()
    values = x.to(torch.int64)
    s1 = int(values.sum())
    s2 = int((values * values).sum())
    variance = float(n * s2 - s1 * s1) / float(n * n)
    mean = float(torch.tensor(float(s1) / float(n), dtype=torch.float32))
    inv_std = float(torch.tensor(1.0 / math.sqrt(variance + 1e-5), dtype=torch.float32))
    return mean, inv_std


def border_classes(height: int, width: int, device) -> torch.Tensor:
    """[H, W] class of a 3x3 / pad 1 output pixel: 3 row class (0 top, 1 middle, 2 bottom) + column class."""
    rows = torch.ones(height, dtype=torch.long, device=device)
    rows[0], rows[-1] = 0, 2
    columns = torch.ones(width, dtype=torch.long, device=device)
    columns[0], columns[-1] = 0, 2
    return rows[:, None] * 3 + columns[None, :]


def border_tap_sums(codes: torch.Tensor) -> torch.Tensor:
    """[N, 9] sums of a 3x3 single-channel kernel's codes [N, 1, 3, 3] over the taps inside the image per border
    class (border_classes)."""
    w = codes.to(torch.int64)[:, 0]
    sums = torch.zeros(w.shape[0], 9, dtype=torch.int64)
    for row_class in range(3):
        for column_class in range(3):
            rows = [ty for ty in range(3) if not (row_class == 0 and ty == 0) and not (row_class == 2 and ty == 2)]
            columns = [tx for tx in range(3) if not (column_class == 0 and tx == 0) and not (column_class == 2 and tx == 2)]
            sums[:, 3 * row_class + column_class] = w[:, rows][:, :, columns].sum((1, 2))
    return sums


def f32(x) -> torch.Tensor:
    return torch.as_tensor(x, dtype=torch.float32)


class DeviceXFeat(torch.nn.Module):
    """forward(x [1, 1, H, W], the raw gray values) -> (feats [1, 64, h, w], logits [1, 65, h, w], reliability
    [1, 1, h, w]) fp32 like XFeatModel.forward (h, w = H / 8, W / 8), from the device records (recipes.quantize_dev,
    or exported_model.records read back from a model file)."""

    def __init__(self, records: dict, device: str):
        super().__init__()
        self.records = {name: {k: (torch.as_tensor(v).to(device) if not isinstance(v, (int, float)) else v)
                               for k, v in record.items()} for name, record in records.items()}
        self.device = device
        self.sat_words: dict[str, torch.Tensor] = {}
        for name, record in self.records.items():
            if name in ("fusion", "block1.0", "keypoint.0"):
                continue
            codes = record["codes"].detach().cpu().numpy().astype(np.int8)
            if name == "block1.3":
                if "m" in record:
                    m = record["m"].detach().cpu().numpy().astype(np.float32)
                    b = record["b"].detach().cpu().numpy().astype(np.float32)
                else:
                    inv_s = record["inverse_scale"].detach().cpu().numpy().astype(np.float32)
                    m = record["scale"].detach().cpu().numpy().astype(np.float32) * inv_s
                    b = record["bias"].detach().cpu().numpy().astype(np.float32) * inv_s + np.float32(0.5)
                words = saturated_words(codes, m, b)
                self.sat_words[name] = torch.from_numpy(words.astype(np.int64)).to(device)
            elif "m" in record:
                m = record["m"].detach().cpu().numpy().astype(np.float32)
                b = record["b"].detach().cpu().numpy().astype(np.float32)
                words = saturated_words(codes, m, b)
                self.sat_words[name] = torch.from_numpy(words.astype(np.int64)).to(device)

    def convolution_i64(self, name: str, codes: torch.Tensor) -> torch.Tensor:
        """Exact integer sums [N, h, w] of layer `name` over input codes [C, H, W] (zero point already removed)."""
        record = self.records[name]
        w = record["codes"]
        stride = 2 if name in STRIDE2 else 1
        padding = w.shape[-1] // 2
        return F.conv2d(codes.double()[None], w.double(), None, stride, padding)[0].round().to(torch.int64)

    def uint8_output(self, name: str, acc_i64: torch.Tensor) -> torch.Tensor:
        return saturated_uint8(acc_i64, self.sat_words[name], channel_dim=0).float()

    def f32_output(self, name: str, acc_i64: torch.Tensor) -> torch.Tensor:
        record = self.records[name]
        return acc_i64.float() * record["scale"][:, None, None] + record["bias"][:, None, None]

    def normalized_input(self, name: str, acc_i64: torch.Tensor, mean: float, inv_std: float,
                         classes: torch.Tensor | None) -> torch.Tensor:
        """uint8 sat.ub output of a convolution over raw pixels with per-image normalization folded in."""
        record = self.records[name]
        codes = record["codes"].detach().cpu().numpy().astype(np.int8)
        k = record["k"].detach().cpu().numpy().astype(np.float32)
        beta = record["beta"].detach().cpu().numpy().astype(np.float32)
        sums = record["tap_sums"].detach().cpu().numpy().astype(np.float32)
        m = np.float32(k * np.float32(inv_std))
        if classes is None:
            b = np.float32(beta - np.float32(np.float32(mean) * sums[:, 0]) * m)
            words = torch.from_numpy(saturated_words(codes, m, b).astype(np.int64)).to(self.device)
            return saturated_uint8(acc_i64, words, channel_dim=0).float()
        out = torch.empty_like(acc_i64, dtype=torch.int64)
        for c in range(9):
            mask = classes == c
            if not mask.any():
                continue
            b = np.float32(beta - np.float32(np.float32(mean) * sums[:, c]) * m)
            words = torch.from_numpy(saturated_words(codes, m, b).astype(np.int64)).to(self.device)
            q = saturated_uint8(acc_i64, words, channel_dim=0)
            out[:, mask] = q[:, mask]
        return out.float()

    @torch.inference_mode()
    def forward(self, x: torch.Tensor):
        r = self.records
        image = x[0, 0].round().to(torch.uint8)
        height, width = image.shape
        mean, inv_std = image_statistics(image.cpu())
        pixels = image.float()[None]
        # block1
        acc = self.convolution_i64("block1.0", pixels)
        q = self.normalized_input("block1.0", acc, mean, inv_std, border_classes(height, width, pixels.device))
        q = self.uint8_output("block1.1", self.convolution_i64("block1.1", q))
        q = self.uint8_output("block1.2", self.convolution_i64("block1.2", q))
        rb = r["block1.3"]
        x1_q = self.uint8_output("block1.3", self.convolution_i64("block1.3", q))
        sum16 = F.avg_pool2d(pixels.double()[None], 4, 4)[0].mul(16).round().float()
        inv_s = rb["inverse_scale"]
        u = (rb["skip_weight16"] * f32(inv_std)) * inv_s
        v = (rb["skip_bias"] - (rb["skip_weight"] * f32(mean)) * f32(inv_std)) * inv_s + f32(1152.5)
        skip_q = torch.trunc(sum16 * u[:, None, None] + v[:, None, None]).clamp(-32768, 32767) - f32(1024.0)
        q = (x1_q + skip_q.clamp(-32768, 32767)).clamp(0, 255)
        # block2 .. block5
        q = self.uint8_output("block2.0", self.convolution_i64("block2.0", q - ZERO_POINT))
        for name in ("block2.1", "block3.0", "block3.1", "block3.2"):
            q = self.uint8_output(name, self.convolution_i64(name, q))
        x3 = q
        for name in ("block4.0", "block4.1", "block4.2"):
            q = self.uint8_output(name, self.convolution_i64(name, q))
        x4 = q
        for name in ("block5.0", "block5.1", "block5.2", "block5.3"):
            q = self.uint8_output(name, self.convolution_i64(name, q))
        x5 = q
        # fusion
        size = x3.shape[-2:]
        u4 = F.interpolate(x4[None], size, mode="bilinear", align_corners=False)[0]
        u5 = F.interpolate(x5[None], size, mode="bilinear", align_corners=False)[0]
        rf = r["fusion"]
        fused = x3 * rf["k3"][:, None, None] + u4 * rf["k4"][:, None, None]
        fused = fused + u5 * rf["k5"][:, None, None]
        q = torch.trunc(fused + 0.5).clamp(0, 255)
        q = self.uint8_output("fusion.0", self.convolution_i64("fusion.0", q))
        q = self.uint8_output("fusion.1", self.convolution_i64("fusion.1", q))
        feats = self.f32_output("fusion.2", self.convolution_i64("fusion.2", q))
        # heads
        q = torch.trunc(feats * r["fusion.2"]["inverse_scale"][:, None, None] + 128.5).clamp(0, 255)
        q = self.uint8_output("heatmap.0", self.convolution_i64("heatmap.0", q - ZERO_POINT))
        q = self.uint8_output("heatmap.1", self.convolution_i64("heatmap.1", q))
        reliability = torch.sigmoid(self.f32_output("heatmap.2", self.convolution_i64("heatmap.2", q)))
        cells = F.pixel_unshuffle(pixels[None], 8)[0]
        q = self.normalized_input("keypoint.0", self.convolution_i64("keypoint.0", cells), mean, inv_std, None)
        q = self.uint8_output("keypoint.1", self.convolution_i64("keypoint.1", q))
        q = self.uint8_output("keypoint.2", self.convolution_i64("keypoint.2", q))
        logits = self.f32_output("keypoint.3", self.convolution_i64("keypoint.3", q))
        return feats[None], logits[None], reliability[None]
