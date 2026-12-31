"""Shared histogram and depthwise Gram matrix accumulators for CSPNeXt calibration."""

from __future__ import annotations

import torch
import torch.nn.functional as F

HIST_BINS = 2048


def hist_add(hist: torch.Tensor, vals: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor) -> None:
    """Accumulate per-channel 1D histograms for [C, N] float tensor vals into [C, BINS] int64 hist."""
    _, bins = hist.shape
    span = (hi - lo).clamp(min=1e-6)
    idx = torch.floor((vals - lo[:, None]) / span[:, None] * bins).clamp(0, bins - 1).long()
    ones = torch.ones_like(idx, dtype=torch.int64)
    hist.scatter_add_(1, idx, ones)


def dw_gram_add(H_dw: torch.Tensor, x: torch.Tensor, k: int, pad: int) -> None:
    """Accumulate per-channel [C, k*k, k*k] Gram matrix for depthwise Conv2d."""
    b, c, _, _ = x.shape
    u = F.unfold(x.float(), kernel_size=k, padding=pad).reshape(b, c, k * k, -1)
    n_sp = u.shape[-1]
    if n_sp > 4096:
        step = max(1, n_sp // 4096)
        u = u[..., ::step]
    u_c = u.permute(1, 2, 0, 3).reshape(c, k * k, -1)
    H_dw.add_(torch.bmm(u_c, u_c.transpose(1, 2)).double())
