"""The decode GEMVs (benzene/dsp/primitives/gemv.h): the 4-bit (Q4_0 / int4_g128) weight streams. (The int8 GEMV reads
the W8A8 GEMM's weight stream, gemm_w8a8.py.)"""

from __future__ import annotations

import numpy as np
import torch

Q4_GROUPS = {"q4_0": 32, "int4_g128": 128}


def q4_codes(rec: dict) -> tuple[np.ndarray, np.ndarray]:
    """Cached q4_0 / int4_g128 weight record -> (codes int8 [N, K] in [-8, 7], block scales fp16 [N, K/group])."""
    w = rec["w"].float()
    n, k = w.shape
    group = Q4_GROUPS[rec["fmt"]]
    assert k % (2 * group) == 0 and rec["cols_padded"] == k
    sc = rec["scales"].float().reshape(n, k // group)
    se = sc.repeat_interleave(group, 1)
    q = torch.where(se != 0, torch.round(w / torch.where(se != 0, se, 1)), 0)
    assert torch.equal(q * se, w), "weights are not integer multiples of the block scales"
    assert q.min() >= -8 and q.max() <= 7
    s16 = sc.numpy().astype(np.float16)
    assert np.array_equal(s16.astype(np.float32), sc.numpy()), "block scales are not fp16"
    return q.to(torch.int8).numpy(), s16


def gemv_q4_stream(codes: np.ndarray, scales: np.ndarray) -> bytes:
    """int8 [N, K] in [-8, 7] + fp16 [N, K/group] -> the 4-bit GEMV stream (benzene dsp/primitives/gemv.h Format::kQ4
    for group=32, Format::kQ4Group128 for group=128): per 32-row group, K*16 B of codes + 8 (byte (kk/8)*128 + r*4 +
    kk%4: low nibble kk%8 < 4, high nibble kk%8 >= 4), then K/(2*group) vectors of block scales (fp16 lane 2r + (b&1)
    of vector b/2)."""
    n, k = codes.shape
    groups = scales.shape[1]
    assert n % 32 == 0 and k % groups == 0
    group = k // groups
    assert group in (32, 128) and k % (2 * group) == 0
    c = (codes.astype(np.int16) + 8).astype(np.uint8).reshape(n // 32, 32, k // 8, 2, 4)  # g, r, vec, half, j
    by = (c[:, :, :, 0, :] | (c[:, :, :, 1, :] << 4)).transpose(0, 2, 1, 3)  # g, vec, r, j
    sc = scales.astype(np.float16).reshape(n // 32, 32, groups // 2, 2).transpose(0, 2, 1, 3)  # g, bp, r, parity
    out = []
    for g in range(n // 32):
        out.append(np.ascontiguousarray(by[g]).tobytes())
        out.append(np.ascontiguousarray(sc[g]).tobytes())
    return b"".join(out)
