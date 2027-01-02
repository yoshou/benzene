"""Binary weight/parameter packers for planar-int8 DSP kernels (benzene/dsp/kernels/planar_int8.h)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from math import erf, sqrt
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from benzene.kernels.convolution_int8 import cnn_output_blocks, convolution_int8_stream
from benzene.quantization import FORMATS, activation_quantizer, gptq, int8_weight_codes

DEAD_SCALE = 1e-9
SILU_LUT_RMAX = 8.0
SILU_LUT_MID = 63.5
SILU_LUT_SCALE = SILU_LUT_MID / SILU_LUT_RMAX
SILU_FP16_MAX_RATIO = 200.0
SILU_MIN_POST_SCALE = 1e-4


def f32(t: torch.Tensor | np.ndarray) -> np.ndarray:
    if isinstance(t, torch.Tensor):
        t = t.detach().cpu().float().numpy()
    return np.ascontiguousarray(t, dtype=np.float32)


def cat_f32(*arrs) -> np.ndarray:
    return np.ascontiguousarray(np.concatenate([f32(a).reshape(-1) for a in arrs]), dtype=np.float32)


def _silu_np(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def _gelu_np(x: np.ndarray) -> np.ndarray:
    vec_erf = np.vectorize(erf, otypes=[np.float64])
    return 0.5 * x * (1.0 + vec_erf(x / sqrt(2.0)))


def _hardswish_np(x: np.ndarray) -> np.ndarray:
    return x * np.clip(x + 3.0, 0.0, 6.0) / 6.0


def _hardsigmoid_np(x: np.ndarray) -> np.ndarray:
    return np.clip(x + 3.0, 0.0, 6.0) / 6.0


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def _mish_np(x: np.ndarray) -> np.ndarray:
    softplus = np.where(x > 20.0, x, np.log1p(np.exp(np.clip(x, -60.0, 20.0))))
    return x * np.tanh(softplus)


def _relu6_np(x: np.ndarray) -> np.ndarray:
    return np.clip(x, 0.0, 6.0)


def _leaky_relu_np(x: np.ndarray, negative_slope: float = 0.1) -> np.ndarray:
    return np.where(x >= 0.0, x, negative_slope * x)


def _elu_np(x: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    return np.where(x >= 0.0, x, alpha * np.expm1(np.clip(x, -60.0, 0.0)))


UNARY_ACTIVATIONS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "silu": _silu_np,
    "gelu": _gelu_np,
    "hardswish": _hardswish_np,
    "hardsigmoid": _hardsigmoid_np,
    "sigmoid": _sigmoid_np,
    "tanh": np.tanh,
    "mish": _mish_np,
    "relu6": _relu6_np,
    "leaky_relu": _leaky_relu_np,
    "elu": _elu_np,
}


def resolve_unary_activation(act: str | Callable[[np.ndarray], np.ndarray]) -> Callable[[np.ndarray], np.ndarray]:
    if callable(act):
        return act
    if act not in UNARY_ACTIVATIONS:
        raise ValueError(f"Unknown unary activation {act!r}; expected one of {sorted(UNARY_ACTIVATIONS)}")
    return UNARY_ACTIVATIONS[act]


def pack_planar_u8(x: np.ndarray) -> np.ndarray:
    """Pack [B, C, H, W] uint8 tensor into blocked-planar [C_pad/32, B, T_img, 16, 32, 4] bytes."""
    arr = np.asarray(x, dtype=np.uint8)
    assert arr.ndim == 4
    b, c, h, w = arr.shape
    cb = (c + 31) // 32
    c_pad = cb * 32
    rq = (w + 3) // 4
    w_pad = rq * 4
    t_img = (h * rq + 15) // 16
    if c_pad != c or w_pad != w:
        padded = np.zeros((b, c_pad, h, w_pad), dtype=np.uint8)
        padded[:, :c, :, :w] = arr
        arr = padded
    quads = arr.reshape(b, cb, 32, h, rq, 4).transpose(1, 0, 3, 4, 2, 5).reshape(cb, b, h * rq, 32, 4)
    out = np.zeros((cb, b, t_img * 16, 32, 4), dtype=np.uint8)
    out[:, :, : h * rq, :, :] = quads
    return np.ascontiguousarray(out.reshape(cb, b, t_img, 16, 32, 4))


def unpack_planar_u8(buf: bytes | np.ndarray, b: int, c: int, h: int, w: int) -> np.ndarray:
    """Unpack blocked-planar [C_pad/32, B, T_img, 16, 32, 4] bytes back into [B, C, H, W] uint8."""
    cb = (c + 31) // 32
    rq = (w + 3) // 4
    t_img = (h * rq + 15) // 16
    raw = np.frombuffer(buf, dtype=np.uint8) if isinstance(buf, (bytes, bytearray, memoryview)) else np.asarray(buf, dtype=np.uint8)
    arr = raw.reshape(cb, b, t_img * 16, 32, 4)[:, :, : h * rq, :, :]
    arr = arr.reshape(cb, b, h, rq, 32, 4).transpose(1, 0, 4, 2, 3, 5).reshape(b, cb * 32, h, rq * 4)
    return np.ascontiguousarray(arr[:, :c, :, :w])


def pack_compact_int8_weights(base_stream: bytes, K: int, N: int) -> bytes:
    """Strip 1 KiB zero-padding from 2 KiB weight.b:deep tiles into compact 1 KiB cnn_int8 column blocks."""
    kt = -(-K // 32)
    col_src = (kt + 1) * 2048
    col_dst = ((kt * 1024 + 2047) // 2048) * 2048
    pad_bytes = col_dst - kt * 1024
    pad = b"\x00" * pad_bytes
    chunks = []
    for cb in range(N // 32):
        o = cb * col_src
        tiles = np.frombuffer(base_stream, dtype=np.uint8, count=kt * 2048, offset=o).reshape(kt, 2048)[:, :1024]
        chunks.append(np.ascontiguousarray(tiles).tobytes())
        if pad_bytes:
            chunks.append(pad)
    out = b"".join(chunks)
    assert len(out) == (N // 32) * col_dst
    return out


def pack_pad_codes_quad(z_in_pad: np.ndarray) -> bytes:
    """Pack per-channel uint8 zero-points into native-quad 128B vectors (4x repeated per channel)."""
    z = np.asarray(z_in_pad, dtype=np.uint8).reshape(-1)
    assert z.size % 32 == 0
    return np.ascontiguousarray(np.repeat(z, 4), dtype=np.uint8).tobytes()


def group_mse_quantizer(stat: dict, group_size: int = 32, signed: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """Histogram-MSE quantizer sharing (s, z) per group_size channels."""
    h = stat["hist"].double().cpu()
    lo = stat["min"].double().cpu()
    hi = stat["max"].double().cpu()
    c, bins = h.shape
    fracs = torch.linspace(0.5 / bins, 1.0 - 0.5 / bins, bins, dtype=torch.float64)
    s_out = torch.empty(c, dtype=torch.float64)
    z_out = torch.empty(c, dtype=torch.float64)
    for c0 in range(0, c, group_size):
        c1 = min(c0 + group_size, c)
        lo_g = 0.0 if not signed else min(float(lo[c0:c1].min().item()), 0.0)
        hi_g = max(float(hi[c0:c1].max().item()), 0.0)
        ch_lo = lo[c0:c1].clamp(max=0.0)
        ch_hi = hi[c0:c1].clamp(min=0.0)
        ch_hi = torch.where(ch_hi <= ch_lo, ch_lo + 1e-6, ch_hi)
        ch_h = h[c0:c1]
        centers = ch_lo[:, None] + (ch_hi - ch_lo)[:, None] * fracs[None, :]
        best_err = float("inf")
        best_s, best_z = max((hi_g - lo_g) / 255.0, 1e-7), 0.0
        for alpha in (1.0, 0.98, 0.95, 0.92, 0.88, 0.84, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50, 0.45, 0.40, 0.35):
            a_lo = lo_g * alpha if signed else 0.0
            a_hi = hi_g * alpha
            s = max((a_hi - a_lo) / 255.0, 1e-7)
            z = 0.0 if not signed else max(0.0, min(255.0, float(round(-a_lo / s))))
            q = torch.round(centers / s + z).clamp(0.0, 255.0)
            err = float((((q - z) * s - centers) ** 2 * ch_h).sum().item())
            if err < best_err:
                best_err, best_s, best_z = err, s, z
        s_out[c0:c1] = best_s
        z_out[c0:c1] = best_z
    return s_out.float(), z_out.float()


def silu_post_quantizer(pre_stat: dict, group_size: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    """Histogram-MSE group uint8 quantizer for SiLU(x)."""
    h = pre_stat["hist"].double().cpu()
    lo = pre_stat["min"].double().cpu().clamp(max=0.0)
    hi = pre_stat["max"].double().cpu().clamp(min=0.0)
    hi = torch.where(hi <= lo, lo + 1e-6, hi)
    c, bins = h.shape
    fracs = torch.linspace(0.5 / bins, 1.0 - 0.5 / bins, bins, dtype=torch.float64)
    x_c = lo[:, None] + (hi - lo)[:, None] * fracs[None, :]
    y_c = torch.from_numpy(_silu_np(x_c.numpy()))
    s_out = torch.empty(c, dtype=torch.float64)
    z_out = torch.empty(c, dtype=torch.float64)
    for c0 in range(0, c, group_size):
        c1 = min(c0 + group_size, c)
        yc = y_c[c0:c1]
        hc = h[c0:c1]
        ylo = min(float(yc.min().item()), 0.0)
        yhi = max(float(yc.max().item()), 0.0)
        best_err = float("inf")
        best_s, best_z = max((yhi - ylo) / 255.0, 1e-7), 0.0
        for alpha in (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5, 0.45, 0.4, 0.35, 0.3, 0.25):
            al = ylo
            ah = yhi * alpha
            s = max((ah - al) / 255.0, 1e-7)
            z = max(0.0, min(255.0, float(round(-al / s))))
            q = torch.round(yc / s + z).clamp(0.0, 255.0)
            err = float((((q - z) * s - yc) ** 2 * hc).sum().item())
            if err < best_err:
                best_err, best_s, best_z = err, s, z
        s_out[c0:c1] = best_s
        z_out[c0:c1] = best_z
    return s_out.float(), z_out.float()


def quantize_dw_conv(
    mod: nn.Conv2d, s_in: torch.Tensor, H_dw: torch.Tensor | None, method: str = "gptq"
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-channel int8 quantization of depthwise Conv2d weights [C, 1, K, K]."""
    w = mod.weight.detach().double().cpu().reshape(mod.out_channels, -1)
    c = w.shape[0]
    codes = torch.empty_like(w)
    s_w = torch.empty(c, dtype=torch.float64)
    fmt = FORMATS["int8_pc"]
    if method == "gptq" and H_dw is not None:
        H_all = H_dw.double().cpu()
        for ch in range(c):
            w_eff = w[ch : ch + 1] * float(s_in[ch])
            Hc = H_all[ch] / (float(s_in[ch]) ** 2 + 1e-18)
            q, sc = gptq(w_eff, Hc, fmt)
            s_c = float(sc[0])
            codes[ch] = torch.round(q[0] / max(s_c, 1e-12)).clamp(-127, 127)
            s_w[ch] = max(s_c, 1e-12)
    else:
        for ch in range(c):
            w_eff = w[ch] * float(s_in[ch])
            s_c = max(float(w_eff.abs().max().item()) / 127.0, 1e-12)
            codes[ch] = torch.round(w_eff / s_c).clamp(-127, 127)
            s_w[ch] = s_c
    w_dq = (codes * s_w[:, None] / s_in.double()[:, None]).reshape(mod.weight.shape).float()
    return w_dq, codes.to(torch.int8), s_w.float()


def safe_post_quantizer(
    s_post: torch.Tensor, z_post: torch.Tensor, s_pre: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Clamp post-SiLU scale so FP16 per-channel SiLU requant never overflows (255 * s_pre / s_post < 65504)."""
    s = s_post.double().cpu().clone()
    z = z_post.double().cpu().round().clamp(0.0, 255.0)
    min_s = torch.full_like(s, SILU_MIN_POST_SCALE)
    if s_pre is not None:
        min_s = torch.maximum(min_s, s_pre.double().cpu() / SILU_FP16_MAX_RATIO)
    need = s < min_s
    if bool(need.any()):
        old_lo = -z * s
        s = torch.where(need, min_s, s)
        z = torch.where(need, (-old_lo / s).round().clamp(0.0, 255.0), z)
    return s, z


def quantizer_from_stat(stat: dict, signed: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    s, z = activation_quantizer(stat, "mse", "channel", signed=signed)
    return s.double().cpu(), z.double().cpu().round().clamp(0.0, 255.0)


def silu_post_from_out_stat(out_stat: dict) -> tuple[torch.Tensor, torch.Tensor]:
    s, z = silu_post_quantizer(out_stat, group_size=1)
    return s.double().cpu(), z.double().cpu().round().clamp(0.0, 255.0)


@torch.no_grad()
def pack_silu_pc_hf(
    s_pre: torch.Tensor,
    z_pre: torch.Tensor,
    s_post: torch.Tensor,
    z_post: torch.Tensor,
    dead: torch.Tensor | None = None,
) -> bytes:
    """Pack per-channel FP16 + universal 128-entry vlut32-sigmoid params (10 FP16 HVX vecs = 1280 B / 32 ch)."""
    sp = s_pre.double().cpu()
    zp = z_pre.double().cpu()
    so = s_post.double().cpu()
    zo = z_post.double().cpu()
    c = len(sp)
    assert c % 32 == 0
    is_dead = (so < DEAD_SCALE) | (sp < DEAD_SCALE)
    if dead is not None:
        is_dead = is_dead | dead.bool().cpu()
    safe_so = torch.where(is_dead, torch.ones_like(so), so)
    s_idx = torch.where(is_dead, torch.zeros_like(sp), sp * SILU_LUT_SCALE).numpy()
    b_idx = torch.where(is_dead, torch.full_like(sp, SILU_LUT_MID), -zp * sp * SILU_LUT_SCALE + SILU_LUT_MID).numpy()
    s_out = torch.where(is_dead, torch.zeros_like(sp), (sp / safe_so) / 255.0).numpy()
    b_out = torch.where(is_dead, torch.zeros_like(sp), (-zp * sp / safe_so) / 255.0).numpy()
    z_p = zo.numpy()

    for arr, label in ((s_idx, "s_idx"), (b_idx, "b_idx"), (s_out, "s_out"), (b_out, "b_out"), (z_p, "z_post")):
        mx = float(np.abs(arr).max())
        assert np.isfinite(arr).all() and mx < 60000.0, f"FP16 SiLU overflow in {label}: max={mx}"
    assert float(np.abs(s_idx).max()) * 255.0 < 60000.0, f"FP16 s_idx*255 overflow: {float(np.abs(s_idx).max()) * 255.0}"

    chunks = []
    for cb in range(0, c, 32):
        for arr in (s_idx, b_idx, s_out, b_out, z_p):
            lo = np.repeat(arr[cb : cb + 16], 4).astype("<f2")
            hi = np.repeat(arr[cb + 16 : cb + 32], 4).astype("<f2")
            chunks.append(np.ascontiguousarray(lo).tobytes())
            chunks.append(np.ascontiguousarray(hi).tobytes())
    out = b"".join(chunks)
    assert len(out) == (c // 32) * 1280
    return out


def unary_vlut_pre_post(
    out_stat: dict,
    act: str | Callable[[np.ndarray], np.ndarray] = "silu",
    group_size: int = 32,
    ch_map: list[int] | None = None,
    c_pad: int | None = None,
    qmax: int = 255,
    pre_alphas: tuple[float, ...] = (1.0, 0.96, 0.92, 0.88, 0.82, 0.76, 0.70),
    post_alphas: tuple[float, ...] = (1.0, 0.98, 0.95),
    neg_caps: tuple[float, ...] = (-8.0, -6.0, -4.5),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Optimize group-aligned (s_pre, z_pre, s_post, z_post) for any hardware vlut32 unary activation."""
    fn = resolve_unary_activation(act)
    h = out_stat["hist"].double().cpu()
    lo = out_stat["min"].double().cpu().clamp(max=0.0)
    hi = out_stat["max"].double().cpu().clamp(min=0.0)
    hi = torch.where(hi <= lo, lo + 1e-6, hi)
    c, bins = h.shape
    cmap = list(range(c)) if ch_map is None else ch_map
    cp = c_pad if c_pad is not None else (((max(cmap) + 32) // 32) * 32)
    assert len(cmap) == c and cp % group_size == 0

    fracs = torch.linspace(0.5 / bins, 1.0 - 0.5 / bins, bins, dtype=torch.float64)
    x_c = lo[:, None] + (hi - lo)[:, None] * fracs[None, :]
    y_c = torch.from_numpy(fn(x_c.numpy()))

    s_pre = torch.ones(c, dtype=torch.float64)
    z_pre = torch.zeros(c, dtype=torch.float64)
    s_post = torch.ones(c, dtype=torch.float64)
    z_post = torch.zeros(c, dtype=torch.float64)

    groups: dict[int, list[int]] = {}
    for orig_ch, dst_slot in enumerate(cmap):
        groups.setdefault(dst_slot // group_size, []).append(orig_ch)

    for g_chs in groups.values():
        idx = torch.tensor(g_chs, dtype=torch.long)
        xc, yc, hc = x_c[idx], y_c[idx], h[idx]
        xlo_raw = min(float(lo[idx].min().item()), 0.0)
        xhi_raw = max(float(hi[idx].max().item()), 1e-4)

        best_pre_err = float("inf")
        best_sp, best_zp = max((xhi_raw - max(xlo_raw, neg_caps[0])) / qmax, 1e-7), 0.0
        for neg_cap in neg_caps:
            lo_cand = max(xlo_raw, neg_cap)
            for alpha in pre_alphas:
                hi_cand = max(xhi_raw * alpha, 1e-4)
                sp = max((hi_cand - lo_cand) / qmax, 1e-7)
                zp = max(0.0, min(float(qmax), float(round(-lo_cand / sp))))
                q = torch.round(xc / sp + zp).clamp(0.0, float(qmax))
                yq = torch.from_numpy(fn(((q - zp) * sp).numpy()))
                err = float(((yq - yc) ** 2 * hc).sum().item())
                if err < best_pre_err:
                    best_pre_err, best_sp, best_zp = err, sp, zp

        q_pre_bins = torch.round(xc / best_sp + best_zp).clamp(0.0, float(qmax))
        yq_pre = torch.from_numpy(fn(((q_pre_bins - best_zp) * best_sp).numpy()))
        ylo = min(float(yc.min().item()), 0.0)
        if act == "silu":
            ylo = max(ylo, -0.30)
        yhi = max(float(yc.max().item()), 1e-4)

        best_post_err = float("inf")
        best_so, best_zo = max((yhi - ylo) / 255.0, 1e-7), 0.0
        for alpha in post_alphas:
            ah = max(yhi * alpha, 1e-4)
            so = max((ah - ylo) / 255.0, 1e-7)
            zo = max(0.0, min(255.0, float(round(-ylo / so))))
            q_post = torch.round(yq_pre / so + zo).clamp(0.0, 255.0)
            err = float((((q_post - zo) * so - yc) ** 2 * hc).sum().item())
            if err < best_post_err:
                best_post_err, best_so, best_zo = err, so, zo

        s_pre[idx] = best_sp
        z_pre[idx] = best_zp
        s_post[idx] = best_so
        z_post[idx] = best_zo

    return s_pre, z_pre, s_post, z_post


def silu_vlut_pre_post(
    out_stat: dict,
    group_size: int = 32,
    ch_map: list[int] | None = None,
    c_pad: int | None = None,
    qmax: int = 255,
    pre_alphas: tuple[float, ...] = (1.0, 0.96, 0.92, 0.88, 0.82, 0.76, 0.70),
    post_alphas: tuple[float, ...] = (1.0, 0.98, 0.95),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Optimize group-aligned (s_pre, z_pre, s_post, z_post) for exact hardware vlut32 SiLU (u8->u8 or u7->u8)."""
    return unary_vlut_pre_post(
        out_stat,
        act="silu",
        group_size=group_size,
        ch_map=ch_map,
        c_pad=c_pad,
        qmax=qmax,
        pre_alphas=pre_alphas,
        post_alphas=post_alphas,
    )


def pack_unary_vlut(
    s_pre_d: torch.Tensor,
    z_pre_d: torch.Tensor,
    s_post_d: torch.Tensor,
    z_post_d: torch.Tensor,
    act_mode: str,
    active_mask: torch.Tensor,
    act: str | Callable[[np.ndarray], np.ndarray] = "silu",
) -> bytes:
    """Pack group-32 (256-entry u8->u8 or 128-entry u7->u8) or group-16 (128-entry u7->u8 x2) vlut32 tables."""
    fn = resolve_unary_activation(act)
    c_p = len(s_pre_d)
    assert c_p % 32 == 0 and act_mode in ("g32_u8", "g16_u7", "g32_u7")
    sp_np = s_pre_d.double().cpu().numpy()
    zp_np = z_pre_d.double().cpu().numpy()
    so_np = s_post_d.double().cpu().numpy()
    zo_np = z_post_d.double().cpu().numpy()
    act_m = active_mask.bool().cpu().numpy()
    gs = 16 if act_mode == "g16_u7" else 32
    n_entries = 256 if act_mode == "g32_u8" else 128
    q_grid = np.arange(n_entries, dtype=np.float64)

    chunks = []
    for g0 in range(0, c_p, gs):
        g_act = np.where(act_m[g0 : g0 + gs])[0] + g0
        if g_act.size == 0:
            chunks.append(np.zeros(n_entries, dtype=np.uint8).tobytes())
            continue
        sp = float(sp_np[g_act[0]])
        zp = float(zp_np[g_act[0]])
        so = float(so_np[g_act[0]])
        zo = float(zo_np[g_act[0]])
        assert np.allclose(sp_np[g_act], sp, rtol=1e-5, atol=1e-7), f"g{gs} s_pre mismatch at {g0}"
        assert np.allclose(zp_np[g_act], zp, rtol=0, atol=1e-5), f"g{gs} z_pre mismatch at {g0}"
        assert np.allclose(so_np[g_act], so, rtol=1e-5, atol=1e-7), f"g{gs} s_post mismatch at {g0}"
        assert np.allclose(zo_np[g_act], zo, rtol=0, atol=1e-5), f"g{gs} z_post mismatch at {g0}"
        y = fn((q_grid - zp) * sp)
        lut = np.clip(np.round(y / max(so, DEAD_SCALE) + zo), 0.0, 255.0).astype(np.uint8)
        chunks.append(lut.tobytes())
    out = b"".join(chunks)
    expect = (c_p // 32) * (128 if act_mode == "g32_u7" else 256)
    assert len(out) == expect
    return out


def pack_silu_vlut(
    s_pre_d: torch.Tensor,
    z_pre_d: torch.Tensor,
    s_post_d: torch.Tensor,
    z_post_d: torch.Tensor,
    silu_mode: str,
    active_mask: torch.Tensor,
) -> bytes:
    """Pack group-32 (256-entry u8->u8) or group-16 (128-entry u7->u8 x2) vlut32 SiLU tables (256 B / 32 ch)."""
    return pack_unary_vlut(s_pre_d, z_pre_d, s_post_d, z_post_d, silu_mode, active_mask, act="silu")


@torch.no_grad()
def _gptq_conv_cached(
    name: str,
    mod: nn.Conv2d,
    stat: dict,
    s_in: torch.Tensor,
    device: str,
    out_dir: Path,
) -> tuple[torch.Tensor, torch.Tensor]:
    key = {"kind": "cspnext_gptq_v1", "name": name, "s": hashlib.sha1(s_in.double().cpu().numpy().tobytes()).hexdigest()[:12]}
    digest = hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()[:10]
    path = out_dir / "qweights_export" / digest / f"{name}.pt"
    if path.exists():
        rec = torch.load(path, map_location="cpu", weights_only=False)
        return rec["codes"], rec["s_w"]
    t = mod.kernel_size[0] * mod.kernel_size[1]
    w = mod.weight.detach().reshape(mod.weight.shape[0], -1).double().cpu()
    codes, s_w = int8_weight_codes(w, s_in.double().cpu().repeat_interleave(t), stat["H"], "gptq", device)
    codes = codes.to(torch.int8).cpu()
    s_w = s_w.double().cpu()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"codes": codes, "s_w": s_w}, path)
    return codes, s_w


@torch.no_grad()
def pack_sat_conv_silu(
    name: str,
    mod: nn.Conv2d,
    stat: dict,
    s_in: torch.Tensor,
    z_in: torch.Tensor,
    s_pre: torch.Tensor,
    z_pre: torch.Tensor,
    s_post: torch.Tensor,
    z_post: torch.Tensor,
    device: str,
    out_dir: Path,
    in_pad: int | None = None,
    out_pad: int | None = None,
    in_map: list[int] | None = None,
    out_map: list[int] | None = None,
    input_delta: Sequence[float] | None = None,
    zero_pad_codes: bool = False,
    silu_mode: str = "pc",
) -> list[bytes]:
    """Pack ConvBNAct as 4-part sat_conv_part [weights, out_blocks, silu_aux, pad_codes]."""
    assert silu_mode in ("pc", "g32_u8", "g16_u7", "g32_u7")
    codes_raw, s_w_raw = _gptq_conv_cached(name, mod, stat, s_in, device, out_dir)
    co, ci, kh, kw = mod.weight.shape
    taps_n = kh * kw
    bias_raw = mod.bias.detach().double().cpu().clone() if mod.bias is not None else torch.zeros(co, dtype=torch.float64)

    if input_delta is not None:
        delta = torch.tensor(list(input_delta), dtype=torch.float64)
        w64 = mod.weight.detach().double().cpu()
        bias_raw = bias_raw + (w64 * delta.reshape(1, -1, 1, 1)).sum(dim=(1, 2, 3))

    co_p = out_pad if out_pad is not None else (((co + 31) // 32) * 32)
    ci_p = in_pad if in_pad is not None else (((ci + 31) // 32) * 32)
    i_idx = list(range(ci)) if in_map is None else in_map
    o_idx = list(range(co)) if out_map is None else out_map
    assert len(i_idx) == ci and len(o_idx) == co

    codes_4d = codes_raw.numpy().reshape(co, ci, taps_n)
    codes_pad = np.zeros((co_p, ci_p, taps_n), dtype=np.int8)
    for oi_src, oi_dst in enumerate(o_idx):
        for ii_src, ii_dst in enumerate(i_idx):
            codes_pad[oi_dst, ii_dst, :] = codes_4d[oi_src, ii_src, :]
    codes_tm = np.ascontiguousarray(codes_pad.transpose(0, 2, 1).reshape(co_p, taps_n * ci_p))

    z_in_src = z_in.double().cpu().round().clamp(0, 255).to(torch.int64).numpy()
    z_in_pad = np.zeros(ci_p, dtype=np.int64)
    for ii_src, ii_dst in enumerate(i_idx):
        z_in_pad[ii_dst] = z_in_src[ii_src]
    z_in_tm = np.tile(z_in_pad, taps_n) if taps_n > 1 else z_in_pad

    def _pad_out(t: torch.Tensor, fill: float = 0.0) -> torch.Tensor:
        out = torch.full((co_p,), fill, dtype=torch.float64)
        src = t.double().cpu()
        for oi_src, oi_dst in enumerate(o_idx):
            out[oi_dst] = src[oi_src]
        return out

    s_w = _pad_out(s_w_raw, 0.0)
    bias = _pad_out(bias_raw, 0.0)
    s_pre_d = _pad_out(s_pre, 0.0)
    z_pre_d = _pad_out(z_pre, 0.0)
    s_post_d = _pad_out(s_post, 0.0)
    z_post_d = _pad_out(z_post, 0.0)

    active_mask = torch.zeros(co_p, dtype=torch.bool)
    for oi_dst in o_idx:
        active_mask[oi_dst] = True

    zero_w = torch.from_numpy(~codes_tm.any(axis=1))
    dead = ~active_mask
    s_w_active = torch.where(dead | zero_w, torch.zeros_like(s_w), s_w)

    if silu_mode == "pc":
        is_const = active_mask & zero_w
        const_sp = torch.where(bias.abs() > 1e-4, bias.abs() / 100.0, torch.full_like(bias, 1e-3))
        s_pre_d = torch.where(is_const, const_sp, s_pre_d)
        z_pre_d = torch.where(is_const, torch.full_like(z_pre_d, 128.0), z_pre_d)
        s_pre_d = torch.maximum(s_pre_d, s_w_active * (512.0 / 60000.0))
        safe_sp = torch.where(dead, torch.ones_like(s_pre_d), torch.maximum(s_pre_d, torch.full_like(s_pre_d, 1e-6)))
        m = torch.where(dead | zero_w, torch.zeros_like(s_w), s_w / safe_sp).float().numpy()
        b = torch.where(dead, z_pre_d + 0.5, bias / safe_sp + z_pre_d + 0.5).float().numpy()
    else:
        gs = 16 if silu_mode == "g16_u7" else 32
        qmax = 255.0 if silu_mode == "g32_u8" else 127.0
        for g0 in range(0, co_p, gs):
            g_act = active_mask[g0 : g0 + gs]
            if not bool(g_act.any()):
                continue
            first = int(torch.nonzero(g_act, as_tuple=False)[0].item()) + g0
            sp = float(s_pre_d[first].item())
            zp = float(z_pre_d[first].item())
            min_sp = float(s_w_active[g0 : g0 + gs].max().item()) * (512.0 / 60000.0)
            if sp < max(min_sp, 1e-6):
                old_lo = -zp * sp
                sp = max(min_sp, 1e-6)
                zp = max(0.0, min(qmax, float(round(-old_lo / sp))))
            s_pre_d[g0 : g0 + gs] = sp
            z_pre_d[g0 : g0 + gs] = zp
        safe_sp = torch.where(dead, torch.ones_like(s_pre_d), torch.maximum(s_pre_d, torch.full_like(s_pre_d, 1e-6)))
        m = torch.where(dead | zero_w, torch.zeros_like(s_w), s_w / safe_sp).float().numpy()
        b = torch.where(dead, z_pre_d + 0.5, bias / safe_sp + z_pre_d + 0.5).float().numpy()

    base_stream = convolution_int8_stream(codes_tm, u8=(m, b), zero_point=z_in_tm)
    out_blocks = cnn_output_blocks(base_stream, taps_n * ci_p, co_p)
    compact_w = pack_compact_int8_weights(base_stream, taps_n * ci_p, co_p)

    if silu_mode == "pc":
        s_post_safe = torch.where(
            dead,
            torch.ones_like(s_post_d),
            torch.maximum(
                s_post_d, torch.maximum(torch.full_like(s_post_d, SILU_MIN_POST_SCALE), s_pre_d / SILU_FP16_MAX_RATIO)
            ),
        )
        aux_bytes = pack_silu_pc_hf(s_pre_d, z_pre_d, s_post_safe, z_post_d, dead=dead)
    else:
        aux_bytes = pack_silu_vlut(s_pre_d, z_pre_d, s_post_d, z_post_d, silu_mode, active_mask)

    if zero_pad_codes:
        pad_bytes = np.zeros(128, dtype=np.uint8).tobytes()
    else:
        pad_bytes = pack_pad_codes_quad(z_in_pad.astype(np.uint8))

    return [compact_w, out_blocks, aux_bytes, pad_bytes]


@torch.no_grad()
def pack_dw5x5_silu(
    name: str,
    mod: nn.Conv2d,
    stat: dict,
    s_in: torch.Tensor,
    z_in: torch.Tensor,
    s_post: torch.Tensor,
    z_post: torch.Tensor,
    out_dir: Path,
    ch_pad: int | None = None,
    ch_map: list[int] | None = None,
    silu_mode: str = "pc",
    s_pre: torch.Tensor | None = None,
    z_pre: torch.Tensor | None = None,
) -> list[bytes]:
    """Pack 5x5 DW ConvBNAct as 3-part dw5x5_part [weights, params, pad_codes]."""
    assert silu_mode in ("pc", "g32_u8", "g16_u7", "g32_u7")
    _, codes_raw, s_w_raw = quantize_dw_conv(mod, s_in.float(), stat.get("H"), method="gptq")
    bias_np = mod.bias.detach().double().cpu().numpy() if mod.bias is not None else np.zeros(mod.out_channels, dtype=np.float64)
    return pack_dw_weights_and_params(
        codes_raw.numpy(),
        s_w_raw.double().cpu().numpy(),
        bias_np,
        z_in.double().cpu().numpy(),
        s_post.double().cpu().numpy(),
        z_post.double().cpu().numpy(),
        kernel_size=5,
        act_mode=silu_mode,
        s_pre=s_pre.double().cpu().numpy() if s_pre is not None else None,
        z_pre=z_pre.double().cpu().numpy() if z_pre is not None else None,
        act="silu",
        ch_pad=ch_pad,
        ch_map=ch_map,
    )


def pack_u8_add_params(
    s_a: torch.Tensor,
    z_a: torch.Tensor,
    s_b: torch.Tensor,
    z_b: torch.Tensor,
    s_out: torch.Tensor,
    z_out: torch.Tensor,
) -> bytes:
    """Pack per-channel 5-op HVX native-quad unsigned integer add params (512 B / 32 ch) for ReLU residual add."""
    s_a, z_a = s_a.double().cpu(), z_a.double().cpu()
    s_b, z_b = s_b.double().cpu(), z_b.double().cpu()
    s_out, z_out = s_out.double().cpu(), z_out.double().cpu()
    dead = s_out < DEAD_SCALE
    safe_so = torch.where(dead, torch.ones_like(s_out), s_out)
    ma = torch.where(dead, torch.zeros_like(s_a), s_a / safe_so).numpy()
    mb = torch.where(dead, torch.zeros_like(s_b), s_b / safe_so).numpy()
    b = torch.where(dead, z_out, (-(z_a * s_a + z_b * s_b)) / safe_so + z_out).numpy()
    c = len(ma)
    assert c % 32 == 0
    ma_u8 = np.zeros(c, dtype=np.uint8)
    mb_u8 = np.zeros(c, dtype=np.uint8)
    bneg_u16 = np.zeros(c, dtype=np.uint16)
    shift_u8 = np.zeros(c, dtype=np.uint8)
    for i in range(c):
        best_s = 0
        for s in range(7, -1, -1):
            sc = float(1 << s)
            aq = int(round(ma[i] * sc))
            bq = int(round(mb[i] * sc))
            bn = int(round(max(0.0, -b[i]) * sc))
            if aq <= 255 and bq <= 255 and 255 * (aq + bq) <= 65535 and bn <= 65535:
                best_s = s
                break
        sc = float(1 << best_s)
        ma_u8[i] = int(round(ma[i] * sc))
        mb_u8[i] = int(round(mb[i] * sc))
        bneg_u16[i] = int(round(max(0.0, -b[i]) * sc))
        shift_u8[i] = best_s
    chunks = []
    for cb in range(0, c, 32):
        chunks.append(np.ascontiguousarray(np.repeat(ma_u8[cb : cb + 32], 4), dtype=np.uint8).tobytes())
        chunks.append(np.ascontiguousarray(np.repeat(mb_u8[cb : cb + 32], 4), dtype=np.uint8).tobytes())
        chunks.append(np.ascontiguousarray(np.repeat(bneg_u16[cb : cb + 32], 2), dtype="<u2").tobytes())
        chunks.append(np.ascontiguousarray(np.repeat(shift_u8[cb : cb + 32], 4), dtype=np.uint8).tobytes())
    return b"".join(chunks)


@torch.no_grad()
def pack_signed_add_bytes(
    s_a: torch.Tensor,
    z_a: torch.Tensor,
    s_b: torch.Tensor,
    z_b: torch.Tensor,
    s_out: torch.Tensor,
    z_out: torch.Tensor,
    ch_pad: int | None = None,
    ch_map: list[int] | None = None,
) -> bytes:
    """Pack per-channel 7-op HVX native-quad signed integer add (640 B / 32 ch) for ResAddPipe."""
    c = len(s_a)
    cmap = list(range(c)) if ch_map is None else ch_map
    assert len(cmap) == c
    c_p = ch_pad if ch_pad is not None else (((max(cmap) + 32) // 32) * 32)

    def _pad(t: torch.Tensor, fill: float = 0.0) -> torch.Tensor:
        out = torch.full((c_p,), fill, dtype=torch.float64)
        src = t.double().cpu()
        for si, di in enumerate(cmap):
            out[di] = src[si]
        return out

    active = torch.zeros(c_p, dtype=torch.bool)
    for di in cmap:
        active[di] = True

    sa, za = _pad(s_a), _pad(z_a)
    sb, zb = _pad(s_b), _pad(z_b)
    so, zo = _pad(s_out), _pad(z_out)
    dead = (~active) | (so < DEAD_SCALE)
    safe_so = torch.where(dead, torch.ones_like(so), so)
    ma = torch.where(dead, torch.zeros_like(sa), sa / safe_so).numpy()
    mb = torch.where(dead, torch.zeros_like(sb), sb / safe_so).numpy()
    b = torch.where(dead, zo, (-(za * sa + zb * sb)) / safe_so + zo).numpy()

    ma_u8 = np.zeros(c_p, dtype=np.uint8)
    mb_u8 = np.zeros(c_p, dtype=np.uint8)
    bpos_u16 = np.zeros(c_p, dtype=np.uint16)
    bneg_u16 = np.zeros(c_p, dtype=np.uint16)
    shift_u8 = np.zeros(c_p, dtype=np.uint8)
    for i in range(c_p):
        best_s = -1
        for s in range(7, -1, -1):
            sc = float(1 << s)
            aq = int(round(ma[i] * sc))
            bq = int(round(mb[i] * sc))
            bp = int(round(max(0.0, b[i]) * sc))
            bn = int(round(max(0.0, -b[i]) * sc))
            if aq <= 255 and bq <= 255 and 255 * (aq + bq) + bp <= 65535 and bn <= 65535:
                best_s = s
                break
        assert best_s >= 0, f"signed add overflow at ch {i}: ma={ma[i]} mb={mb[i]} b={b[i]}"
        sc = float(1 << best_s)
        ma_u8[i] = int(round(ma[i] * sc))
        mb_u8[i] = int(round(mb[i] * sc))
        bpos_u16[i] = int(round(max(0.0, b[i]) * sc))
        bneg_u16[i] = int(round(max(0.0, -b[i]) * sc))
        shift_u8[i] = best_s

    chunks = []
    for cb in range(0, c_p, 32):
        chunks.append(np.ascontiguousarray(np.repeat(ma_u8[cb : cb + 32], 4), dtype=np.uint8).tobytes())
        chunks.append(np.ascontiguousarray(np.repeat(mb_u8[cb : cb + 32], 4), dtype=np.uint8).tobytes())
        chunks.append(np.ascontiguousarray(np.repeat(bpos_u16[cb : cb + 32], 2), dtype="<u2").tobytes())
        chunks.append(np.ascontiguousarray(np.repeat(bneg_u16[cb : cb + 32], 2), dtype="<u2").tobytes())
        chunks.append(np.ascontiguousarray(np.repeat(shift_u8[cb : cb + 32], 4), dtype=np.uint8).tobytes())
    return b"".join(chunks)


def pack_signed_add(
    s_a: torch.Tensor,
    z_a: torch.Tensor,
    s_b: torch.Tensor,
    z_b: torch.Tensor,
    s_out: torch.Tensor,
    z_out: torch.Tensor,
    ch_pad: int | None = None,
    ch_map: list[int] | None = None,
) -> list[bytes]:
    return [pack_signed_add_bytes(s_a, z_a, s_b, z_b, s_out, z_out, ch_pad=ch_pad, ch_map=ch_map)]


@torch.no_grad()
def pack_channel_attention(
    fc_mod: nn.Conv2d,
    s_in: torch.Tensor,
    z_in: torch.Tensor,
    s_out: torch.Tensor,
    z_out: torch.Tensor,
    ch_pad: int | None = None,
    ch_map: list[int] | None = None,
) -> list[bytes]:
    """Pack ChannelAttention as 4-part ca_part [fc_w_fp16, fc_b_fp32, in_q, out_q]."""
    c = fc_mod.out_channels
    c_p = ch_pad if ch_pad is not None else c
    idx = list(range(c)) if ch_map is None else ch_map
    assert len(idx) == c and c_p % 64 == 0

    w_src = fc_mod.weight.detach().float().cpu().reshape(c, c).numpy()
    b_src = fc_mod.bias.detach().float().cpu().reshape(c).numpy()
    w_pad = np.zeros((c_p, c_p), dtype=np.float16)
    b_pad = np.zeros(c_p, dtype=np.float32)
    for i_s, i_d in enumerate(idx):
        b_pad[i_d] = b_src[i_s]
        for j_s, j_d in enumerate(idx):
            w_pad[i_d, j_d] = np.float16(w_src[i_s, j_s])

    s_in_p = np.zeros(c_p, dtype=np.float32)
    z_in_p = np.zeros(c_p, dtype=np.float32)
    inv_so_p = np.zeros(c_p, dtype=np.float32)
    z_out_p = np.zeros(c_p, dtype=np.float32)

    si_np = s_in.double().cpu().numpy()
    zi_np = z_in.double().cpu().round().clamp(0, 255).numpy()
    so_np = s_out.double().cpu().numpy()
    zo_np = z_out.double().cpu().round().clamp(0, 255).numpy()
    for i_s, i_d in enumerate(idx):
        s_in_p[i_d] = float(si_np[i_s])
        z_in_p[i_d] = float(zi_np[i_s])
        inv_so_p[i_d] = 0.0 if so_np[i_s] < DEAD_SCALE else float(1.0 / so_np[i_s])
        z_out_p[i_d] = float(zo_np[i_s])

    in_q = cat_f32(s_in_p, z_in_p)
    out_q = cat_f32(inv_so_p, z_out_p)
    return [np.ascontiguousarray(w_pad, dtype="<f2").tobytes(), b_pad.tobytes(), in_q.tobytes(), out_q.tobytes()]


def pack_u8_mul_params(
    s_a: torch.Tensor,
    z_a: torch.Tensor,
    s_b: torch.Tensor,
    z_b: torch.Tensor,
    s_out: torch.Tensor,
    z_out: torch.Tensor,
    ch_pad: int | None = None,
    ch_map: list[int] | None = None,
) -> bytes:
    """Pack balanced FP16 quantized multiply params (1024 B / 32 ch) for MulPipe and MulChannelPipe."""
    c = len(s_a)
    cmap = list(range(c)) if ch_map is None else ch_map
    assert len(cmap) == c
    c_p = ch_pad if ch_pad is not None else (((max(cmap) + 32) // 32) * 32)

    def _pad(t: torch.Tensor, fill: float = 0.0) -> np.ndarray:
        out = np.full((c_p,), fill, dtype=np.float64)
        src = t.double().cpu().numpy()
        for si, di in enumerate(cmap):
            out[di] = src[si]
        return out

    active = np.zeros(c_p, dtype=bool)
    for di in cmap:
        active[di] = True

    sa, za = _pad(s_a), _pad(z_a)
    sb, zb = _pad(s_b), _pad(z_b)
    so, zo = _pad(s_out), _pad(z_out)
    dead = (~active) | (so < DEAD_SCALE)
    safe_so = np.where(dead, 1.0, so)
    ratio = np.where(dead, 0.0, (sa * sb) / safe_so)
    alpha = np.sqrt(np.maximum(ratio, 0.0))
    ba = -za * alpha
    bb = -zb * alpha
    zout = np.where(dead, 0.0, zo)

    chunks = []
    for cb in range(0, c_p, 32):
        for arr in (alpha, ba, bb, zout):
            lo = np.repeat(arr[cb : cb + 16], 4).astype("<f2")
            hi = np.repeat(arr[cb + 16 : cb + 32], 4).astype("<f2")
            chunks.append(np.ascontiguousarray(lo).tobytes())
            chunks.append(np.ascontiguousarray(hi).tobytes())
    out = b"".join(chunks)
    assert len(out) == (c_p // 32) * 1024
    return out


def pack_dw_weights_and_params(
    codes_raw: np.ndarray,
    s_w_raw: np.ndarray,
    bias_raw: np.ndarray,
    z_in_raw: np.ndarray,
    s_out: np.ndarray,
    z_out: np.ndarray,
    kernel_size: int,
    act_mode: str = "none",
    s_pre: np.ndarray | None = None,
    z_pre: np.ndarray | None = None,
    act: str | Callable[[np.ndarray], np.ndarray] = "silu",
    ch_pad: int | None = None,
    ch_map: list[int] | None = None,
) -> list[bytes]:
    """Pack DW3x3 (384 B/CB), DW5x5 (1280 B/CB), or DW7x7 (1792 B/CB) weights + params + quad pad_codes."""
    assert kernel_size in (3, 5, 7)
    assert act_mode in ("none", "pc", "g32_u8", "g16_u7", "g32_u7")
    k2 = kernel_size * kernel_size
    c = codes_raw.shape[0]
    cmap = list(range(c)) if ch_map is None else ch_map
    assert len(cmap) == c
    c_p = ch_pad if ch_pad is not None else (((max(cmap) + 32) // 32) * 32)

    codes_4d = np.asarray(codes_raw, dtype=np.int8).reshape(c, kernel_size, kernel_size)
    codes_np = np.zeros((c_p, kernel_size, kernel_size), dtype=np.int8)
    s_w = np.zeros(c_p, dtype=np.float64)
    bias = np.zeros(c_p, dtype=np.float64)
    z_in_np = np.zeros(c_p, dtype=np.float64)
    s_out_np = np.ones(c_p, dtype=np.float64)
    z_out_np = np.zeros(c_p, dtype=np.float64)
    active = np.zeros(c_p, dtype=bool)

    sw_src = np.asarray(s_w_raw, dtype=np.float64)
    b_src = np.asarray(bias_raw, dtype=np.float64)
    zi_src = np.clip(np.round(np.asarray(z_in_raw, dtype=np.float64)), 0, 255)
    so_src = np.maximum(np.asarray(s_out, dtype=np.float64), DEAD_SCALE)
    zo_src = np.clip(np.round(np.asarray(z_out, dtype=np.float64)), 0, 255)

    for si, di in enumerate(cmap):
        codes_np[di] = codes_4d[si]
        s_w[di] = sw_src[si]
        bias[di] = b_src[si]
        z_in_np[di] = zi_src[si]
        s_out_np[di] = so_src[si]
        z_out_np[di] = zo_src[si]
        active[di] = True

    zero_w = ~(codes_np.reshape(c_p, k2).any(axis=1)) | (s_w < DEAD_SCALE)
    s_w_eff = np.where(zero_w, 0.0, s_w)
    b_eff = bias - z_in_np * s_w_eff * codes_np.reshape(c_p, k2).astype(np.float64).sum(axis=1)
    dead = (~active) | (s_out_np < DEAD_SCALE)

    w_chunks = []
    for cb in range(0, c_p, 32):
        sub = codes_np[cb : cb + 32]
        if kernel_size == 3:
            for dy in range(3):
                v = np.zeros((32, 4), dtype=np.int8)
                v[:, :3] = sub[:, dy, :3]
                w_chunks.append(v.tobytes())
        elif kernel_size == 5:
            for dy in range(5):
                w_chunks.append(np.ascontiguousarray(sub[:, dy, :4], dtype=np.int8).tobytes())
            w_chunks.append(np.ascontiguousarray(sub[:, :4, 4], dtype=np.int8).tobytes())
            for p in range(4):
                v = np.zeros((32, 4), dtype=np.int8)
                v[:, p] = sub[:, 4, 4]
                w_chunks.append(v.tobytes())
        else:
            for dy in range(7):
                w_chunks.append(np.ascontiguousarray(sub[:, dy, :4], dtype=np.int8).tobytes())
                vb = np.zeros((32, 4), dtype=np.int8)
                vb[:, :3] = sub[:, dy, 4:7]
                w_chunks.append(vb.tobytes())
    w_bytes = b"".join(w_chunks)

    if act_mode == "none":
        safe_so = np.where(dead, 1.0, s_out_np)
        so_v = np.where(dead, 0.0, s_w_eff / safe_so)
        bo_v = np.where(dead, z_out_np + 0.5, b_eff / safe_so + z_out_np + 0.5)
        p_chunks = []
        for cb in range(0, c_p, 32):
            p_chunks.append(np.ascontiguousarray(so_v[cb : cb + 32], dtype="<f4").tobytes())
            p_chunks.append(np.ascontiguousarray(bo_v[cb : cb + 32], dtype="<f4").tobytes())
        p_bytes = b"".join(p_chunks)
    elif act_mode == "pc":
        safe_sp = np.where(dead, 1.0, s_out_np)
        s_idx = np.where(dead, 0.0, s_w_eff * SILU_LUT_SCALE)
        b_idx = np.where(dead, SILU_LUT_MID + 0.5, b_eff * SILU_LUT_SCALE + (SILU_LUT_MID + 0.5))
        s_o = np.where(dead, 0.0, (s_w_eff / safe_sp) / 255.0)
        b_o = np.where(dead, 0.0, (b_eff / safe_sp) / 255.0)
        p_chunks = []
        for cb in range(0, c_p, 32):
            for arr in (s_idx, b_idx, s_o, b_o):
                p_chunks.append(np.ascontiguousarray(arr[cb : cb + 32], dtype="<f4").tobytes())
            zp_dup = np.concatenate([z_out_np[cb : cb + 32], z_out_np[cb : cb + 32]]).astype("<f2")
            p_chunks.append(np.ascontiguousarray(zp_dup).tobytes())
        p_bytes = b"".join(p_chunks)
    else:
        assert s_pre is not None and z_pre is not None
        sp_src = np.asarray(s_pre, dtype=np.float64)
        zp_src = np.asarray(z_pre, dtype=np.float64)
        s_pre_np = np.ones(c_p, dtype=np.float64)
        z_pre_np = np.zeros(c_p, dtype=np.float64)
        for si, di in enumerate(cmap):
            s_pre_np[di] = sp_src[si]
            z_pre_np[di] = zp_src[si]
        safe_sp = np.where(dead, 1.0, np.maximum(s_pre_np, 1e-7))
        s_pre_v = np.where(dead, 0.0, s_w_eff / safe_sp)
        b_pre_v = np.where(dead, z_pre_np + 0.5, b_eff / safe_sp + z_pre_np + 0.5)
        lut_all = pack_unary_vlut(
            torch.from_numpy(s_pre_np),
            torch.from_numpy(z_pre_np),
            torch.from_numpy(s_out_np),
            torch.from_numpy(z_out_np),
            act_mode,
            torch.from_numpy(active),
            act=act,
        )
        lut_cb_bytes = 128 if act_mode == "g32_u7" else 256
        p_chunks = []
        for cb_idx, cb in enumerate(range(0, c_p, 32)):
            p_chunks.append(np.ascontiguousarray(s_pre_v[cb : cb + 32], dtype="<f4").tobytes())
            p_chunks.append(np.ascontiguousarray(b_pre_v[cb : cb + 32], dtype="<f4").tobytes())
            p_chunks.append(lut_all[cb_idx * lut_cb_bytes : (cb_idx + 1) * lut_cb_bytes])
        p_bytes = b"".join(p_chunks)

    pad_bytes = pack_pad_codes_quad(z_in_np.astype(np.uint8))
    return [w_bytes, p_bytes, pad_bytes]


def pack_grouped_sat_conv(
    codes_raw: np.ndarray,
    s_w_raw: np.ndarray,
    bias_raw: np.ndarray,
    z_in_raw: np.ndarray,
    s_out: np.ndarray,
    z_out: np.ndarray,
    groups: int = 1,
) -> tuple[bytes, bytes, bytes]:
    """Pack dense or grouped (group_width % 32 == 0) conv weights [Co, Ci/G, Kh, Kw] into compact HMX sat.ub streams."""
    w4 = np.asarray(codes_raw, dtype=np.int8)
    co, ci_g, kh, kw = w4.shape
    taps = kh * kw
    assert co % groups == 0 and (co // groups) % 32 == 0
    assert ci_g % 32 == 0 or (groups == 1 and ci_g == 3)
    co_g = co // groups
    ci_g_pad = ((ci_g + 31) // 32) * 32 if groups > 1 else (3 if ci_g == 3 else ((ci_g + 31) // 32) * 32)
    z_in = np.clip(np.round(np.asarray(z_in_raw, dtype=np.float64)), 0, 255).astype(np.int64)
    s_w = np.asarray(s_w_raw, dtype=np.float64)
    bias = np.asarray(bias_raw, dtype=np.float64)
    so = np.maximum(np.asarray(s_out, dtype=np.float64), DEAD_SCALE)
    zo = np.clip(np.round(np.asarray(z_out, dtype=np.float64)), 0, 255)

    w_parts, b_parts = [], []
    for g in range(groups):
        c0, c1 = g * co_g, (g + 1) * co_g
        i0, i1 = g * ci_g, (g + 1) * ci_g
        wg = w4[c0:c1].reshape(co_g, ci_g, taps)
        if ci_g_pad != ci_g:
            wp = np.zeros((co_g, ci_g_pad, taps), dtype=np.int8)
            wp[:, :ci_g, :] = wg
            wg = wp
            zi_g = np.zeros(ci_g_pad, dtype=np.int64)
            zi_g[:ci_g] = z_in[i0:i1]
        else:
            zi_g = z_in[i0:i1]
        codes_tm = np.ascontiguousarray(wg.transpose(0, 2, 1).reshape(co_g, taps * ci_g_pad))
        zi_tm = np.tile(zi_g, taps) if taps > 1 else zi_g
        m = (s_w[c0:c1] / so[c0:c1]).astype(np.float32)
        b = (bias[c0:c1] / so[c0:c1] + zo[c0:c1] + 0.5).astype(np.float32)
        base = convolution_int8_stream(codes_tm, u8=(m, b), zero_point=zi_tm)
        b_parts.append(cnn_output_blocks(base, taps * ci_g_pad, co_g))
        w_parts.append(pack_compact_int8_weights(base, taps * ci_g_pad, co_g))
    pad_bytes = pack_pad_codes_quad(z_in.astype(np.uint8)) if (z_in.size % 32 == 0) else b""
    return b"".join(w_parts), b"".join(b_parts), pad_bytes


def pack_dw_hmx_weights(
    codes_raw: np.ndarray,
    s_w_raw: np.ndarray,
    bias_raw: np.ndarray,
    z_in_raw: np.ndarray,
    s_out: np.ndarray,
    z_out: np.ndarray,
) -> tuple[bytes, bytes, bytes]:
    """Pack depthwise [C, 1, K, K] (C % 32 == 0) as block-diagonal groups=C/32 HMX sat.ub streams."""
    w = np.asarray(codes_raw, dtype=np.int8)
    c, one, kh, kw = w.shape
    assert one == 1 and c % 32 == 0
    diag = np.zeros((c, 32, kh, kw), dtype=np.int8)
    idx = np.arange(c)
    diag[idx, idx % 32, :, :] = w[:, 0, :, :]
    return pack_grouped_sat_conv(diag, s_w_raw, bias_raw, z_in_raw, s_out, z_out, groups=c // 32)


def pack_dw7x7_toeplitz_hmx(
    codes_raw: np.ndarray,
    s_w_raw: np.ndarray,
    bias_raw: np.ndarray,
    z_in_raw: np.ndarray,
    s_out: np.ndarray,
    z_out: np.ndarray,
) -> tuple[bytes, bytes, bytes]:
    """Pack 7x7 depthwise [C, 1, 7, 7] (C % 32 == 0, 32x32 spatial) as Toeplitz HMX templates + sat.ub bias blocks."""
    w = np.asarray(codes_raw, dtype=np.int8)
    c, one, kh, kw = w.shape
    assert one == 1 and kh == 7 and kw == 7 and c % 32 == 0
    z_in = np.clip(np.round(np.asarray(z_in_raw, dtype=np.float64)), 0, 255).astype(np.int64)
    s_w = np.asarray(s_w_raw, dtype=np.float64)
    bias = np.asarray(bias_raw, dtype=np.float64)
    so = np.maximum(np.asarray(s_out, dtype=np.float64), DEAD_SCALE)
    zo = np.clip(np.round(np.asarray(z_out, dtype=np.float64)), 0, 255)

    templates = np.zeros((c, 7, 64), dtype=np.int8)
    b_parts: list[bytes] = []
    for ch in range(c):
        w7 = np.zeros((32, 7, 32), dtype=np.int8)
        for dy in range(7):
            row_w = w[ch, 0, dy]
            for j in range(10):
                for lane in range(4):
                    idx = 6 - j + lane
                    if 0 <= idx < 7:
                        templates[ch, dy, 4 * j + lane] = row_w[idx]
            for x_out in range(32):
                for dx in range(7):
                    x_in = x_out + dx - 3
                    if 0 <= x_in < 32:
                        w7[x_out, dy, x_in] = row_w[dx]
        w_flat = np.ascontiguousarray(w7.reshape(32, 224))
        m = np.full(32, float(s_w[ch] / so[ch]), dtype=np.float32)
        b = np.full(32, float(bias[ch] / so[ch] + zo[ch] + 0.5), dtype=np.float32)
        zp_vec = np.full(224, int(z_in[ch]), dtype=np.int64)
        base = convolution_int8_stream(w_flat, u8=(m, b), zero_point=zp_vec)
        b_parts.append(cnn_output_blocks(base, 224, 32))

    pad_bytes = pack_pad_codes_quad(z_in.astype(np.uint8))
    return templates.tobytes(), b"".join(b_parts), pad_bytes


def pack_fast_add_params(z_a: np.ndarray | torch.Tensor) -> bytes:
    """Pack matched-scale residual add zero points z_a [C] (128 B / 32 ch)."""
    za = np.clip(np.round(np.asarray(z_a, dtype=np.float64)), 0, 255).astype(np.uint8)
    return pack_pad_codes_quad(za)


def pack_fast_add_two_zp_params(z_a: np.ndarray | torch.Tensor, z_r: np.ndarray | torch.Tensor) -> bytes:
    """Pack matched-scale ReLU residual add zero points (z_a, z_r) [C] (256 B / 32 ch)."""
    za = np.clip(np.round(np.asarray(z_a, dtype=np.float64)), 0, 255).astype(np.uint8)
    zr = np.clip(np.round(np.asarray(z_r, dtype=np.float64)), 0, 255).astype(np.uint8)
    assert za.size == zr.size and za.size % 32 == 0
    chunks: list[bytes] = []
    for cb in range(0, za.size, 32):
        chunks.append(pack_pad_codes_quad(za[cb : cb + 32]))
        chunks.append(pack_pad_codes_quad(zr[cb : cb + 32]))
    return b"".join(chunks)


def conv_transpose_2x2_s2_to_conv1x1(weight: torch.Tensor, bias: torch.Tensor | None = None) -> nn.Conv2d:
    """Convert ConvTranspose2d(Ci, Co, k=2, s=2, p=0) into equivalent Conv2d(Ci, 4*Co_pad, k=1) for DepthToSpace2x."""
    ci, co, kh, kw = weight.shape
    assert kh == 2 and kw == 2
    co_pad = ((co + 31) // 32) * 32
    w_out = torch.zeros((4 * co_pad, ci, 1, 1), dtype=weight.dtype, device=weight.device)
    b_out = torch.zeros((4 * co_pad,), dtype=weight.dtype, device=weight.device)
    for dy in range(2):
        for dx in range(2):
            ph = dy * 2 + dx
            w_out[ph * co_pad : ph * co_pad + co, :, 0, 0] = weight[:, :, dy, dx].transpose(0, 1)
            if bias is not None:
                b_out[ph * co_pad : ph * co_pad + co] = bias
    conv = nn.Conv2d(ci, 4 * co_pad, kernel_size=1, bias=True)
    with torch.no_grad():
        conv.weight.copy_(w_out)
        conv.bias.copy_(b_out)
    return conv


def conv_transpose_4x4_s2_to_conv3x3(weight: torch.Tensor, bias: torch.Tensor | None = None) -> nn.Conv2d:
    """Convert ConvTranspose2d(Ci, Co, k=4, s=2, p=1) into equivalent Conv2d(Ci, 4*Co_pad, k=3, p=1) for DepthToSpace2x."""
    ci, co, kh, kw = weight.shape
    assert kh == 4 and kw == 4
    co_pad = ((co + 31) // 32) * 32
    w_out = torch.zeros((4 * co_pad, ci, 3, 3), dtype=weight.dtype, device=weight.device)
    b_out = torch.zeros((4 * co_pad,), dtype=weight.dtype, device=weight.device)
    y_map = {0: [(0, 3), (1, 1)], 1: [(1, 2), (2, 0)]}
    x_map = {0: [(0, 3), (1, 1)], 1: [(1, 2), (2, 0)]}
    for dy in range(2):
        for dx in range(2):
            ph = dy * 2 + dx
            for ty, ky in y_map[dy]:
                for tx, kx in x_map[dx]:
                    w_out[ph * co_pad : ph * co_pad + co, :, ty, tx] = weight[:, :, ky, kx].transpose(0, 1)
            if bias is not None:
                b_out[ph * co_pad : ph * co_pad + co] = bias
    conv = nn.Conv2d(ci, 4 * co_pad, kernel_size=3, padding=1, bias=True)
    with torch.no_grad():
        conv.weight.copy_(w_out)
        conv.bias.copy_(b_out)
    return conv
