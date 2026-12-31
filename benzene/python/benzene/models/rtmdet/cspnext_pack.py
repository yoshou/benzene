"""Shared binary weight/parameter packers for CSPNeXt DSP modules (RTMDet & RTMPose).

Every packer matches the exact binary layout consumed by:
  - benzene/include/benzene/protocol.h (namespace benzene::protocol::cspnext)
  - benzene/dsp/models/modules/cspnext/ops.h
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from benzene.kernels.convolution_int8 import cnn_output_blocks, convolution_int8_stream
from benzene.models.vggt.convolution_quantization import taps, weight_matrix
from benzene.quantization import FORMATS, activation_quantizer, gptq, int8_weight_codes

from .cspnext import IMAGENET_RGB_MEAN, IMAGENET_RGB_STD
from .recipes import quantize_dw_conv, silu_post_quantizer_group32_mse

DEAD_SCALE = 1e-9
SILU_LUT_RMAX = 8.0
SILU_LUT_MID = 63.5
SILU_LUT_SCALE = SILU_LUT_MID / SILU_LUT_RMAX  # 7.9375 (128-entry vlut32, 4 ops!)
SILU_FP16_MAX_RATIO = 200.0
SILU_MIN_POST_SCALE = 1e-4


def f32(t: torch.Tensor | np.ndarray) -> np.ndarray:
    if isinstance(t, torch.Tensor):
        t = t.detach().cpu().float().numpy()
    return np.ascontiguousarray(t, dtype=np.float32)


def cat_f32(*arrs) -> np.ndarray:
    return np.ascontiguousarray(np.concatenate([f32(a).reshape(-1) for a in arrs]), dtype=np.float32)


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
        # Keep zero-point anchored at 0 when widening scale on tiny/dead channels
        old_lo = -z * s
        s = torch.where(need, min_s, s)
        z = torch.where(need, (-old_lo / s).round().clamp(0.0, 255.0), z)
    return s, z


def quantizer_from_stat(stat: dict, signed: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    s, z = activation_quantizer(stat, "mse", "channel", signed=signed)
    return s.double().cpu(), z.double().cpu().round().clamp(0.0, 255.0)


def silu_post_from_out_stat(out_stat: dict) -> tuple[torch.Tensor, torch.Tensor]:
    s, z = silu_post_quantizer_group32_mse(out_stat, group_size=1)
    return s.double().cpu(), z.double().cpu().round().clamp(0.0, 255.0)


@torch.no_grad()
def pack_silu_pc_hf(
    s_pre: torch.Tensor,
    z_pre: torch.Tensor,
    s_post: torch.Tensor,
    z_post: torch.Tensor,
    dead: torch.Tensor | None = None,
) -> bytes:
    """Pack per-channel FP16 + universal 128-entry vlut32-sigmoid params (10 FP16 HVX vecs = 1280 B / 32 ch).

    For each channel:
      idx = clamp(round(q * s_idx + b_idx), 0, 127)       where x = (q - z_pre) * s_pre in [-8, +8]
      sig = kSigmoidLut128[idx] in [0..255]               (~ 255 * sigmoid(x))
      y   = round(clamp((q * s_out + b_out) * sig + z_post, 0, 255))
    """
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


def pack_pad_codes_quad(z_in_pad: np.ndarray) -> bytes:
    """Pack per-channel uint8 zero-points into native-quad 128B vectors (4x repeated per channel)."""
    z = np.asarray(z_in_pad, dtype=np.uint8).reshape(-1)
    assert z.size % 32 == 0
    return np.ascontiguousarray(np.repeat(z, 4), dtype=np.uint8).tobytes()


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
    t = taps(mod)
    w = weight_matrix(mod).double().cpu()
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
    is_stem0: bool = False,
) -> list[bytes]:
    """Pack ConvBNAct as 4-part cspnext::sat_conv_part [weights, out_blocks, silu_pc_aux, pad_codes]."""
    codes_raw, s_w_raw = _gptq_conv_cached(name, mod, stat, s_in, device, out_dir)
    co, ci, kh, kw = mod.weight.shape
    taps_n = kh * kw
    bias_raw = mod.bias.detach().double().cpu().clone() if mod.bias is not None else torch.zeros(co, dtype=torch.float64)

    if is_stem0:
        # Absorb sub-integer RGB mean delta (round(mean) - mean) / std into stem.0 bias
        delta = torch.tensor(
            [(round(m) - m) / s for m, s in zip(IMAGENET_RGB_MEAN, IMAGENET_RGB_STD)], dtype=torch.float64
        )
        w64 = mod.weight.detach().double().cpu()
        bias_raw = bias_raw + (w64 * delta.reshape(1, 3, 1, 1)).sum(dim=(1, 2, 3))

    co_p = out_pad if out_pad is not None else (((co + 31) // 32) * 32)
    ci_p = in_pad if in_pad is not None else (ci if is_stem0 else (((ci + 31) // 32) * 32))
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
    # Only inactive (padding) channels are dead; active zero_w channels still emit constant SiLU(bias)!
    dead = ~active_mask
    s_w_active = torch.where(dead | zero_w, torch.zeros_like(s_w), s_w)

    # For active zero_w channels, encode constant bias exactly at q_pre = 128 +- 100 (zero rounding error!)
    is_const = active_mask & zero_w
    const_sp = torch.where(bias.abs() > 1e-4, bias.abs() / 100.0, torch.full_like(bias, 1e-3))
    s_pre_d = torch.where(is_const, const_sp, s_pre_d)
    z_pre_d = torch.where(is_const, torch.full_like(z_pre_d, 128.0), z_pre_d)
    s_pre_d = torch.maximum(s_pre_d, s_w_active * (512.0 / 60000.0))
    safe_sp = torch.where(dead, torch.ones_like(s_pre_d), torch.maximum(s_pre_d, torch.full_like(s_pre_d, 1e-6)))

    m = torch.where(dead | zero_w, torch.zeros_like(s_w), s_w / safe_sp).float().numpy()
    b = torch.where(dead, z_pre_d + 0.5, bias / safe_sp + z_pre_d + 0.5).float().numpy()

    base_stream = convolution_int8_stream(codes_tm, u8=(m, b), zero_point=z_in_tm)
    out_blocks = cnn_output_blocks(base_stream, taps_n * ci_p, co_p)
    compact_w = pack_compact_int8_weights(base_stream, taps_n * ci_p, co_p)

    # Ensure FP16 SiLU scale ratio safety against clamped s_pre_d
    s_post_safe = torch.where(
        dead,
        torch.ones_like(s_post_d),
        torch.maximum(s_post_d, torch.maximum(torch.full_like(s_post_d, SILU_MIN_POST_SCALE), s_pre_d / SILU_FP16_MAX_RATIO)),
    )
    aux_bytes = pack_silu_pc_hf(s_pre_d, z_pre_d, s_post_safe, z_post_d, dead=dead)

    if is_stem0:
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
) -> list[bytes]:
    """Pack 5x5 DW ConvBNAct as 3-part cspnext::dw5x5_part [weights, params, pad_codes].

    vrmpy int8 weight layout (10 HVX vecs = 1280 B / cb):
      - vecs 0..4 (dy=0..4): word c = [w(c,dy,0), w(c,dy,1), w(c,dy,2), w(c,dy,3)]
      - vec 5 (col4 dy=0..3): word c = [w(c,0,4), w(c,1,4), w(c,2,4), w(c,3,4)]
      - vecs 6..9 (tap (4,4) at byte p=0..3): word c = [w(c,4,4) at byte p, 0 elsewhere]
    param layout (5 HVX vecs = 640 B / cb):
      - vec 0: s_idx (32 FP32)
      - vec 1: b_idx (32 FP32)
      - vec 2: s_out (32 FP32, divided by 255)
      - vec 3: b_out (32 FP32, divided by 255)
      - vec 4: z_post duplicated [0..31, 0..31] (64 FP16)
    """
    _, codes_raw, s_w_raw = quantize_dw_conv(mod, s_in.float(), stat.get("H"), method="gptq")
    c = mod.out_channels
    c_p = ch_pad if ch_pad is not None else (((c + 31) // 32) * 32)
    codes_np = np.zeros((c_p, 5, 5), dtype=np.int8)
    codes_np[:c] = codes_raw.numpy().reshape(c, 5, 5).astype(np.int8)

    s_w = np.zeros(c_p, dtype=np.float64)
    s_w[:c] = s_w_raw.double().cpu().numpy()
    bias = np.zeros(c_p, dtype=np.float64)
    if mod.bias is not None:
        bias[:c] = mod.bias.detach().double().cpu().numpy()
    z_in_np = np.zeros(c_p, dtype=np.float64)
    z_in_np[:c] = z_in.double().cpu().round().clamp(0, 255).numpy()
    s_post_np = np.ones(c_p, dtype=np.float64)
    s_post_np[:c] = np.maximum(s_post.double().cpu().numpy(), DEAD_SCALE)
    z_post_np = np.zeros(c_p, dtype=np.float64)
    z_post_np[:c] = z_post.double().cpu().round().clamp(0, 255).numpy()

    zero_w = ~(codes_np.reshape(c_p, 25).any(axis=1)) | (s_w < DEAD_SCALE)
    s_w_eff = np.where(zero_w, 0.0, s_w)
    b_eff = bias - z_in_np * s_w_eff * codes_np.reshape(c_p, 25).astype(np.float64).sum(axis=1)
    dead = (np.arange(c_p) >= c) | (s_post_np < DEAD_SCALE)
    safe_sp = np.where(dead, 1.0, s_post_np)
    s_idx = np.where(dead, 0.0, s_w_eff * SILU_LUT_SCALE)
    # +0.5 pre-folded into b_idx so DSP truncate_to_int32 rounds to nearest with zero extra vadd!
    b_idx = np.where(dead, SILU_LUT_MID + 0.5, b_eff * SILU_LUT_SCALE + (SILU_LUT_MID + 0.5))
    s_out = np.where(dead, 0.0, (s_w_eff / safe_sp) / 255.0)
    b_out = np.where(dead, 0.0, (b_eff / safe_sp) / 255.0)

    w_chunks = []
    for cb in range(0, c_p, 32):
        sub = codes_np[cb : cb + 32]  # [32, 5, 5]
        for dy in range(5):
            w_chunks.append(np.ascontiguousarray(sub[:, dy, :4], dtype=np.int8).tobytes())
        w_chunks.append(np.ascontiguousarray(sub[:, :4, 4], dtype=np.int8).tobytes())
        for p in range(4):
            v = np.zeros((32, 4), dtype=np.int8)
            v[:, p] = sub[:, 4, 4]
            w_chunks.append(v.tobytes())
    w_bytes = b"".join(w_chunks)
    assert len(w_bytes) == (c_p // 32) * 1280

    p_chunks = []
    for cb in range(0, c_p, 32):
        for arr in (s_idx, b_idx, s_out, b_out):
            p_chunks.append(np.ascontiguousarray(arr[cb : cb + 32], dtype="<f4").tobytes())
        zp_dup = np.concatenate([z_post_np[cb : cb + 32], z_post_np[cb : cb + 32]]).astype("<f2")
        p_chunks.append(np.ascontiguousarray(zp_dup).tobytes())
    p_bytes = b"".join(p_chunks)
    assert len(p_bytes) == (c_p // 32) * 640

    pad_bytes = pack_pad_codes_quad(z_in_np.astype(np.uint8))
    return [w_bytes, p_bytes, pad_bytes]


@torch.no_grad()
def pack_signed_add(
    s_a: torch.Tensor,
    z_a: torch.Tensor,
    s_b: torch.Tensor,
    z_b: torch.Tensor,
    s_out: torch.Tensor,
    z_out: torch.Tensor,
    ch_pad: int | None = None,
) -> list[bytes]:
    """Pack per-channel 7-op HVX native-quad signed integer add (640 B / 32 ch) for ResAddPipe."""
    c = len(s_a)
    c_p = ch_pad if ch_pad is not None else (((c + 31) // 32) * 32)

    def _pad(t: torch.Tensor, fill: float = 0.0) -> torch.Tensor:
        out = torch.full((c_p,), fill, dtype=torch.float64)
        out[:c] = t.double().cpu()
        return out

    sa, za = _pad(s_a), _pad(z_a)
    sb, zb = _pad(s_b), _pad(z_b)
    so, zo = _pad(s_out), _pad(z_out)
    dead = (torch.arange(c_p) >= c) | (so < DEAD_SCALE)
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
    return [b"".join(chunks)]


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
    """Pack ChannelAttention as 4-part cspnext::ca_part [fc_w_fp16, fc_b_fp32, in_q, out_q]."""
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
