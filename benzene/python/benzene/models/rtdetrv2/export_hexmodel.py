"""Export RT-DETRv2-R50 (Wave 2 optimized) to a benzene .hexmodel + .tab file.

Packs every blob in the exact order defined by benzene/include/benzene/protocol.h
(namespace benzene::protocol::rtdetrv2):
  - rtd.conv.0 .. rtd.conv.84       (85 static INT8 sat.ub Conv2d blobs: PResNet-50-vd + HybridEncoder + decoder.input_proj)
  - rtd.satlin.0 .. rtd.satlin.11   (12 static INT8 sat.ub Linear blobs: 6 value_proj + 6 ffn.linear1)
  - rtd.i32lin.0 .. rtd.i32lin.6    (7 static INT8->INT32 Linear blobs: enc_output.proj + 6 ffn.linear2)
  - rtd.lin.0 .. rtd.lin.51         (52 W8A8 Linear blobs with fused AIFI QK, Self QK, Cross Off+Attw)
  - rtd.aifi.meta                   (AIFI LN1/LN2, FP16 pos_embed2, P5 output quantizer)
  - rtd.dec.common                  (enc_norm, enc_bbox.2, query_pos.0, anchors, valid_mask)
  - rtd.dec.meta.0 .. rtd.dec.meta.5 (per-layer LN1/2/3, value_proj dequant, dec_bbox.2)

Usage:
  python -m benzene.models.rtdetrv2.export_hexmodel
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from benzene.kernels.convolution_int8 import cnn_output_blocks, convolution_int8_stream
from benzene.kernels.gemm_w8a8 import SLICE_SCALE, gemm_w8a8_stream, int8_codes
from benzene.model_file import Writer, pack_parts
from benzene.models.vggt.convolution_quantization import taps, weight_matrix
from benzene.quantization import FORMATS, activation_quantizer, gptq, int8_weight_codes, smooth_vector

from .calibrate import load_calibration
from .network import FP32, load_rtdetrv2
from .paths import OUT_DIR, WEIGHTS
from .recipes import STATIC_INT8_MSE, W8A8_GPTQ, quantize_module_record

DEAD_SCALE = 1e-9

# Exact ordered list of 85 static INT8 sat.ub Conv2d module names (matches protocol::rtdetrv2::kSatConvs)
SAT_CONV_NAMES: list[str] = [
    # Stem (0..2)
    "backbone.conv1.conv1_1.conv",
    "backbone.conv1.conv1_2.conv",
    "backbone.conv1.conv1_3.conv",
    # Stage 0 (3..12)
    "backbone.res_layers.0.blocks.0.branch2a.conv",
    "backbone.res_layers.0.blocks.0.branch2b.conv",
    "backbone.res_layers.0.blocks.0.branch2c.conv",
    "backbone.res_layers.0.blocks.0.short.conv",
    "backbone.res_layers.0.blocks.1.branch2a.conv",
    "backbone.res_layers.0.blocks.1.branch2b.conv",
    "backbone.res_layers.0.blocks.1.branch2c.conv",
    "backbone.res_layers.0.blocks.2.branch2a.conv",
    "backbone.res_layers.0.blocks.2.branch2b.conv",
    "backbone.res_layers.0.blocks.2.branch2c.conv",
    # Stage 1 (13..25)
    "backbone.res_layers.1.blocks.0.branch2a.conv",
    "backbone.res_layers.1.blocks.0.branch2b.conv",
    "backbone.res_layers.1.blocks.0.branch2c.conv",
    "backbone.res_layers.1.blocks.0.short.conv.conv",
    "backbone.res_layers.1.blocks.1.branch2a.conv",
    "backbone.res_layers.1.blocks.1.branch2b.conv",
    "backbone.res_layers.1.blocks.1.branch2c.conv",
    "backbone.res_layers.1.blocks.2.branch2a.conv",
    "backbone.res_layers.1.blocks.2.branch2b.conv",
    "backbone.res_layers.1.blocks.2.branch2c.conv",
    "backbone.res_layers.1.blocks.3.branch2a.conv",
    "backbone.res_layers.1.blocks.3.branch2b.conv",
    "backbone.res_layers.1.blocks.3.branch2c.conv",
    # Stage 2 (26..44)
    "backbone.res_layers.2.blocks.0.branch2a.conv",
    "backbone.res_layers.2.blocks.0.branch2b.conv",
    "backbone.res_layers.2.blocks.0.branch2c.conv",
    "backbone.res_layers.2.blocks.0.short.conv.conv",
    "backbone.res_layers.2.blocks.1.branch2a.conv",
    "backbone.res_layers.2.blocks.1.branch2b.conv",
    "backbone.res_layers.2.blocks.1.branch2c.conv",
    "backbone.res_layers.2.blocks.2.branch2a.conv",
    "backbone.res_layers.2.blocks.2.branch2b.conv",
    "backbone.res_layers.2.blocks.2.branch2c.conv",
    "backbone.res_layers.2.blocks.3.branch2a.conv",
    "backbone.res_layers.2.blocks.3.branch2b.conv",
    "backbone.res_layers.2.blocks.3.branch2c.conv",
    "backbone.res_layers.2.blocks.4.branch2a.conv",
    "backbone.res_layers.2.blocks.4.branch2b.conv",
    "backbone.res_layers.2.blocks.4.branch2c.conv",
    "backbone.res_layers.2.blocks.5.branch2a.conv",
    "backbone.res_layers.2.blocks.5.branch2b.conv",
    "backbone.res_layers.2.blocks.5.branch2c.conv",
    # Stage 3 (45..54)
    "backbone.res_layers.3.blocks.0.branch2a.conv",
    "backbone.res_layers.3.blocks.0.branch2b.conv",
    "backbone.res_layers.3.blocks.0.branch2c.conv",
    "backbone.res_layers.3.blocks.0.short.conv.conv",
    "backbone.res_layers.3.blocks.1.branch2a.conv",
    "backbone.res_layers.3.blocks.1.branch2b.conv",
    "backbone.res_layers.3.blocks.1.branch2c.conv",
    "backbone.res_layers.3.blocks.2.branch2a.conv",
    "backbone.res_layers.3.blocks.2.branch2b.conv",
    "backbone.res_layers.3.blocks.2.branch2c.conv",
    # Encoder input_proj (55..57)
    "encoder.input_proj.0.conv",
    "encoder.input_proj.1.conv",
    "encoder.input_proj.2.conv",
    # CCFF lateral_convs (58..59)
    "encoder.lateral_convs.0.conv",
    "encoder.lateral_convs.1.conv",
    # CCFF fpn_blocks.0 (60..64)
    "encoder.fpn_blocks.0.conv1.conv",
    "encoder.fpn_blocks.0.bottlenecks.0.conv",
    "encoder.fpn_blocks.0.bottlenecks.1.conv",
    "encoder.fpn_blocks.0.bottlenecks.2.conv",
    "encoder.fpn_blocks.0.conv2.conv",
    # CCFF fpn_blocks.1 (65..69)
    "encoder.fpn_blocks.1.conv1.conv",
    "encoder.fpn_blocks.1.bottlenecks.0.conv",
    "encoder.fpn_blocks.1.bottlenecks.1.conv",
    "encoder.fpn_blocks.1.bottlenecks.2.conv",
    "encoder.fpn_blocks.1.conv2.conv",
    # CCFF downsample_convs (70..71)
    "encoder.downsample_convs.0.conv",
    "encoder.downsample_convs.1.conv",
    # CCFF pan_blocks.0 (72..76)
    "encoder.pan_blocks.0.conv1.conv",
    "encoder.pan_blocks.0.bottlenecks.0.conv",
    "encoder.pan_blocks.0.bottlenecks.1.conv",
    "encoder.pan_blocks.0.bottlenecks.2.conv",
    "encoder.pan_blocks.0.conv2.conv",
    # CCFF pan_blocks.1 (77..81)
    "encoder.pan_blocks.1.conv1.conv",
    "encoder.pan_blocks.1.bottlenecks.0.conv",
    "encoder.pan_blocks.1.bottlenecks.1.conv",
    "encoder.pan_blocks.1.bottlenecks.2.conv",
    "encoder.pan_blocks.1.conv2.conv",
    # Decoder input_proj (82..84) -> unified uint8 memory
    "decoder.input_proj.0.conv",
    "decoder.input_proj.1.conv",
    "decoder.input_proj.2.conv",
]
assert len(SAT_CONV_NAMES) == 85

# Exact ordered list of 52 W8A8 Linear specs: str (single) or (name1, name2) (fused)
W8A8_LINEAR_SPECS: list[str | tuple[str, str]] = [
    # AIFI (0..4)
    ("encoder.encoder.0.layers.0.self_attn.q_proj", "encoder.encoder.0.layers.0.self_attn.k_proj"),
    "encoder.encoder.0.layers.0.self_attn.v_proj",
    "encoder.encoder.0.layers.0.self_attn.out_proj",
    "encoder.encoder.0.layers.0.linear1",
    "encoder.encoder.0.layers.0.linear2",
    # Decoder Common (5..9)
    "decoder.enc_score_head",
    "decoder.enc_bbox_head.layers.0",
    "decoder.enc_bbox_head.layers.1",
    "decoder.query_pos_head.layers.1",
    "decoder.dec_score_head.5",
]
for _l in range(6):
    _p = f"decoder.decoder.layers.{_l}"
    W8A8_LINEAR_SPECS.extend(
        [
            (f"{_p}.self_attn.q_proj", f"{_p}.self_attn.k_proj"),
            f"{_p}.self_attn.v_proj",
            f"{_p}.self_attn.out_proj",
            (f"{_p}.cross_attn.sampling_offsets", f"{_p}.cross_attn.attention_weights"),
            f"{_p}.cross_attn.output_proj",
            f"decoder.dec_bbox_head.{_l}.layers.0",
            f"decoder.dec_bbox_head.{_l}.layers.1",
        ]
    )
assert len(W8A8_LINEAR_SPECS) == 52


def _f32(t: torch.Tensor | np.ndarray) -> np.ndarray:
    if isinstance(t, torch.Tensor):
        t = t.detach().cpu().float().numpy()
    return np.ascontiguousarray(t, dtype=np.float32)


def _cat_f32(*arrs) -> np.ndarray:
    return np.ascontiguousarray(np.concatenate([_f32(a).reshape(-1) for a in arrs]), dtype=np.float32)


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


def pack_u8_add_params(
    s_a: torch.Tensor,
    z_a: torch.Tensor,
    s_b: torch.Tensor,
    z_b: torch.Tensor,
    s_out: torch.Tensor,
    z_out: torch.Tensor,
) -> bytes:
    """Pack per-channel 5-op HVX native-quad integer add params (512 B per 32 channels) for ReLU residual add."""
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


def pack_u8_add_params_signed(
    s_a: torch.Tensor,
    z_a: torch.Tensor,
    s_b: torch.Tensor,
    z_b: torch.Tensor,
    s_out: torch.Tensor,
    z_out: torch.Tensor,
) -> bytes:
    """Pack per-channel 7-op HVX native-quad signed integer add params (640 B per 32 channels: ma, mb, bpos, bneg, shift)."""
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
    bpos_u16 = np.zeros(c, dtype=np.uint16)
    bneg_u16 = np.zeros(c, dtype=np.uint16)
    shift_u8 = np.zeros(c, dtype=np.uint8)
    for i in range(c):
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
    for cb in range(0, c, 32):
        chunks.append(np.ascontiguousarray(np.repeat(ma_u8[cb : cb + 32], 4), dtype=np.uint8).tobytes())
        chunks.append(np.ascontiguousarray(np.repeat(mb_u8[cb : cb + 32], 4), dtype=np.uint8).tobytes())
        chunks.append(np.ascontiguousarray(np.repeat(bpos_u16[cb : cb + 32], 2), dtype="<u2").tobytes())
        chunks.append(np.ascontiguousarray(np.repeat(bneg_u16[cb : cb + 32], 2), dtype="<u2").tobytes())
        chunks.append(np.ascontiguousarray(np.repeat(shift_u8[cb : cb + 32], 4), dtype=np.uint8).tobytes())
    return b"".join(chunks)


def _silu_np(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def _silu_post_quantizer_group32_mse(pre_stat: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Histogram-MSE group-32 uint8 quantizer for SiLU(x) — avoids 60x outlier inflation in CSPRepLayer SignedAdd."""
    h = pre_stat["hist"].double().cpu()
    lo = pre_stat["min"].double().cpu().clamp(max=0.0)
    hi = pre_stat["max"].double().cpu().clamp(min=0.0)
    hi = torch.where(hi <= lo, lo + 1e-6, hi)
    c, bins = h.shape
    fracs = torch.linspace(0.5 / bins, 1.0 - 0.5 / bins, bins, dtype=torch.float64)
    x_c = lo[:, None] + (hi - lo)[:, None] * fracs[None, :]
    y_c = torch.from_numpy(_silu_np(x_c.numpy()))
    g = c // 32
    s_out = torch.empty(g, dtype=torch.float64)
    z_out = torch.empty(g, dtype=torch.float64)
    for gi in range(g):
        yc = y_c[32 * gi : 32 * (gi + 1)]
        hc = h[32 * gi : 32 * (gi + 1)]
        ylo = min(float(yc.min().item()), 0.0)
        yhi = max(float(yc.max().item()), 0.0)
        best_err = float("inf")
        best_s, best_z = max((yhi - ylo) / 255.0, 1e-7), 0.0
        for alpha in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.25, 0.2, 0.15):
            al = ylo
            ah = yhi * alpha
            s = max((ah - al) / 255.0, 1e-7)
            z = max(0.0, min(255.0, float(round(-al / s))))
            q = torch.round(yc / s + z).clamp(0.0, 255.0)
            err = float((((q - z) * s - yc) ** 2 * hc).sum().item())
            if err < best_err:
                best_err = err
                best_s, best_z = s, z
        s_out[gi] = best_s
        z_out[gi] = best_z
    return s_out.repeat_interleave(32), z_out.repeat_interleave(32)


def _group_mse_quantizer(stat: dict, group_size: int = 32, signed: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """Histogram MSE quantizer sharing (s, z) per 32-channel block so HVX vlut32 applies 1 LUT per cb."""
    h = stat["hist"].double().cpu()
    lo = stat["min"].double().cpu()
    hi = stat["max"].double().cpu()
    c, bins = h.shape
    g = c // group_size
    g_lo = lo.reshape(g, group_size).min(dim=1).values
    g_hi = hi.reshape(g, group_size).max(dim=1).values
    fracs = torch.linspace(0.5 / bins, 1.0 - 0.5 / bins, bins, dtype=torch.float64)
    s_out = torch.empty(g, dtype=torch.float64)
    z_out = torch.empty(g, dtype=torch.float64)
    for gi in range(g):
        c0, c1 = gi * group_size, (gi + 1) * group_size
        lo_g = 0.0 if not signed else min(float(g_lo[gi].item()), 0.0)
        hi_g = max(float(g_hi[gi].item()), 0.0)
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
            dq = (q - z) * s
            err = float((((dq - centers) ** 2) * ch_h).sum().item())
            if err < best_err:
                best_err = err
                best_s, best_z = s, z
        s_out[gi] = best_s
        z_out[gi] = best_z
    return s_out.repeat_interleave(group_size), z_out.repeat_interleave(group_size)


def _unified_memory_mse_quantizer(out_stats: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric-alpha MSE quantizer across all 3 concatenated decoder.input_proj memory levels (128 disjoint calib imgs)."""
    names = [f"decoder.input_proj.{i}.conv" for i in range(3)]
    lo = torch.stack([out_stats[n]["min"].double().cpu() for n in names]).min(dim=0).values.clamp(max=0.0)
    hi = torch.stack([out_stats[n]["max"].double().cpu() for n in names]).max(dim=0).values.clamp(min=0.0)
    bins = out_stats[names[0]]["hist"].shape[1]
    fracs = torch.linspace(0.5 / bins, 1.0 - 0.5 / bins, bins, dtype=torch.float64)
    lvl_data = []
    for n in names:
        st = out_stats[n]
        l_i = st["min"].double().cpu().clamp(max=0.0)
        h_i = st["max"].double().cpu().clamp(min=0.0)
        h_i = torch.where(h_i <= l_i, l_i + 1e-6, h_i)
        centers = l_i[:, None] + (h_i - l_i)[:, None] * fracs[None, :]
        lvl_data.append((centers, st["hist"].double().cpu()))
    s_best = torch.empty(256, dtype=torch.float64)
    z_best = torch.empty(256, dtype=torch.float64)
    for c in range(256):
        l0, h0 = float(lo[c].item()), float(hi[c].item())
        best_e = float("inf")
        bs, bz = max((h0 - l0) / 255.0, 1e-7), 0.0
        for alpha in (1.0, 0.96, 0.92, 0.88, 0.84, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55):
            al, ah = l0 * alpha, h0 * alpha
            s = max((ah - al) / 255.0, 1e-7)
            z = max(0.0, min(255.0, float(round(-al / s))))
            e = 0.0
            for centers, hist in lvl_data:
                vc = centers[c]
                q = torch.round(vc / s + z).clamp(0.0, 255.0)
                e += float((((q - z) * s - vc) ** 2 * hist[c]).sum().item())
            if e < best_e:
                best_e, bs, bz = e, s, z
        s_best[c], z_best[c] = bs, bz
    return s_best, z_best


def _pack_silu_lut(q_pre: tuple[torch.Tensor, torch.Tensor], q_post: tuple[torch.Tensor, torch.Tensor]) -> bytes:
    """Pack 8 x 256-byte exact SiLU LUTs (2048 B total, 1 per 32-ch block) for 8-cycle HVX vlut32."""
    s_pre, z_pre = q_pre[0].double().cpu().numpy(), q_pre[1].double().cpu().numpy()
    s_post, z_post = q_post[0].double().cpu().numpy(), q_post[1].double().cpu().numpy()
    assert len(s_pre) == 256 and len(s_post) == 256
    lut = np.empty((8, 256), dtype=np.uint8)
    codes = np.arange(256, dtype=np.float64)
    for cb in range(8):
        c0 = 32 * cb
        assert np.allclose(s_pre[c0 : c0 + 32], s_pre[c0]) and np.allclose(z_pre[c0 : c0 + 32], z_pre[c0])
        assert np.allclose(s_post[c0 : c0 + 32], s_post[c0]) and np.allclose(z_post[c0 : c0 + 32], z_post[c0])
        x = (codes - z_pre[c0]) * s_pre[c0]
        y = _silu_np(x)
        q = np.clip(np.round(y / max(s_post[c0], 1e-9) + z_post[c0]), 0.0, 255.0).astype(np.uint8)
        lut[cb] = q
    return lut.tobytes()


def _quantizer_from_stat(stat: dict, signed: bool | None = None, clip: str = "mse") -> tuple[torch.Tensor, torch.Tensor]:
    if signed is None:
        signed = float(stat["min"].min().item()) < -1e-6
    s, z = activation_quantizer(stat, clip, "channel", signed)
    return s.double().cpu(), z.double().cpu()


def _mm_quantizer(stat: dict, signed: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    lo = stat["min"].double().cpu().clamp(max=0.0) if signed else torch.zeros_like(stat["min"].double().cpu())
    hi = stat["max"].double().cpu().clamp(min=0.0)
    span = (hi - lo).clamp(min=1e-6)
    s = span / 255.0
    z = (-lo / s).round().clamp(0.0, 255.0) if signed else torch.zeros_like(s)
    return s, z


def _pack_sat_conv(
    name: str,
    mod: nn.Conv2d,
    stats: dict,
    s_in: torch.Tensor,
    z_in: torch.Tensor,
    s_out: torch.Tensor,
    z_out: torch.Tensor,
    device: str,
    out_dir: Path,
    aux_bytes: bytes = b"",
    check_exact_out_scale: bool = False,
) -> list:
    """Pack a Conv2d as 4-part sat_conv_part [compact_weights, output_blocks, aux, pad_codes]."""
    rec = quantize_module_record(name, mod, stats[name], STATIC_INT8_MSE, device=device, out_dir=out_dir)
    if not torch.allclose(rec["act_scale"].double(), s_in.double(), rtol=1e-4, atol=1e-7):
        t = taps(mod)
        w = weight_matrix(mod).double().cpu()
        codes, s_w = int8_weight_codes(w, s_in.double().repeat_interleave(t), stats[name]["H"], "gptq", device)
        codes = codes.to(torch.int8).cpu()
        s_w = s_w.double().cpu()
    else:
        codes = rec["codes"].to(torch.int8).cpu()
        s_w = rec["s_w"].double().cpu()

    co, ci, kh, kw = mod.weight.shape
    taps_n = kh * kw
    codes_tm = np.ascontiguousarray(codes.numpy().reshape(co, ci, taps_n).transpose(0, 2, 1).reshape(co, taps_n * ci))
    z_in_np = z_in.round().clamp(0, 255).to(torch.int64).cpu().numpy()
    z_in_tm = np.tile(z_in_np, taps_n) if taps_n > 1 else z_in_np

    bias = mod.bias.detach().double().cpu() if mod.bias is not None else torch.zeros(co, dtype=torch.float64)
    s_out_d = s_out.double().cpu().clone()
    z_out_d = z_out.double().cpu().clone()
    zero_w = torch.from_numpy(~codes_tm.any(axis=1))
    dead = (s_out_d < DEAD_SCALE) | zero_w
    s_out_clamped = torch.maximum(s_out_d, s_w * (512.0 / 60000.0))
    if check_exact_out_scale:
        assert torch.allclose(s_out_clamped, s_out_d), f"FP16 scale clamp triggered on {name}"
    s_out_d = s_out_clamped
    safe_so = torch.where(dead, torch.ones_like(s_out_d), s_out_d)

    m = torch.where(dead, torch.zeros_like(s_w), s_w / safe_so).float().numpy()
    b = torch.where(dead, z_out_d + 0.5, bias / safe_so + z_out_d + 0.5).float().numpy()

    base_stream = convolution_int8_stream(codes_tm, u8=(m, b), zero_point=z_in_tm)
    out_blocks = cnn_output_blocks(base_stream, taps_n * ci, co)
    compact_w = pack_compact_int8_weights(base_stream, taps_n * ci, co)

    pad_len = max(128, ((ci + 127) // 128) * 128)
    pad_codes = np.zeros(pad_len, dtype=np.uint8)
    pad_codes[:ci] = z_in_np.astype(np.uint8)
    aux = aux_bytes if aux_bytes else np.zeros(32, dtype=np.float32).tobytes()
    return [compact_w, out_blocks, aux, pad_codes.tobytes()]


def _pack_sat_linear(
    name: str,
    mod: nn.Linear,
    stats: dict,
    s_in: torch.Tensor,
    z_in: torch.Tensor,
    s_out: torch.Tensor,
    z_out: torch.Tensor,
    device: str,
    aux_bytes: bytes = b"",
) -> tuple[list, torch.Tensor, torch.Tensor]:
    """Pack nn.Linear(K->N) as 3-part sat_linear_part [compact_weights, output_blocks, aux], returning actual (s_out, z_out)."""
    w = weight_matrix(mod).double().cpu()
    codes, s_w = int8_weight_codes(w, s_in.double().cpu(), stats[name]["H"], "gptq", device)
    codes_np = np.ascontiguousarray(codes.to(torch.int8).cpu().numpy())
    s_w = s_w.double().cpu()
    n, k = codes_np.shape
    assert n % 32 == 0 and k % 32 == 0

    z_in_np = z_in.round().clamp(0, 255).to(torch.int64).cpu().numpy()
    bias = mod.bias.detach().double().cpu() if mod.bias is not None else torch.zeros(n, dtype=torch.float64)
    s_out_d = s_out.double().cpu().clone()
    z_out_d = z_out.double().cpu().clone()
    zero_w = torch.from_numpy(~codes_np.any(axis=1))
    dead = (s_out_d < DEAD_SCALE) | zero_w
    s_out_d = torch.maximum(s_out_d, s_w * (512.0 / 60000.0))
    safe_so = torch.where(dead, torch.ones_like(s_out_d), s_out_d)

    m = torch.where(dead, torch.zeros_like(s_w), s_w / safe_so).float().numpy()
    b = torch.where(dead, z_out_d + 0.5, bias / safe_so + z_out_d + 0.5).float().numpy()

    base_stream = convolution_int8_stream(codes_np, u8=(m, b), zero_point=z_in_np)
    out_blocks = cnn_output_blocks(base_stream, k, n)
    compact_w = pack_compact_int8_weights(base_stream, k, n)
    aux = aux_bytes if aux_bytes else np.zeros(32, dtype=np.float32).tobytes()
    return [compact_w, out_blocks, aux], s_out_d, z_out_d


def _pack_i32_linear(
    name: str,
    mod: nn.Linear,
    stats: dict,
    s_in: torch.Tensor,
    z_in: torch.Tensor,
    device: str,
) -> list:
    """Pack nn.Linear(K->N) as 2-part i32_linear_part [kStream, kScalesBias] (uint8 input -> exact INT32 slices)."""
    w = weight_matrix(mod).double().cpu()
    codes, s_w = int8_weight_codes(w, s_in.double().cpu(), stats[name]["H"], "gptq", device)
    codes_np = np.ascontiguousarray(codes.to(torch.int8).cpu().numpy())
    n, k = codes_np.shape
    assert n % 32 == 0 and k % 32 == 0
    z_in_np = z_in.round().clamp(0, 255).to(torch.int64).cpu().numpy()
    bias = mod.bias.detach().float().cpu().numpy() if mod.bias is not None else np.zeros(n, np.float32)
    s_w_f32 = s_w.float().cpu().numpy()

    chunks = []
    for cb in range(n // 32):
        blk = codes_np[cb * 32 : (cb + 1) * 32]
        tiles = blk.reshape(32, k // 32, 8, 4).transpose(1, 2, 0, 3)
        chunks.append(np.ascontiguousarray(tiles).astype(np.int8).tobytes())
        bias2 = (-(blk.astype(np.int64) * z_in_np[None, :]).sum(1) & 0xFFFFFFFF).astype(np.uint32)
        for s in SLICE_SCALE:
            chunks.append(np.concatenate([np.full(32, s, np.uint32), bias2]).tobytes())
    return [b"".join(chunks), _cat_f32(s_w_f32, bias)]


def _pack_w8a8_linear(name: str, mod: nn.Linear, stats: dict, device: str, out_dir: Path) -> list:
    """Pack nn.Linear(K->N) as 3-part w8a8_linear_part [kStream, kScalesBias, kInvSmooth], padding N to multiple of 32."""
    rec = quantize_module_record(name, mod, stats[name], W8A8_GPTQ, device=device, out_dir=out_dir)
    codes, col_scales = int8_codes(rec)
    n, k = codes.shape
    assert k % 32 == 0, f"W8A8 Linear {name} K={k} not multiple of 32"
    n_pad = ((n + 31) // 32) * 32
    codes_pad = np.zeros((n_pad, k), dtype=np.int8)
    codes_pad[:n, :] = codes
    sc_pad = np.zeros(n_pad, dtype=np.float32)
    sc_pad[:n] = col_scales
    bias_pad = np.zeros(n_pad, dtype=np.float32)
    if mod.bias is not None:
        bias_pad[:n] = _f32(mod.bias)
    smooth = rec["smooth"]
    inv_smooth = (1.0 / smooth.float().numpy()).astype(np.float32) if smooth is not None else np.ones(k, dtype=np.float32)
    return [gemm_w8a8_stream(codes_pad), _cat_f32(sc_pad, bias_pad), np.ascontiguousarray(inv_smooth, dtype=np.float32)]


def _pack_fused_w8a8_linear(
    n1: str, mod1: nn.Linear, n2: str, mod2: nn.Linear, stats: dict, device: str
) -> list:
    """Pack two sibling nn.Linear sharing the same input as one fused W8A8 Linear [N1+N2, K]."""
    w1 = weight_matrix(mod1).float().to(device)
    w2 = weight_matrix(mod2).float().to(device)
    w_cat = torch.cat([w1, w2], dim=0)
    n, k = w_cat.shape
    assert n % 32 == 0 and k % 32 == 0
    s_ch = smooth_vector(stats[n1]["amax"].to(device), w_cat, 0.5)
    inv_s = 1.0 / s_ch
    H = stats[n1]["H"].float().to(device) * inv_s[:, None] * inv_s[None, :]
    q_w, _ = gptq(w_cat * s_ch[None, :], H, FORMATS["int8_pc"])
    q_w = q_w.cpu()
    col_scales = q_w.abs().amax(dim=1).clamp(min=1e-12) / 127.0
    codes = torch.round(q_w / col_scales[:, None]).clamp(-127, 127).to(torch.int8).numpy()
    b1 = _f32(mod1.bias) if mod1.bias is not None else np.zeros(mod1.out_features, dtype=np.float32)
    b2 = _f32(mod2.bias) if mod2.bias is not None else np.zeros(mod2.out_features, dtype=np.float32)
    bias = np.concatenate([b1, b2])
    inv_smooth = (1.0 / s_ch.cpu().float().numpy()).astype(np.float32)
    return [
        gemm_w8a8_stream(np.ascontiguousarray(codes)),
        _cat_f32(col_scales.float().numpy(), bias),
        np.ascontiguousarray(inv_smooth, dtype=np.float32),
    ]


def _pack_ln(ln: nn.LayerNorm) -> np.ndarray:
    return _cat_f32(ln.weight, ln.bias)


def _pack_fp32_linear(mod: nn.Linear, transpose_w: bool = False) -> np.ndarray:
    w = _f32(mod.weight)
    if transpose_w:
        w = np.ascontiguousarray(w.T)
    b = _f32(mod.bias) if mod.bias is not None else np.zeros(mod.out_features, dtype=np.float32)
    return _cat_f32(w, b)


@torch.no_grad()
def export_model(
    out_path: Path = OUT_DIR / "rtdetrv2_r50vd.hexmodel",
    weights_path: Path = WEIGHTS,
    device: str = "cuda:0",
    out_dir: Path = OUT_DIR,
) -> Path:
    t0 = time.time()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    net = load_rtdetrv2(weights_path, device="cpu", precision=FP32, deploy=True, fold_bn=True)
    stats, out_stats = load_calibration(out_dir / "calib.pt", device=device)

    def in_q(name: str, signed: bool | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        return _quantizer_from_stat(stats[name], signed=signed, clip="mse")

    def out_q(name: str, signed: bool = True, clip: str = "mse") -> tuple[torch.Tensor, torch.Tensor]:
        if clip == "mm":
            return _mm_quantizer(out_stats[name], signed=signed)
        return _quantizer_from_stat(out_stats[name], signed=signed, clip=clip)

    def in_q_g32(name: str, signed: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        return _group_mse_quantizer(stats[name], group_size=32, signed=signed)

    def out_q_g32(name: str, signed: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        return _group_mse_quantizer(out_stats[name], group_size=32, signed=signed)

    # Canonical shared feature quantizers across multi-consumer boundaries
    q_rgb = (torch.full((3,), 1.0 / 255.0, dtype=torch.float64), torch.zeros(3, dtype=torch.float64))
    q_s3 = in_q("backbone.res_layers.2.blocks.0.branch2a.conv", signed=False)
    q_s4 = in_q("backbone.res_layers.3.blocks.0.branch2a.conv", signed=False)
    q_s5 = in_q("encoder.input_proj.2.conv", signed=False)

    # CCFF tensors produced by vlut32 SiLU MUST use group-32 quantizers; encoder.input_proj & SignedAdd outputs stay per-channel!
    q_fpn0_cat_g32 = in_q_g32("encoder.fpn_blocks.0.conv1.conv", signed=True)
    q_fpn0_cat_pc = in_q("encoder.fpn_blocks.0.conv1.conv", signed=True)
    q_l5 = (q_fpn0_cat_g32[0][:256], q_fpn0_cat_g32[1][:256])
    q_p4 = (q_fpn0_cat_pc[0][256:], q_fpn0_cat_pc[1][256:])
    q_fpn0_cat = (torch.cat([q_l5[0], q_p4[0]]), torch.cat([q_l5[1], q_p4[1]]))

    q_fpn1_cat_g32 = in_q_g32("encoder.fpn_blocks.1.conv1.conv", signed=True)
    q_fpn1_cat_pc = in_q("encoder.fpn_blocks.1.conv1.conv", signed=True)
    q_l4 = (q_fpn1_cat_g32[0][:256], q_fpn1_cat_g32[1][:256])
    q_p3 = (q_fpn1_cat_pc[0][256:], q_fpn1_cat_pc[1][256:])
    q_fpn1_cat = (torch.cat([q_l4[0], q_p3[0]]), torch.cat([q_l4[1], q_p3[1]]))

    q_p5_in = out_q("encoder.input_proj.2.conv", signed=True, clip="mse")
    q_p5_enc = in_q("encoder.lateral_convs.0.conv", signed=True)

    q_f4 = in_q("encoder.lateral_convs.1.conv", signed=True)
    q_o3 = in_q("encoder.downsample_convs.0.conv", signed=True)
    q_d4_full = in_q_g32("encoder.pan_blocks.0.conv1.conv", signed=True)
    q_d4 = (q_d4_full[0][:256], q_d4_full[1][:256])
    q_pan0_cat = (torch.cat([q_d4[0], q_l4[0]]), torch.cat([q_d4[1], q_l4[1]]))
    q_o4 = in_q("encoder.downsample_convs.1.conv", signed=True)
    q_d5_full = in_q_g32("encoder.pan_blocks.1.conv1.conv", signed=True)
    q_d5 = (q_d5_full[0][:256], q_d5_full[1][:256])
    q_pan1_cat = (torch.cat([q_d5[0], q_l5[0]]), torch.cat([q_d5[1], q_l5[1]]))
    q_o5 = in_q("decoder.input_proj.2.conv", signed=True)

    # Unified symmetric-alpha MSE quantizer for all 3 levels of decoder memory_u8
    q_mem = _unified_memory_mse_quantizer(out_stats)

    # Map every sat conv index (0..84) -> (q_in, q_out_sat, aux_bytes)
    conv_specs: list[tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor], bytes]] = [None] * 85  # type: ignore

    # Stem (0..2)
    q_c12 = in_q(SAT_CONV_NAMES[1], signed=False)
    q_c13 = in_q(SAT_CONV_NAMES[2], signed=False)
    q_pool = in_q(SAT_CONV_NAMES[3], signed=False)
    conv_specs[0] = (q_rgb, q_c12, b"")
    conv_specs[1] = (q_c12, q_c13, b"")
    conv_specs[2] = (q_c13, q_pool, b"")

    # ResNet Stages 0..3 (3..54)
    stage_blocks = [(0, 3), (1, 4), (2, 6), (3, 3)]
    stage_out_q = [in_q("backbone.res_layers.1.blocks.0.branch2a.conv", signed=False), q_s3, q_s4, q_s5]
    idx = 3
    for st, n_bl in stage_blocks:
        for bl in range(n_bl):
            n_2a, n_2b, n_2c = SAT_CONV_NAMES[idx : idx + 3]
            if st == 1 and bl == 0:
                q_in = stage_out_q[0]
            elif st == 2 and bl == 0:
                q_in = q_s3
            elif st == 3 and bl == 0:
                q_in = q_s4
            else:
                q_in = in_q(n_2a, signed=False)
            q_2b = in_q(n_2b, signed=False)
            q_2c_in = in_q(n_2c, signed=False)
            q_2c_out = out_q(n_2c, signed=True, clip="mm")
            q_bl_out = (
                in_q(f"backbone.res_layers.{st}.blocks.{bl + 1}.branch2a.conv", signed=False)
                if bl + 1 < n_bl
                else stage_out_q[st]
            )
            conv_specs[idx + 0] = (q_in, q_2b, b"")
            conv_specs[idx + 1] = (q_2b, q_2c_in, b"")
            if bl == 0:
                n_sh = SAT_CONV_NAMES[idx + 3]
                q_sh_out = out_q(n_sh, signed=True, clip="mm")
                add_aux = pack_u8_add_params(q_2c_out[0], q_2c_out[1], q_sh_out[0], q_sh_out[1], q_bl_out[0], q_bl_out[1])
                conv_specs[idx + 2] = (q_2c_in, q_2c_out, add_aux)
                conv_specs[idx + 3] = (q_in, q_sh_out, b"")
                idx += 4
            else:
                add_aux = pack_u8_add_params(q_2c_out[0], q_2c_out[1], q_in[0], q_in[1], q_bl_out[0], q_bl_out[1])
                conv_specs[idx + 2] = (q_2c_in, q_2c_out, add_aux)
                idx += 3
    assert idx == 55

    # Encoder input_proj (55..57)
    conv_specs[55] = (q_s3, q_p3, b"")
    conv_specs[56] = (q_s4, q_p4, b"")
    p5_dq = _cat_f32(q_p5_in[0], -q_p5_in[1] * q_p5_in[0]).tobytes()
    conv_specs[57] = (q_s5, q_p5_in, p5_dq)

    # CCFF lateral_convs (58..59) & downsample_convs (70..71) with 256-entry vlut32 SiLU LUTs
    for c_idx, q_in_c, q_post_c in [
        (58, q_p5_enc, q_l5),
        (59, q_f4, q_l4),
        (70, q_o3, q_d4),
        (71, q_o4, q_d5),
    ]:
        q_pre = out_q_g32(SAT_CONV_NAMES[c_idx], signed=True)
        conv_specs[c_idx] = (q_in_c, q_pre, _pack_silu_lut(q_pre, q_post_c))

    # 4 CSPRepLayers: 8-cycle vlut32 SiLU + 7-cycle integer SignedAdd
    csp_blocks = [
        (60, q_fpn0_cat, q_f4),
        (65, q_fpn1_cat, q_o3),
        (72, q_pan0_cat, q_o4),
        (77, q_pan1_cat, q_o5),
    ]
    for base, q_cat, q_out in csp_blocks:
        n_c1, n_r0, n_r1, n_r2, n_c2 = SAT_CONV_NAMES[base : base + 5]
        q_r0_in = in_q_g32(n_r0, signed=True)
        q_r1_in = in_q_g32(n_r1, signed=True)
        q_r2_in = in_q_g32(n_r2, signed=True)
        q_c1_pre = out_q_g32(n_c1, signed=True)
        q_r0_pre = out_q_g32(n_r0, signed=True)
        q_r1_pre = out_q_g32(n_r1, signed=True)
        q_r2_pre = out_q_g32(n_r2, signed=True)
        q_c2_pre = out_q_g32(n_c2, signed=True)
        q_x1 = _silu_post_quantizer_group32_mse(out_stats[n_r2])
        q_x2 = _silu_post_quantizer_group32_mse(out_stats[n_c2])

        conv_specs[base + 0] = (q_cat, q_c1_pre, _pack_silu_lut(q_c1_pre, q_r0_in))
        conv_specs[base + 1] = (q_r0_in, q_r0_pre, _pack_silu_lut(q_r0_pre, q_r1_in))
        conv_specs[base + 2] = (q_r1_in, q_r1_pre, _pack_silu_lut(q_r1_pre, q_r2_in))
        conv_specs[base + 3] = (q_r2_in, q_r2_pre, _pack_silu_lut(q_r2_pre, q_x1))
        c2_aux = _pack_silu_lut(q_c2_pre, q_x2) + pack_u8_add_params_signed(
            q_x1[0], q_x1[1], q_x2[0], q_x2[1], q_out[0], q_out[1]
        )
        conv_specs[base + 4] = (q_cat, q_c2_pre, c2_aux)

    # Decoder input_proj.{0,1,2} (82..84) -> unified memory_u8
    conv_specs[82] = (q_o3, q_mem, b"")
    conv_specs[83] = (q_o4, q_mem, b"")
    conv_specs[84] = (q_o5, q_mem, b"")

    # Write hexmodel
    writer = Writer(out_path)

    # 1. 85 static INT8 sat.ub convs
    for i, cname in enumerate(SAT_CONV_NAMES):
        mod = net.get_submodule(cname)
        q_in, q_out_sat, aux = conv_specs[i]
        parts = _pack_sat_conv(
            cname,
            mod,
            stats,
            q_in[0],
            q_in[1],
            q_out_sat[0],
            q_out_sat[1],
            device,
            out_dir,
            aux,
            check_exact_out_scale=(i >= 58),
        )
        writer.blob(f"rtd.conv.{i}", pack_parts(parts))

    # 2. 12 static INT8 sat.ub Linears: 0..5 value_proj, 6..11 ffn.linear1 (ReLU fused!)
    val_dq_list: list[np.ndarray] = []
    ffn2_in_qs: list[tuple[torch.Tensor, torch.Tensor]] = []
    for l in range(6):
        vname = f"decoder.decoder.layers.{l}.cross_attn.value_proj"
        vmod = net.get_submodule(vname)
        s_val, z_val = _quantizer_from_stat(out_stats[vname], signed=True, clip="mse")
        parts, actual_s, actual_z = _pack_sat_linear(vname, vmod, stats, q_mem[0], q_mem[1], s_val, z_val, device)
        writer.blob(f"rtd.satlin.{l}", pack_parts(parts))
        val_dq_list.append(_cat_f32(actual_s, -actual_z * actual_s))

    for l in range(6):
        l1_name = f"decoder.decoder.layers.{l}.linear1"
        l2_name = f"decoder.decoder.layers.{l}.linear2"
        l1_mod = net.get_submodule(l1_name)
        s_in, z_in = _mm_quantizer(stats[l1_name], signed=True)
        s_mid, z_mid = _mm_quantizer(stats[l2_name], signed=False)
        l1_aux = _cat_f32(1.0 / s_in.clamp(min=1e-9), z_in).tobytes()
        parts, actual_sm, actual_zm = _pack_sat_linear(l1_name, l1_mod, stats, s_in, z_in, s_mid, z_mid, device, l1_aux)
        writer.blob(f"rtd.satlin.{6 + l}", pack_parts(parts))
        ffn2_in_qs.append((actual_sm, actual_zm))

    # 3. 7 static INT8->INT32 Linears: 0 enc_output.proj, 1..6 ffn.linear2
    enc_out_mod = net.get_submodule("decoder.enc_output.proj")
    writer.blob(
        "rtd.i32lin.0",
        pack_parts(_pack_i32_linear("decoder.enc_output.proj", enc_out_mod, stats, q_mem[0], q_mem[1], device)),
    )
    for l in range(6):
        l2_name = f"decoder.decoder.layers.{l}.linear2"
        l2_mod = net.get_submodule(l2_name)
        sm, zm = ffn2_in_qs[l]
        writer.blob(
            f"rtd.i32lin.{1 + l}",
            pack_parts(_pack_i32_linear(l2_name, l2_mod, stats, sm, zm, device)),
        )

    # 4. 52 W8A8 Linears (with fused AIFI QK, Self QK, Cross Off+Attw)
    for i, spec in enumerate(W8A8_LINEAR_SPECS):
        if isinstance(spec, tuple):
            n1, n2 = spec
            parts = _pack_fused_w8a8_linear(n1, net.get_submodule(n1), n2, net.get_submodule(n2), stats, device)
        else:
            parts = _pack_w8a8_linear(spec, net.get_submodule(spec), stats, device, out_dir)
        writer.blob(f"rtd.lin.{i}", pack_parts(parts))

    # 5. AIFI meta (pos_embed2 stored as FP16 [400, 256] for 1-pass FP16 quant!)
    aifi = net.encoder.encoder[0].layers[0]
    p5_out_q = _cat_f32(1.0 / q_p5_enc[0].clamp(min=1e-9), q_p5_enc[1])
    aifi_pos_f16 = np.ascontiguousarray(net.encoder.pos_embed2[0].detach().cpu().float().numpy(), dtype=np.float16)
    aifi_parts = [_pack_ln(aifi.norm1), _pack_ln(aifi.norm2), aifi_pos_f16.tobytes(), p5_out_q]
    writer.blob("rtd.aifi.meta", pack_parts(aifi_parts))

    # 6. Decoder common
    dec = net.decoder
    anchors = dec.anchors[0].detach().cpu().float().numpy().copy()
    valid_mask = dec.valid_mask[0, :, 0].detach().cpu().numpy().astype(np.uint8)
    anchors[~valid_mask.astype(bool)] = 0.0
    dec_common_parts = [
        _pack_ln(dec.enc_output.norm),
        _pack_fp32_linear(dec.enc_bbox_head.layers[2], transpose_w=False),
        _pack_fp32_linear(dec.query_pos_head.layers[0], transpose_w=True),
        np.ascontiguousarray(anchors, dtype=np.float32),
        np.ascontiguousarray(valid_mask, dtype=np.uint8).tobytes(),
    ]
    writer.blob("rtd.dec.common", pack_parts(dec_common_parts))

    # 7. Per-layer Decoder meta (0..5)
    for l in range(6):
        layer = dec.decoder.layers[l]
        l_parts = [
            _pack_ln(layer.norm1),
            _pack_ln(layer.norm2),
            _pack_ln(layer.norm3),
            val_dq_list[l],
            _pack_fp32_linear(dec.dec_bbox_head[l].layers[2], transpose_w=False),
        ]
        writer.blob(f"rtd.dec.meta.{l}", pack_parts(l_parts))

    writer.finish({"model": "rtdetrv2_r50vd", "recipe": "wave2_unified_u8_vlut32_satffn"})

    mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Exported {out_path} ({mb:.2f} MiB) in {time.time() - t0:.1f}s")
    return out_path


if __name__ == "__main__":
    export_model()
