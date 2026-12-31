"""Export RT-DETRv2-R50 (device_exact_mem_fp16) to a benzene .hexmodel + .tab file.

Packs every blob in the exact order defined by benzene/include/benzene/protocol.h
(namespace benzene::protocol::rtdetrv2):
  - rtd.conv.0 .. rtd.conv.81       (82 static INT8 sat.ub Conv2d blobs: PResNet-50-vd + HybridEncoder)
  - rtd.memproj.0 .. rtd.memproj.2  (3 INT8->FP16 Conv2d blobs: decoder.input_proj.{0,1,2})
  - rtd.lin.0 .. rtd.lin.83         (84 W8A8 Linear blobs: AIFI + Decoder Common + 6 Decoder Layers)
  - rtd.aifi.meta                   (AIFI LN1/LN2, pos_embed2, P5 output quantizer)
  - rtd.dec.common                  (enc_norm, enc_bbox.2, query_pos.0, anchors, valid_mask)
  - rtd.dec.meta.0 .. rtd.dec.meta.5 (per-layer LN1/2/3, value_proj quant/dequant, dec_bbox.2)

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
from benzene.kernels.gemm_w8a8 import gemm_w8a8_stream, int8_codes
from benzene.model_file import Writer, pack_parts
from benzene.models.vggt.convolution_quantization import taps, weight_matrix
from benzene.quantization import activation_quantizer, int8_weight_codes

from .calibrate import load_calibration
from .network import FP32, load_rtdetrv2
from .paths import OUT_DIR, WEIGHTS
from .recipes import STATIC_INT8_MSE, W8A8_GPTQ, quantize_module_record

DEAD_SCALE = 1e-9

# Exact ordered list of 82 static INT8 sat.ub Conv2d module names (matches protocol::rtdetrv2::kSatConvs)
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
]
assert len(SAT_CONV_NAMES) == 82

MEM_PROJ_NAMES: list[str] = [
    "decoder.input_proj.0.conv",
    "decoder.input_proj.1.conv",
    "decoder.input_proj.2.conv",
]

# Exact ordered list of 84 W8A8 Linear module names (matches protocol::rtdetrv2::kTotalLinears)
W8A8_LINEAR_NAMES: list[str] = [
    # AIFI (0..5)
    "encoder.encoder.0.layers.0.self_attn.q_proj",
    "encoder.encoder.0.layers.0.self_attn.k_proj",
    "encoder.encoder.0.layers.0.self_attn.v_proj",
    "encoder.encoder.0.layers.0.self_attn.out_proj",
    "encoder.encoder.0.layers.0.linear1",
    "encoder.encoder.0.layers.0.linear2",
    # Decoder Common (6..11)
    "decoder.enc_output.proj",
    "decoder.enc_score_head",
    "decoder.enc_bbox_head.layers.0",
    "decoder.enc_bbox_head.layers.1",
    "decoder.query_pos_head.layers.1",
    "decoder.dec_score_head.5",
]
for _l in range(6):
    _p = f"decoder.decoder.layers.{_l}"
    W8A8_LINEAR_NAMES.extend(
        [
            f"{_p}.self_attn.q_proj",
            f"{_p}.self_attn.k_proj",
            f"{_p}.self_attn.v_proj",
            f"{_p}.self_attn.out_proj",
            f"{_p}.cross_attn.value_proj",
            f"{_p}.cross_attn.sampling_offsets",
            f"{_p}.cross_attn.attention_weights",
            f"{_p}.cross_attn.output_proj",
            f"{_p}.linear1",
            f"{_p}.linear2",
            f"decoder.dec_bbox_head.{_l}.layers.0",
            f"decoder.dec_bbox_head.{_l}.layers.1",
        ]
    )
assert len(W8A8_LINEAR_NAMES) == 84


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


def _silu_np(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def _silu_post_quantizer(pre_stat: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact analytic per-channel uint8 quantizer for SiLU(x) from pre-SiLU [min, max]."""
    lo = pre_stat["min"].double().cpu().numpy()
    hi = pre_stat["max"].double().cpu().numpy()
    # SiLU minimum is -0.27846454 at x* = -1.27846454
    x_star = -1.2784645427610738
    y_star = -0.2784645427610738
    y_lo = np.minimum(_silu_np(lo), _silu_np(hi))
    contains_star = (lo <= x_star) & (hi >= x_star)
    y_min = np.where(contains_star, np.minimum(y_lo, y_star), y_lo)
    y_min = np.minimum(y_min, 0.0)
    y_max = np.maximum(np.maximum(_silu_np(lo), _silu_np(hi)), 0.0)
    span = np.maximum(y_max - y_min, 1e-6)
    s = span / 255.0
    z = np.clip(np.round(-y_min / s), 0.0, 255.0)
    return torch.from_numpy(s), torch.from_numpy(z)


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
    # Tap-major [co, taps * ci]
    codes_tm = np.ascontiguousarray(codes.numpy().reshape(co, ci, taps_n).transpose(0, 2, 1).reshape(co, taps_n * ci))
    z_in_np = z_in.round().clamp(0, 255).to(torch.int64).cpu().numpy()
    z_in_tm = np.tile(z_in_np, taps_n) if taps_n > 1 else z_in_np

    bias = mod.bias.detach().double().cpu() if mod.bias is not None else torch.zeros(co, dtype=torch.float64)
    s_out_d = s_out.double().cpu().clone()
    z_out_d = z_out.double().cpu().clone()
    zero_w = torch.from_numpy(~codes_tm.any(axis=1))
    dead = (s_out_d < DEAD_SCALE) | zero_w
    # Ensure 512 * m <= FP16 max (65504)
    s_out_d = torch.maximum(s_out_d, s_w * (512.0 / 60000.0))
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


def _pack_mem_proj_conv(
    name: str,
    mod: nn.Conv2d,
    stats: dict,
    s_in: torch.Tensor,
    z_in: torch.Tensor,
    device: str,
    out_dir: Path,
) -> list:
    """Pack decoder.input_proj.{0,1,2} (256->256 1x1) as INT8->FP16 stream [kStream, kScalesBias]."""
    rec = quantize_module_record(name, mod, stats[name], STATIC_INT8_MSE, device=device, out_dir=out_dir)
    if not torch.allclose(rec["act_scale"].double(), s_in.double(), rtol=1e-4, atol=1e-7):
        w = weight_matrix(mod).double().cpu()
        codes, s_w = int8_weight_codes(w, s_in.double(), stats[name]["H"], "gptq", device)
        codes = codes.to(torch.int8).cpu()
        s_w = s_w.double().cpu()
    else:
        codes = rec["codes"].to(torch.int8).cpu()
        s_w = rec["s_w"].double().cpu()

    co, ci, kh, kw = mod.weight.shape
    assert kh == 1 and kw == 1 and co == 256 and ci == 256
    codes_np = np.ascontiguousarray(codes.numpy().reshape(co, ci))
    z_in_np = z_in.round().clamp(0, 255).to(torch.int64).cpu().numpy()
    bias = mod.bias.detach().float().cpu().numpy() if mod.bias is not None else np.zeros(co, np.float32)
    s_w_f32 = s_w.float().numpy()

    # Pack exact tile::int8 column-block format (K/32 * 1024 B weights + 4 * 256 B slice bias2 blocks!)
    # Same binary layout as gemm_w8a8_stream, except bias2 = -sum_k(codes[c,k] * z_in[k])!
    from benzene.kernels.gemm_w8a8 import SLICE_SCALE

    chunks = []
    for cb in range(co // 32):
        blk = codes_np[cb * 32 : (cb + 1) * 32]
        tiles = blk.reshape(32, ci // 32, 8, 4).transpose(1, 2, 0, 3)
        chunks.append(np.ascontiguousarray(tiles).astype(np.int8).tobytes())
        bias2 = (-(blk.astype(np.int64) * z_in_np[None, :]).sum(1) & 0xFFFFFFFF).astype(np.uint32)
        for s in SLICE_SCALE:
            chunks.append(np.concatenate([np.full(32, s, np.uint32), bias2]).tobytes())
    stream = b"".join(chunks)
    scales_bias = _cat_f32(s_w_f32, bias)
    return [stream, scales_bias]


def _pack_w8a8_linear(
    name: str, mod: nn.Linear, stats: dict, device: str, out_dir: Path
) -> list:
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

    stream = gemm_w8a8_stream(codes_pad)
    return [stream, _cat_f32(sc_pad, bias_pad), np.ascontiguousarray(inv_smooth, dtype=np.float32)]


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

    # Canonical shared feature quantizers across multi-consumer boundaries
    q_rgb = (torch.full((3,), 1.0 / 255.0, dtype=torch.float64), torch.zeros(3, dtype=torch.float64))
    q_s3 = in_q("backbone.res_layers.2.blocks.0.branch2a.conv", signed=False)
    q_s4 = in_q("backbone.res_layers.3.blocks.0.branch2a.conv", signed=False)
    q_s5 = in_q("encoder.input_proj.2.conv", signed=False)

    q_fpn0_cat = in_q("encoder.fpn_blocks.0.conv1.conv", signed=True)
    q_l5 = (q_fpn0_cat[0][:256], q_fpn0_cat[1][:256])
    q_p4 = (q_fpn0_cat[0][256:], q_fpn0_cat[1][256:])

    q_fpn1_cat = in_q("encoder.fpn_blocks.1.conv1.conv", signed=True)
    q_l4 = (q_fpn1_cat[0][:256], q_fpn1_cat[1][:256])
    q_p3 = (q_fpn1_cat[0][256:], q_fpn1_cat[1][256:])

    q_p5_in = out_q("encoder.input_proj.2.conv", signed=True, clip="mse")
    q_p5_enc = in_q("encoder.lateral_convs.0.conv", signed=True)

    q_f4 = in_q("encoder.lateral_convs.1.conv", signed=True)
    q_o3 = in_q("encoder.downsample_convs.0.conv", signed=True)
    q_d4 = (in_q("encoder.pan_blocks.0.conv1.conv", signed=True)[0][:256], in_q("encoder.pan_blocks.0.conv1.conv", signed=True)[1][:256])
    q_pan0_cat = (torch.cat([q_d4[0], q_l4[0]]), torch.cat([q_d4[1], q_l4[1]]))
    q_o4 = in_q("encoder.downsample_convs.1.conv", signed=True)
    q_d5 = (in_q("encoder.pan_blocks.1.conv1.conv", signed=True)[0][:256], in_q("encoder.pan_blocks.1.conv1.conv", signed=True)[1][:256])
    q_pan1_cat = (torch.cat([q_d5[0], q_l5[0]]), torch.cat([q_d5[1], q_l5[1]]))
    q_o5 = in_q("decoder.input_proj.2.conv", signed=True)

    # Map every sat conv index (0..81) -> (q_in, q_out_sat, aux_bytes)
    conv_specs: list[tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor], bytes]] = [None] * 82  # type: ignore

    # Stem (0..2)
    q_c12 = in_q(SAT_CONV_NAMES[1], signed=False)
    q_c13 = in_q(SAT_CONV_NAMES[2], signed=False)
    q_pool = in_q(SAT_CONV_NAMES[3], signed=False)
    conv_specs[0] = (q_rgb, q_c12, b"")
    conv_specs[1] = (q_c12, q_c13, b"")
    conv_specs[2] = (q_c13, q_pool, b"")

    # ResNet Stages 0..3 (3..54)
    stage_blocks = [(0, 3), (1, 4), (2, 6), (3, 3)]
    stage_out_q = [
        in_q("backbone.res_layers.1.blocks.0.branch2a.conv", signed=False),
        q_s3,
        q_s4,
        q_s5,
    ]
    idx = 3
    for st, n_bl in stage_blocks:
        for bl in range(n_bl):
            n_2a = SAT_CONV_NAMES[idx + 0]
            n_2b = SAT_CONV_NAMES[idx + 1]
            n_2c = SAT_CONV_NAMES[idx + 2]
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

    def _silu_aux(q_pre: tuple[torch.Tensor, torch.Tensor], q_post: tuple[torch.Tensor, torch.Tensor]) -> np.ndarray:
        s_pre, z_pre = q_pre
        s_post, z_post = q_post
        inv_sp = 1.0 / s_post.clamp(min=1e-9)
        return _cat_f32(s_pre, -z_pre * s_pre, inv_sp, z_post)

    def _signed_add_aux(
        q1: tuple[torch.Tensor, torch.Tensor],
        q2: tuple[torch.Tensor, torch.Tensor],
        q_out: tuple[torch.Tensor, torch.Tensor],
    ) -> np.ndarray:
        s1, z1 = q1
        s2, z2 = q2
        so, zo = q_out
        inv_so = 1.0 / so.clamp(min=1e-9)
        m1 = s1 * inv_so
        m2 = s2 * inv_so
        b_add = (-(z1 * s1 + z2 * s2)) * inv_so + zo
        return _cat_f32(m1, m2, b_add)

    # CCFF lateral_convs (58..59)
    q_lat0_pre = out_q(SAT_CONV_NAMES[58], signed=True, clip="mse")
    conv_specs[58] = (q_p5_enc, q_lat0_pre, _silu_aux(q_lat0_pre, q_l5).tobytes())
    q_lat1_pre = out_q(SAT_CONV_NAMES[59], signed=True, clip="mse")
    conv_specs[59] = (q_f4, q_lat1_pre, _silu_aux(q_lat1_pre, q_l4).tobytes())

    # CCFF downsample_convs (70..71)
    q_dn0_pre = out_q(SAT_CONV_NAMES[70], signed=True, clip="mse")
    conv_specs[70] = (q_o3, q_dn0_pre, _silu_aux(q_dn0_pre, q_d4).tobytes())
    q_dn1_pre = out_q(SAT_CONV_NAMES[71], signed=True, clip="mse")
    conv_specs[71] = (q_o4, q_dn1_pre, _silu_aux(q_dn1_pre, q_d5).tobytes())

    # 4 CSPRepLayers: (base_idx, q_cat_in, q_block_out)
    csp_blocks = [
        (60, q_fpn0_cat, q_f4),
        (65, q_fpn1_cat, q_o3),
        (72, q_pan0_cat, q_o4),
        (77, q_pan1_cat, q_o5),
    ]
    for base, q_cat, q_out in csp_blocks:
        n_c1, n_r0, n_r1, n_r2, n_c2 = SAT_CONV_NAMES[base : base + 5]
        q_r0_in = in_q(n_r0, signed=True)
        q_r1_in = in_q(n_r1, signed=True)
        q_r2_in = in_q(n_r2, signed=True)
        q_c1_pre = out_q(n_c1, signed=True, clip="mse")
        q_r0_pre = out_q(n_r0, signed=True, clip="mse")
        q_r1_pre = out_q(n_r1, signed=True, clip="mse")
        q_r2_pre = out_q(n_r2, signed=True, clip="mse")
        q_c2_pre = out_q(n_c2, signed=True, clip="mse")
        q_x1 = _silu_post_quantizer(out_stats[n_r2])
        q_x2 = _silu_post_quantizer(out_stats[n_c2])

        conv_specs[base + 0] = (q_cat, q_c1_pre, _silu_aux(q_c1_pre, q_r0_in).tobytes())
        conv_specs[base + 1] = (q_r0_in, q_r0_pre, _silu_aux(q_r0_pre, q_r1_in).tobytes())
        conv_specs[base + 2] = (q_r1_in, q_r1_pre, _silu_aux(q_r1_pre, q_r2_in).tobytes())
        conv_specs[base + 3] = (q_r2_in, q_r2_pre, _silu_aux(q_r2_pre, q_x1).tobytes())
        c2_aux = _cat_f32(_silu_aux(q_c2_pre, q_x2), _signed_add_aux(q_x1, q_x2, q_out)).tobytes()
        conv_specs[base + 4] = (q_cat, q_c2_pre, c2_aux)

    # Write hexmodel
    writer = Writer(out_path)
    # 1. 82 static INT8 sat.ub convs
    for i, cname in enumerate(SAT_CONV_NAMES):
        mod = net.get_submodule(cname)
        q_in, q_out_sat, aux = conv_specs[i]
        parts = _pack_sat_conv(cname, mod, stats, q_in[0], q_in[1], q_out_sat[0], q_out_sat[1], device, out_dir, aux)
        writer.blob(f"rtd.conv.{i}", pack_parts(parts))

    # 2. 3 decoder.input_proj convs (INT8 -> FP16 memory)
    mem_in_qs = (q_o3, q_o4, q_o5)
    for i, cname in enumerate(MEM_PROJ_NAMES):
        mod = net.get_submodule(cname)
        q_in = mem_in_qs[i]
        parts = _pack_mem_proj_conv(cname, mod, stats, q_in[0], q_in[1], device, out_dir)
        writer.blob(f"rtd.memproj.{i}", pack_parts(parts))

    # 3. 84 W8A8 Linears
    for i, lname in enumerate(W8A8_LINEAR_NAMES):
        mod = net.get_submodule(lname)
        parts = _pack_w8a8_linear(lname, mod, stats, device, out_dir)
        writer.blob(f"rtd.lin.{i}", pack_parts(parts))

    # 4. AIFI meta
    aifi = net.encoder.encoder[0].layers[0]
    p5_out_q = _cat_f32(1.0 / q_p5_enc[0].clamp(min=1e-9), q_p5_enc[1])
    aifi_parts = [_pack_ln(aifi.norm1), _pack_ln(aifi.norm2), _f32(net.encoder.pos_embed2[0]), p5_out_q]
    writer.blob("rtd.aifi.meta", pack_parts(aifi_parts))

    # 5. Decoder common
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

    # 6. Per-layer Decoder meta (0..5)
    for l in range(6):
        layer = dec.decoder.layers[l]
        vname = f"decoder.decoder.layers.{l}.cross_attn.value_proj"
        s_val, z_val = _quantizer_from_stat(out_stats[vname], signed=True, clip="mse")
        val_q = _cat_f32(1.0 / s_val.clamp(min=1e-9), z_val)
        val_dq = _cat_f32(s_val, -z_val * s_val)
        l_parts = [
            _pack_ln(layer.norm1),
            _pack_ln(layer.norm2),
            _pack_ln(layer.norm3),
            val_q,
            val_dq,
            _pack_fp32_linear(dec.dec_bbox_head[l].layers[2], transpose_w=False),
        ]
        writer.blob(f"rtd.dec.meta.{l}", pack_parts(l_parts))

    writer.finish({"model": "rtdetrv2_r50vd", "recipe": "device_exact_mem_fp16"})

    mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Exported {out_path} ({mb:.2f} MiB) in {time.time() - t0:.1f}s")
    return out_path


if __name__ == "__main__":
    export_model()
