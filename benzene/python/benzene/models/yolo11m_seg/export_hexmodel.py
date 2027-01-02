"""Export YOLO11-m-seg (640x640, COCO 80-class det + 32-proto seg) to a benzene .hexmodel + .tab file.

Uses the `all_g32_u7_fastadd_proto_g32` recipe (device BoxAP 52.52 / MaskAP 43.89 on 500 COCO val2017 images vs.
FP32 53.02 / 44.01), sharing `build_quant_plan` directly with `recipes.py`:
  - yolo.conv.0 .. yolo.conv.110     (111 sat.ub blobs: 105 dense/1x1 + 6 HMX grouped DW3x3 at 105..110)
  - yolo.add.0 .. yolo.add.15        (16 matched-scale 1-ZP FastAdd in 8 C3k2 blocks)
  - yolo.psa.lin.0 .. yolo.psa.lin.3 (4 W8A8 dynamic linears in C2PSA PSABlock: qkv[Q,K,V], proj, ffn0, ffn1)
  - yolo.psa.meta                    (in_dq, out_q, FP16 PE DW3x3 weights/bias for C2PSA)
  - yolo.head.i32.0 .. yolo.head.i32.8 (9 exact static-u8 -> int32 final 1x1 projections: cv2/cv3/cv4 x 3 levels)
  - yolo.proto.meta                  (64 floats: s_proto[32], z_proto[32] for exact u8 proto dequant)

Usage:
  python -m benzene.models.yolo11m_seg.export_hexmodel
"""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import torch
import torch.nn as nn

from benzene.kernels.convolution_int8 import cnn_output_blocks, convolution_int8_stream
from benzene.kernels.gemm_w8a8 import SLICE_SCALE, gemm_w8a8_stream
from benzene.kernels.planar_int8 import (
    cat_f32,
    conv_transpose_2x2_s2_to_conv1x1,
    f32,
    pack_compact_int8_weights,
    pack_dw_hmx_weights,
    pack_fast_add_params,
    pack_pad_codes_quad,
    pack_sat_conv_silu,
    pack_silu_vlut,
    quantize_dw_conv,
)
from benzene.model_file import Writer, pack_parts
from benzene.quantization import FORMATS, gptq

from .calibrate import load_calibration
from .network import FP32, load_yolo11m_seg
from .paths import OUT_DIR, WEIGHTS
from .recipes import RECIPE_CONFIGS, _quantize_conv_cached, build_quant_plan

DEFAULT_RECIPE = "all_g32_u7_fastadd_proto_g32"


def _c3k2_conv_names(idx: int) -> list[str]:
    p = f"model.{idx}"
    mp = f"{p}.m.0"
    return [
        f"{p}.cv1.conv",
        f"{mp}.cv1.conv",
        f"{mp}.cv2.conv",
        f"{mp}.m.0.cv1.conv",
        f"{mp}.m.0.cv2.conv",
        f"{mp}.m.1.cv1.conv",
        f"{mp}.m.1.cv2.conv",
        f"{mp}.cv3.conv",
        f"{p}.cv2.conv",
    ]


SAT_CONV_NAMES: list[str] = (
    ["model.0.conv", "model.1.conv"]
    + _c3k2_conv_names(2)
    + ["model.3.conv"]
    + _c3k2_conv_names(4)
    + ["model.5.conv"]
    + _c3k2_conv_names(6)
    + ["model.7.conv"]
    + _c3k2_conv_names(8)
    + ["model.9.cv1.conv", "model.9.cv2.conv"]
    + ["model.10.cv1.conv", "model.10.cv2.conv"]
    + _c3k2_conv_names(13)
    + _c3k2_conv_names(16)
    + ["model.17.conv"]
    + _c3k2_conv_names(19)
    + ["model.20.conv"]
    + _c3k2_conv_names(22)
    + [
        "model.23.proto.cv1.conv",
        "model.23.proto.upsample_1x1",  # folded ConvTranspose2d(256->256, k2 s2) -> Conv1x1(256->1024) linear
        "model.23.proto.cv2.conv",
        "model.23.proto.cv3.conv",
    ]
    + [
        "model.23.cv2.0.0.conv",
        "model.23.cv2.0.1.conv",
        "model.23.cv3.0.0.1.conv",
        "model.23.cv3.0.1.1.conv",
        "model.23.cv4.0.0.conv",
        "model.23.cv4.0.1.conv",
        "model.23.cv2.1.0.conv",
        "model.23.cv2.1.1.conv",
        "model.23.cv3.1.0.1.conv",
        "model.23.cv3.1.1.1.conv",
        "model.23.cv4.1.0.conv",
        "model.23.cv4.1.1.conv",
        "model.23.cv2.2.0.conv",
        "model.23.cv2.2.1.conv",
        "model.23.cv3.2.0.1.conv",
        "model.23.cv3.2.1.1.conv",
        "model.23.cv4.2.0.conv",
        "model.23.cv4.2.1.conv",
    ]
)
assert len(SAT_CONV_NAMES) == 105

DW_NAMES: list[tuple[str, str, str]] = [
    ("model.23.cv3.0.0.0.conv", "f3", "cv3.0.0.dw"),
    ("model.23.cv3.0.1.0.conv", "cv3.0.0.pw", "cv3.0.1.dw"),
    ("model.23.cv3.1.0.0.conv", "f4", "cv3.1.0.dw"),
    ("model.23.cv3.1.1.0.conv", "cv3.1.0.pw", "cv3.1.1.dw"),
    ("model.23.cv3.2.0.0.conv", "f5", "cv3.2.0.dw"),
    ("model.23.cv3.2.1.0.conv", "cv3.2.0.pw", "cv3.2.1.dw"),
]
assert len(DW_NAMES) == 6

C3K2_INDICES = (2, 4, 6, 8, 13, 16, 19, 22)

HEAD_I32_SPECS: list[tuple[str, str]] = [
    ("model.23.cv2.0.2", "cv2.0.1"),
    ("model.23.cv2.1.2", "cv2.1.1"),
    ("model.23.cv2.2.2", "cv2.2.1"),
    ("model.23.cv3.0.2", "cv3.0.1.pw"),
    ("model.23.cv3.1.2", "cv3.1.1.pw"),
    ("model.23.cv3.2.2", "cv3.2.1.pw"),
    ("model.23.cv4.0.2", "cv4.0.1"),
    ("model.23.cv4.1.2", "cv4.1.1"),
    ("model.23.cv4.2.2", "cv4.2.1"),
]
assert len(HEAD_I32_SPECS) == 9


def _pack_linear_sat_conv1x1(
    name: str,
    conv_1x1: nn.Conv2d,
    H: torch.Tensor,
    s_in: torch.Tensor,
    z_in: torch.Tensor,
    s_out: torch.Tensor,
    z_out: torch.Tensor,
    in_map: list[int] | None,
    device: str,
    out_dir: Path,
) -> list[bytes]:
    """Pack linear (no-activation) sat.ub Conv1x1 [weights, out_blocks, dummy_aux, pad_codes]."""
    codes_raw, s_w_raw = _quantize_conv_cached(name, conv_1x1.weight, H, s_in, 1, device, out_dir)
    co, ci = codes_raw.shape
    assert co % 32 == 0 and ci % 32 == 0
    i_idx = list(range(ci)) if in_map is None else in_map
    codes_np = np.zeros((co, ci), dtype=np.int8)
    raw_np = codes_raw.numpy()
    for ii_src, ii_dst in enumerate(i_idx):
        codes_np[:, ii_dst] = raw_np[:, ii_src]
    z_in_src = z_in.double().cpu().round().clamp(0, 255).to(torch.int64).numpy()
    z_in_pad = np.zeros(ci, dtype=np.int64)
    for ii_src, ii_dst in enumerate(i_idx):
        z_in_pad[ii_dst] = z_in_src[ii_src]

    bias = conv_1x1.bias.detach().double().cpu()
    s_o = s_out.double().cpu()
    z_o = z_out.double().cpu().round().clamp(0, 255)
    m = (s_w_raw.double().cpu() / s_o).float().numpy()
    b = (bias / s_o + z_o + 0.5).float().numpy()

    base = convolution_int8_stream(np.ascontiguousarray(codes_np), u8=(m, b), zero_point=z_in_pad)
    out_blocks = cnn_output_blocks(base, ci, co)
    compact_w = pack_compact_int8_weights(base, ci, co)
    dummy_aux = np.zeros(128, dtype=np.uint8).tobytes()
    pad_bytes = pack_pad_codes_quad(z_in_pad.astype(np.uint8))
    return [compact_w, out_blocks, dummy_aux, pad_bytes]


def _pack_i32_conv1x1(
    name: str,
    mod: nn.Conv2d,
    H: torch.Tensor,
    s_in: torch.Tensor,
    z_in: torch.Tensor,
    in_map: list[int] | None,
    device: str,
    out_dir: Path,
) -> list[bytes]:
    """Pack static-u8 -> exact INT32 slice Conv1x1 [stream, scales_bias], padding N to multiple of 32."""
    codes_raw, s_w_raw = _quantize_conv_cached(name, mod.weight, H, s_in, 1, device, out_dir)
    n, k = codes_raw.shape
    assert k % 32 == 0
    n_pad = ((n + 31) // 32) * 32
    i_idx = list(range(k)) if in_map is None else in_map

    raw_np = codes_raw.numpy()
    codes_pad = np.zeros((n_pad, k), dtype=np.int8)
    for ii_src, ii_dst in enumerate(i_idx):
        codes_pad[:n, ii_dst] = raw_np[:, ii_src]

    z_in_src = z_in.double().cpu().round().clamp(0, 255).to(torch.int64).numpy()
    z_in_pad = np.zeros(k, dtype=np.int64)
    for ii_src, ii_dst in enumerate(i_idx):
        z_in_pad[ii_dst] = z_in_src[ii_src]

    s_w_pad = np.zeros(n_pad, dtype=np.float32)
    s_w_pad[:n] = s_w_raw.float().cpu().numpy()
    bias_pad = np.zeros(n_pad, dtype=np.float32)
    if mod.bias is not None:
        bias_pad[:n] = f32(mod.bias)

    chunks: list[bytes] = []
    for cb in range(n_pad // 32):
        blk = codes_pad[cb * 32 : (cb + 1) * 32]
        tiles = blk.reshape(32, k // 32, 8, 4).transpose(1, 2, 0, 3)
        chunks.append(np.ascontiguousarray(tiles).astype(np.int8).tobytes())
        bias2 = (-(blk.astype(np.int64) * z_in_pad[None, :]).sum(1) & 0xFFFFFFFF).astype(np.uint32)
        for s in SLICE_SCALE:
            chunks.append(np.concatenate([np.full(32, s, np.uint32), bias2]).tobytes())
    return [b"".join(chunks), cat_f32(s_w_pad, bias_pad).tobytes()]


def _pack_psa_w8a8_conv1x1(
    mod: nn.Conv2d,
    H: torch.Tensor,
    device: str,
    row_perm: list[int] | None = None,
) -> list[bytes]:
    """Pack dynamic W8A8 Linear from Conv1x1 [stream, scales_bias, inv_smooth]."""
    co, ci = mod.out_channels, mod.in_channels
    assert co % 32 == 0 and ci % 32 == 0
    w_fp = mod.weight.detach().float().cpu().reshape(co, ci)
    b_fp = mod.bias.detach().float().cpu().reshape(co) if mod.bias is not None else torch.zeros(co)
    if row_perm is not None:
        idx = torch.tensor(row_perm, dtype=torch.long)
        w_fp = w_fp[idx]
        b_fp = b_fp[idx]
    w_q, _ = gptq(w_fp.to(device), H.to(device), FORMATS["int8_pc"])
    w_q = w_q.cpu().float()
    col_scales = w_q.abs().amax(dim=1).clamp(min=1e-12) / 127.0
    codes = torch.round(w_q / col_scales[:, None]).clamp(-127, 127).to(torch.int8).numpy()
    inv_smooth = np.ones(ci, dtype=np.float32)
    return [
        gemm_w8a8_stream(np.ascontiguousarray(codes)),
        cat_f32(col_scales.numpy(), b_fp.numpy()).tobytes(),
        inv_smooth.tobytes(),
    ]


@torch.no_grad()
def export(
    output_path: Path = OUT_DIR / "yolo11m_seg.hexmodel",
    recipe_name: str = DEFAULT_RECIPE,
    weights_path: Path = WEIGHTS,
    device: str = "cuda:0",
    out_dir: Path = OUT_DIR,
) -> Path:
    t0 = time.time()
    cfg = RECIPE_CONFIGS[recipe_name]
    assert cfg["fast_add"] is True, "export_hexmodel expects FastAdd contract"
    net = load_yolo11m_seg(weights_path, device=device, precision=FP32, fold_bn=True)
    stats, out_stats = load_calibration(out_dir / "calib.pt", device="cpu")
    plan = build_quant_plan(net, stats, out_stats, **cfg)
    t_perm, tq, pre_q, conv_mode, conv_io = (
        plan["t_perm"],
        plan["tq"],
        plan["pre_q"],
        plan["conv_mode"],
        plan["conv_io"],
    )
    mods = dict(net.named_modules())

    output_path.parent.mkdir(parents=True, exist_ok=True)
    w = Writer(output_path)

    # 1. 105 Saturated Int8 Convs
    for idx, cname in enumerate(SAT_CONV_NAMES):
        if cname == "model.23.proto.upsample_1x1":
            up_orig = mods["model.23.proto.upsample"]
            assert isinstance(up_orig, nn.ConvTranspose2d)
            conv_1x1 = conv_transpose_2x2_s2_to_conv1x1(up_orig.weight.detach().cpu(), up_orig.bias.detach().cpu())
            s_in, z_in = tq["proto.cv1"]
            s_out, z_out = tq["proto.up"]
            parts = _pack_linear_sat_conv1x1(
                cname,
                conv_1x1,
                stats["model.23.proto.upsample"]["H"],
                s_in,
                z_in,
                s_out.repeat(4),
                z_out.repeat(4),
                in_map=t_perm["proto.cv1"],
                device=device,
                out_dir=out_dir,
            )
            w.blob(f"yolo.conv.{idx}", pack_parts(parts))
            continue

        in_k, out_k = conv_io[cname]
        s_in, z_in = tq[in_k]
        s_pre, z_pre = pre_q[cname]
        s_post, z_post = tq[out_k]
        mode = conv_mode[cname]
        parts = pack_sat_conv_silu(
            cname,
            mods[cname],
            stats[cname],
            s_in,
            z_in,
            s_pre,
            z_pre,
            s_post,
            z_post,
            device=device,
            out_dir=out_dir,
            in_pad=3 if idx == 0 else None,
            in_map=t_perm[in_k],
            out_map=t_perm[out_k],
            zero_pad_codes=(idx == 0),
            silu_mode=mode,
        )
        w.blob(f"yolo.conv.{idx}", pack_parts(parts))

    # 2. 6 Depthwise 3x3 Convs (SegmentHead cv3) packed as block-diagonal HMX grouped sat_conv blobs (yolo.conv.105..110)
    for idx, (cname, in_k, out_k) in enumerate(DW_NAMES):
        mod = mods[cname]
        s_in, z_in = tq[in_k]
        s_pre, z_pre = pre_q[cname]
        s_post, z_post = tq[out_k]
        mode = conv_mode[cname]
        assert mode == "g32_u7", f"expected g32_u7 on {cname}, got {mode}"
        _, codes_raw, s_w_raw = quantize_dw_conv(mod, s_in.float(), stats[cname].get("H"), method="gptq")
        bias_np = mod.bias.detach().double().cpu().numpy() if mod.bias is not None else np.zeros(mod.out_channels)
        cmap = t_perm[out_k]
        assert cmap is not None and cmap == t_perm[in_k], f"DW channel permutation mismatch on {cname}"
        c = mod.out_channels
        assert c % 32 == 0 and len(cmap) == c

        def _perm(arr: np.ndarray) -> np.ndarray:
            out = np.empty_like(arr)
            for si, di in enumerate(cmap):
                out[di] = arr[si]
            return out

        codes_p = _perm(codes_raw.numpy().reshape(c, 1, 3, 3))
        sw_p = _perm(s_w_raw.double().cpu().numpy())
        bi_p = _perm(bias_np)
        zi_p = _perm(z_in.double().cpu().numpy())
        sp_p = _perm(s_pre.double().cpu().numpy()).copy()
        zp_p = _perm(z_pre.double().cpu().numpy()).copy()
        so_p = _perm(s_post.double().cpu().numpy())
        zo_p = _perm(z_post.double().cpu().numpy())

        # Guard group pre-activation scale against HMX 16-bit multiplier overflow (same as pack_sat_conv_silu)
        zero_w = ~(codes_p.reshape(c, 9).any(axis=1))
        sw_act = np.where(zero_w, 0.0, sw_p)
        for g0 in range(0, c, 32):
            sp = float(sp_p[g0])
            zp = float(zp_p[g0])
            min_sp = float(sw_act[g0 : g0 + 32].max()) * (512.0 / 60000.0)
            if sp < max(min_sp, 1e-6):
                old_lo = -zp * sp
                sp = max(min_sp, 1e-6)
                zp = max(0.0, min(127.0, float(round(-old_lo / sp))))
            sp_p[g0 : g0 + 32] = sp
            zp_p[g0 : g0 + 32] = zp

        w_b, b_b, pad_b = pack_dw_hmx_weights(codes_p, sw_p, bi_p, zi_p, sp_p, zp_p)
        aux_b = pack_silu_vlut(
            torch.from_numpy(sp_p),
            torch.from_numpy(zp_p),
            torch.from_numpy(so_p),
            torch.from_numpy(zo_p),
            mode,
            torch.ones(c, dtype=torch.bool),
        )
        w.blob(f"yolo.conv.{105 + idx}", pack_parts([w_b, b_b, aux_b, pad_b]))

    # 3. 16 Matched-Scale 1-ZP FastAdd Params (z_y of m0.cv2 and m1.cv2 in permuted channel order)
    add_idx = 0
    for c3_idx in C3K2_INDICES:
        mp = f"model.{c3_idx}.m.0"
        for bi in range(2):
            s_x, _ = tq[f"{mp}.b{bi}"]
            s_y, z_y = tq[f"{mp}.m{bi}.cv2"]
            assert torch.allclose(s_x, s_y, rtol=1e-5, atol=1e-7), f"FastAdd scale mismatch at {mp}.m.{bi}"
            cmap = t_perm[f"{mp}.b{bi}"]
            assert cmap is not None
            z_perm = np.zeros(len(cmap), dtype=np.float64)
            z_src = z_y.double().cpu().numpy()
            for si, di in enumerate(cmap):
                z_perm[di] = z_src[si]
            w.blob(f"yolo.add.{add_idx}", pack_parts([pack_fast_add_params(z_perm)]))
            add_idx += 1
    assert add_idx == 16

    # 4. 4 W8A8 Dynamic Linears for C2PSA PSABlock (model.10.m.0)
    # Permute qkv output rows from [4 heads x (q32, k32, v64)] -> [Q(128), K(128), V(256)].
    qkv_perm: list[int] = []
    for h in range(4):
        qkv_perm.extend(range(h * 128, h * 128 + 32))       # Q: 4 x 32 = 128
    for h in range(4):
        qkv_perm.extend(range(h * 128 + 32, h * 128 + 64))  # K: 4 x 32 = 128
    for h in range(4):
        qkv_perm.extend(range(h * 128 + 64, h * 128 + 128)) # V: 4 x 64 = 256
    assert len(qkv_perm) == 512

    psa_specs = [
        ("model.10.m.0.attn.qkv.conv", qkv_perm),
        ("model.10.m.0.attn.proj.conv", None),
        ("model.10.m.0.ffn.0.conv", None),
        ("model.10.m.0.ffn.1.conv", None),
    ]
    for idx, (cname, rperm) in enumerate(psa_specs):
        parts = _pack_psa_w8a8_conv1x1(mods[cname], stats[cname]["H"], device, row_perm=rperm)
        w.blob(f"yolo.psa.lin.{idx}", pack_parts(parts))

    # 5. PSA Meta [in_dq(512 f32), out_q(512 f32), pe_w(9x256 f16), pe_b(256 f16)]
    s_bi, z_bi = tq["m10.b_in"]
    s_bo, z_bo = tq["m10.b_out"]
    in_dq = cat_f32(s_bi, -(z_bi * s_bi)).tobytes()
    out_q = cat_f32(1.0 / s_bo.clamp(min=1e-9), z_bo).tobytes()
    pe_conv = mods["model.10.m.0.attn.pe.conv"]
    assert isinstance(pe_conv, nn.Conv2d)
    # [256, 1, 3, 3] -> [9, 256] fp16 so each tap dy*3+dx is 4 contiguous HVX FP16 vectors.
    pe_w = np.ascontiguousarray(pe_conv.weight.detach().cpu().reshape(256, 9).T.numpy(), dtype="<f2").tobytes()
    pe_b = np.ascontiguousarray(pe_conv.bias.detach().cpu().reshape(256).numpy(), dtype="<f2").tobytes()
    w.blob("yolo.psa.meta", pack_parts([in_dq, out_q, pe_w, pe_b]))

    # 6. 9 Exact Static-u8 -> INT32 Final Head 1x1 Projections (cv2, cv3, cv4 x 3 levels)
    for idx, (cname, in_k) in enumerate(HEAD_I32_SPECS):
        s_in, z_in = tq[in_k]
        parts = _pack_i32_conv1x1(
            cname, mods[cname], stats[cname]["H"], s_in, z_in, in_map=t_perm[in_k], device=device, out_dir=out_dir
        )
        w.blob(f"yolo.head.i32.{idx}", pack_parts(parts))

    # 7. Proto Meta [s_proto(32 f32), z_proto(32 f32)]
    s_pr, z_pr = tq["proto.cv3"]
    w.blob("yolo.proto.meta", pack_parts([cat_f32(s_pr, z_pr).tobytes()]))

    w.finish({"model": "yolo11m_seg_640_coco", "recipe": recipe_name})
    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"Exported {output_path} ({size_mb:.2f} MiB, recipe={recipe_name}) in {time.time() - t0:.1f}s")
    return output_path


if __name__ == "__main__":
    export()
