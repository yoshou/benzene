"""Export RTMPose-l (coco-wholebody, 384x288, 133 kpts) to a benzene .hexmodel + .tab file.

Packs every blob in the exact order defined by benzene/include/benzene/protocol.h
(namespace benzene::protocol::rtmpose):
  - rtp.conv.0 .. rtp.conv.56   (57 static INT8 sat.ub Conv2d + per-channel FP16 SiLU)
  - rtp.dw.0 .. rtp.dw.17       (18 native-tile 5x5 DW INT8 + exact FP32 SiLU)
  - rtp.add.0 .. rtp.add.14     (15 native-quad signed residual adds in Stages 1..3)
  - rtp.ca.0 .. rtp.ca.3        (4 fused ChannelAttention blocks in Stages 1..4)
  - rtp.head.final              (final_layer 7x7 Conv 1024->133->160, 7 row-groups of deep INT8 streams)
  - rtp.head.lin.0 .. 3         (4 W8A8 GPTQ Linears: mlp.1, gau.uv, gau.o, fused cls_xy)
  - rtp.head.meta               (ScaleNorm g scalars, GAU gamma/beta, res_scale)

Usage:
  python -m benzene.models.rtmpose.export_hexmodel
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from benzene.kernels.gemm_w8a8 import SLICE_SCALE, gemm_w8a8_stream, int8_codes
from benzene.model_file import Writer, pack_parts
from benzene.models.rtmdet.cspnext import FP32
from benzene.models.rtmdet.cspnext_pack import (
    cat_f32,
    f32,
    pack_channel_attention,
    pack_dw5x5_silu,
    pack_sat_conv_silu,
    pack_signed_add,
    quantizer_from_stat,
    safe_post_quantizer,
    silu_post_from_out_stat,
)
from benzene.models.rtmdet.calibrate import HIST_BINS, _hist_add
from benzene.models.rtmdet.recipes import stem0_input_quantizer
from benzene.quantization import FORMATS, gptq, smooth_vector

from .calibrate import load_calibration
from .network import load_crop_rgb_u8, load_rtmpose
from .paths import COCO_IMAGES, COCO_WHOLEBODY_ANN, OUT_DIR, WEIGHTS
from .recipes import _quantize_final_layer_rtn, _quantize_linear_w8a8

# Exact ordered list of 57 backbone ConvBNAct modules (matches rtmpose.cpp!)
SAT_CONV_NAMES: list[str] = [
    "backbone.stem.0",
    "backbone.stem.1",
    "backbone.stem.2",
    "backbone.stage1.0",
    "backbone.stage1.1.main_conv",
    "backbone.stage1.1.short_conv",
]
for _i in range(3):
    SAT_CONV_NAMES += [f"backbone.stage1.1.blocks.{_i}.conv1", f"backbone.stage1.1.blocks.{_i}.conv2.pointwise_conv"]
SAT_CONV_NAMES += [
    "backbone.stage1.1.final_conv",
    "backbone.stage2.0",
    "backbone.stage2.1.main_conv",
    "backbone.stage2.1.short_conv",
]
for _i in range(6):
    SAT_CONV_NAMES += [f"backbone.stage2.1.blocks.{_i}.conv1", f"backbone.stage2.1.blocks.{_i}.conv2.pointwise_conv"]
SAT_CONV_NAMES += [
    "backbone.stage2.1.final_conv",
    "backbone.stage3.0",
    "backbone.stage3.1.main_conv",
    "backbone.stage3.1.short_conv",
]
for _i in range(6):
    SAT_CONV_NAMES += [f"backbone.stage3.1.blocks.{_i}.conv1", f"backbone.stage3.1.blocks.{_i}.conv2.pointwise_conv"]
SAT_CONV_NAMES += [
    "backbone.stage3.1.final_conv",
    "backbone.stage4.0",
    "backbone.stage4.1.conv1",
    "backbone.stage4.1.conv2",
    "backbone.stage4.2.main_conv",
    "backbone.stage4.2.short_conv",
]
for _i in range(3):
    SAT_CONV_NAMES += [f"backbone.stage4.2.blocks.{_i}.conv1", f"backbone.stage4.2.blocks.{_i}.conv2.pointwise_conv"]
SAT_CONV_NAMES += ["backbone.stage4.2.final_conv"]
assert len(SAT_CONV_NAMES) == 57

DW_NAMES: list[str] = (
    [f"backbone.stage1.1.blocks.{i}.conv2.depthwise_conv" for i in range(3)]
    + [f"backbone.stage2.1.blocks.{i}.conv2.depthwise_conv" for i in range(6)]
    + [f"backbone.stage3.1.blocks.{i}.conv2.depthwise_conv" for i in range(6)]
    + [f"backbone.stage4.2.blocks.{i}.conv2.depthwise_conv" for i in range(3)]
)
assert len(DW_NAMES) == 18

RES_ADD_BLOCKS: list[str] = (
    [f"backbone.stage1.1.blocks.{i}" for i in range(3)]
    + [f"backbone.stage2.1.blocks.{i}" for i in range(6)]
    + [f"backbone.stage3.1.blocks.{i}" for i in range(6)]
)
assert len(RES_ADD_BLOCKS) == 15

CA_NAMES: list[str] = [
    "backbone.stage1.1.attention",
    "backbone.stage2.1.attention",
    "backbone.stage3.1.attention",
    "backbone.stage4.2.attention",
]


@torch.no_grad()
def _collect_pre_ca_main_stats(net: nn.Module, out_dir: Path, device: str) -> dict[str, dict]:
    """Collect exact 128-crop post-ResAdd histograms for stage{1,2,3}.1.blocks[-1] entering ChannelAttention."""
    cache_path = out_dir / "pre_ca_stats.pt"
    if cache_path.exists():
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    with open(COCO_WHOLEBODY_ANN) as f:
        data = json.load(f)
    img_map = {im["id"]: im for im in data["images"]}
    anns = [a for a in data["annotations"] if a.get("iscrowd", 0) == 0 and a.get("num_keypoints", 0) > 0]
    anns.sort(key=lambda a: a["id"])
    calib_anns = anns[1000:1128]
    crops = [load_crop_rgb_u8(COCO_IMAGES / img_map[a["image_id"]]["file_name"], tuple(a["bbox"]))[0] for a in calib_anns]

    targets = {
        "backbone.stage1.1.blocks.2": net.backbone.stage1[1].blocks[2],
        "backbone.stage2.1.blocks.5": net.backbone.stage2[1].blocks[5],
        "backbone.stage3.1.blocks.5": net.backbone.stage3[1].blocks[5],
    }
    rec: dict[str, dict] = {}
    handles = []
    for k, m in targets.items():

        def _h1(_m, _inp, out, key=k):
            y = out.detach().float()
            mn, mx = y.amin(dim=(0, 2, 3)), y.amax(dim=(0, 2, 3))
            if key not in rec:
                rec[key] = {"min": mn.clone(), "max": mx.clone()}
            else:
                rec[key]["min"] = torch.minimum(rec[key]["min"], mn)
                rec[key]["max"] = torch.maximum(rec[key]["max"], mx)

        handles.append(m.register_forward_hook(_h1))

    for i in range(0, len(crops), 16):
        x = torch.from_numpy(np.stack(crops[i : i + 16], axis=0)).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32)
        net(x)
    for h in handles:
        h.remove()

    for r in rec.values():
        r["hist"] = torch.zeros((r["min"].shape[0], HIST_BINS), dtype=torch.int64, device=device)

    handles = []
    for k, m in targets.items():
        lo_o = rec[k]["min"].clamp(max=0.0)
        hi_o = rec[k]["max"].clamp(min=0.0)

        def _h2(_m, _inp, out, key=k, lo=lo_o, hi=hi_o):
            y = out.detach().float()
            _hist_add(rec[key]["hist"], y.permute(1, 0, 2, 3).reshape(y.shape[1], -1), lo, hi)

        handles.append(m.register_forward_hook(_h2))

    for i in range(0, len(crops), 16):
        x = torch.from_numpy(np.stack(crops[i : i + 16], axis=0)).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32)
        net(x)
    for h in handles:
        h.remove()

    res = {k: {"min": r["min"].cpu(), "max": r["max"].cpu(), "hist": r["hist"].cpu()} for k, r in rec.items()}
    torch.save(res, cache_path)
    return res


def _gemm_stream_with_zp(codes: np.ndarray, z_in_k: np.ndarray) -> bytes:
    """Pack int8 [N, K] weight stream with per-channel uint8 zero-point bias2 = -sum_k(w[n,k] * z_in[k])."""
    n, k = codes.shape
    assert n % 32 == 0 and k % 32 == 0 and len(z_in_k) == k
    z64 = z_in_k.astype(np.int64)
    out = []
    for cb in range(n // 32):
        blk = codes[cb * 32 : (cb + 1) * 32]  # [32, K]
        tiles = blk.reshape(32, k // 32, 8, 4).transpose(1, 2, 0, 3)  # kt, k/4, c, k%4
        out.append(np.ascontiguousarray(tiles).astype(np.int8).tobytes())
        zp_sum = (blk.astype(np.int64) * z64[None, :]).sum(axis=1)
        assert np.abs(zp_sum).max() < (1 << 30), f"zp_sum int32 overflow: {np.abs(zp_sum).max()}"
        bias2 = ((-zp_sum) & 0xFFFFFFFF).astype(np.uint32)
        for s in SLICE_SCALE:
            out.append(np.concatenate([np.full(32, s, np.uint32), bias2]).tobytes())
    return b"".join(out)


def _pack_final_conv(mod: nn.Conv2d, s_in: torch.Tensor, z_in: torch.Tensor) -> list[bytes]:
    """Pack head.final_layer (1024 -> 133->160, 7x7) as 7 dy row-groups of K=7168 deep int8 streams."""
    _, codes_raw, s_w_raw = _quantize_final_layer_rtn(mod, s_in)
    co = mod.out_channels  # 133
    co_pad = 160
    codes_4d = np.zeros((co_pad, 1024, 7, 7), dtype=np.int8)
    codes_4d[:co] = codes_raw.numpy()

    z_in_np = z_in.double().cpu().round().clamp(0, 255).to(torch.int64).numpy()  # [1024]
    z_in_row = np.tile(z_in_np, 7)  # [7168] for dx=0..6

    dy_streams = []
    for dy in range(7):
        # Order K as (dx=0..6, c=0..1023) matching PackFinal7Stage!
        w_dy = np.ascontiguousarray(codes_4d[:, :, dy, :].transpose(0, 2, 1).reshape(co_pad, 7 * 1024))
        dy_streams.append(_gemm_stream_with_zp(w_dy, z_in_row))
    w_all = b"".join(dy_streams)

    col_scales = np.zeros(co_pad, dtype=np.float32)
    col_scales[:co] = s_w_raw.float().cpu().numpy()
    bias = np.zeros(co_pad, dtype=np.float32)
    if mod.bias is not None:
        bias[:co] = mod.bias.detach().float().cpu().numpy()

    scales_bias = cat_f32(col_scales, bias).tobytes()
    pad_codes = z_in_np.astype(np.uint8).tobytes()
    assert len(pad_codes) == 1024
    return [w_all, scales_bias, pad_codes]


def _pack_w8a8_linear(
    w_codes: np.ndarray,
    col_scales: np.ndarray,
    bias: np.ndarray,
    inv_smooth: np.ndarray,
    k_pad: int | None = None,
) -> list[bytes]:
    n, k = w_codes.shape
    kp = k_pad if k_pad is not None else k
    assert n % 32 == 0 and kp % 64 == 0
    if kp != k:
        c_pad = np.zeros((n, kp), dtype=np.int8)
        c_pad[:, :k] = w_codes
        is_pad = np.ones(kp, dtype=np.float32)
        is_pad[:k] = inv_smooth
        w_codes = c_pad
        inv_smooth = is_pad
    stream = gemm_w8a8_stream(w_codes)
    sb = cat_f32(col_scales, bias).tobytes()
    return [stream, sb, f32(inv_smooth).tobytes()]


@torch.no_grad()
def export(
    output_path: Path = OUT_DIR / "rtmpose_l_wholebody.hexmodel",
    weights_path: Path = WEIGHTS,
    device: str = "cuda:0",
    out_dir: Path = OUT_DIR,
) -> Path:
    t0 = time.time()
    net = load_rtmpose(weights_path, device=device, precision=FP32, fold_bn=True)
    stats, out_stats = load_calibration(out_dir / "calib.pt", device="cpu")
    pre_ca_stats = _collect_pre_ca_main_stats(net, out_dir, device)
    mods = dict(net.named_modules())

    pre_q: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for name in SAT_CONV_NAMES:
        pre_q[name] = quantizer_from_stat(out_stats[f"{name}.conv"], signed=True)

    def conv_out_q(prod: str, stat_key: str | None = None, slice_range: tuple[int, int] | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        if stat_key is not None:
            s, z = quantizer_from_stat(stats[stat_key], signed=True)
            if slice_range is not None:
                s = s[slice_range[0] : slice_range[1]]
                z = z[slice_range[0] : slice_range[1]]
        else:
            s, z = silu_post_from_out_stat(out_stats[f"{prod}.conv"])
        return safe_post_quantizer(s, z, pre_q[prod][0])

    tq: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    tq["input"] = tuple(t.double().cpu() for t in stem0_input_quantizer())
    tq["stem.0"] = conv_out_q("backbone.stem.0", "backbone.stem.1.conv")
    tq["stem.1"] = conv_out_q("backbone.stem.1", "backbone.stem.2.conv")
    tq["stem.2"] = conv_out_q("backbone.stem.2", "backbone.stage1.0.conv")

    def wire_csp(prefix: str, out_tensor: str, n_blocks: int, add_id: bool, out_stat_key: str):
        tq[f"{prefix}.short"] = conv_out_q(f"{prefix}.short_conv", None)
        tq[f"{prefix}.b_in.0"] = conv_out_q(f"{prefix}.main_conv", f"{prefix}.blocks.0.conv1.conv")
        for bi in range(n_blocks):
            b = f"{prefix}.blocks.{bi}"
            tq[f"{b}.c1"] = conv_out_q(f"{b}.conv1", f"{b}.conv2.depthwise_conv.conv")
            tq[f"{b}.dw"] = quantizer_from_stat(stats[f"{b}.conv2.pointwise_conv.conv"], signed=True)
            if add_id:
                tq[f"{b}.pw"] = conv_out_q(f"{b}.conv2.pointwise_conv", None)
                if bi + 1 < n_blocks:
                    tq[f"{prefix}.b_in.{bi + 1}"] = quantizer_from_stat(stats[f"{prefix}.blocks.{bi + 1}.conv1.conv"], signed=True)
                else:
                    tq[f"{prefix}.main_end"] = quantizer_from_stat(pre_ca_stats[b], signed=True)
            else:
                if bi + 1 < n_blocks:
                    tq[f"{prefix}.b_in.{bi + 1}"] = conv_out_q(f"{b}.conv2.pointwise_conv", f"{prefix}.blocks.{bi + 1}.conv1.conv")
                else:
                    tq[f"{prefix}.main_end"] = conv_out_q(f"{b}.conv2.pointwise_conv", None)
        tq[f"{prefix}.cat_in"] = (
            torch.cat([tq[f"{prefix}.main_end"][0], tq[f"{prefix}.short"][0]]),
            torch.cat([tq[f"{prefix}.main_end"][1], tq[f"{prefix}.short"][1]]),
        )
        tq[f"{prefix}.final_in"] = quantizer_from_stat(stats[f"{prefix}.final_conv.conv"], signed=True)
        tq[out_tensor] = conv_out_q(f"{prefix}.final_conv", out_stat_key)

    tq["s1.in"] = conv_out_q("backbone.stage1.0", "backbone.stage1.1.main_conv.conv")
    wire_csp("backbone.stage1.1", "s1.out", 3, True, "backbone.stage2.0.conv")

    tq["s2.in"] = conv_out_q("backbone.stage2.0", "backbone.stage2.1.main_conv.conv")
    wire_csp("backbone.stage2.1", "s2.out", 6, True, "backbone.stage3.0.conv")

    tq["s3.in"] = conv_out_q("backbone.stage3.0", "backbone.stage3.1.main_conv.conv")
    wire_csp("backbone.stage3.1", "s3.out", 6, True, "backbone.stage4.0.conv")

    tq["s4.in"] = conv_out_q("backbone.stage4.0", "backbone.stage4.1.conv1.conv")
    tq["spp.mid"] = conv_out_q("backbone.stage4.1.conv1", "backbone.stage4.1.conv2.conv", (0, 512))
    tq["spp.cat"] = (torch.cat([tq["spp.mid"][0]] * 4), torch.cat([tq["spp.mid"][1]] * 4))
    tq["s4.spp"] = conv_out_q("backbone.stage4.1.conv2", "backbone.stage4.2.main_conv.conv")
    wire_csp("backbone.stage4.2", "s4.out", 3, False, "head.final_layer")

    conv_io: dict[str, tuple[str, str]] = {
        "backbone.stem.0": ("input", "stem.0"),
        "backbone.stem.1": ("stem.0", "stem.1"),
        "backbone.stem.2": ("stem.1", "stem.2"),
        "backbone.stage1.0": ("stem.2", "s1.in"),
        "backbone.stage2.0": ("s1.out", "s2.in"),
        "backbone.stage3.0": ("s2.out", "s3.in"),
        "backbone.stage4.0": ("s3.out", "s4.in"),
        "backbone.stage4.1.conv1": ("s4.in", "spp.mid"),
        "backbone.stage4.1.conv2": ("spp.cat", "s4.spp"),
    }
    for prefix, in_k, out_k, nb, add_id in (
        ("backbone.stage1.1", "s1.in", "s1.out", 3, True),
        ("backbone.stage2.1", "s2.in", "s2.out", 6, True),
        ("backbone.stage3.1", "s3.in", "s3.out", 6, True),
        ("backbone.stage4.2", "s4.spp", "s4.out", 3, False),
    ):
        conv_io[f"{prefix}.main_conv"] = (in_k, f"{prefix}.b_in.0")
        conv_io[f"{prefix}.short_conv"] = (in_k, f"{prefix}.short")
        for bi in range(nb):
            b = f"{prefix}.blocks.{bi}"
            conv_io[f"{b}.conv1"] = (f"{prefix}.b_in.{bi}", f"{b}.c1")
            pw_out = f"{b}.pw" if add_id else (f"{prefix}.b_in.{bi + 1}" if bi + 1 < nb else f"{prefix}.main_end")
            conv_io[f"{b}.conv2.pointwise_conv"] = (f"{b}.dw", pw_out)
        conv_io[f"{prefix}.final_conv"] = (f"{prefix}.final_in", out_k)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    w = Writer(output_path)
    # 1. 57 SAT Convs
    for idx, name in enumerate(SAT_CONV_NAMES):
        conv_name = f"{name}.conv"
        in_k, out_k = conv_io[name]
        parts = pack_sat_conv_silu(
            conv_name,
            mods[conv_name],
            stats[conv_name],
            *tq[in_k],
            *pre_q[name],
            *tq[out_k],
            device=device,
            out_dir=out_dir,
            is_stem0=(idx == 0),
        )
        w.blob(f"rtp.conv.{idx}", pack_parts(parts))

    # 2. 18 DW 5x5 Convs
    for idx, name in enumerate(DW_NAMES):
        conv_name = f"{name}.conv"
        b = name.rsplit(".conv2.depthwise_conv", 1)[0]
        parts = pack_dw5x5_silu(conv_name, mods[conv_name], stats[conv_name], *tq[f"{b}.c1"], *tq[f"{b}.dw"], out_dir)
        w.blob(f"rtp.dw.{idx}", pack_parts(parts))

    # 3. 15 Residual Adds
    for idx, b in enumerate(RES_ADD_BLOCKS):
        prefix, bi_s = b.rsplit(".blocks.", 1)
        bi = int(bi_s)
        nb = 3 if "stage1" in prefix else 6
        out_k = f"{prefix}.b_in.{bi + 1}" if bi + 1 < nb else f"{prefix}.main_end"
        parts = pack_signed_add(*tq[f"{b}.pw"], *tq[f"{prefix}.b_in.{bi}"], *tq[out_k])
        w.blob(f"rtp.add.{idx}", pack_parts(parts))

    # 4. 4 ChannelAttentions
    for idx, name in enumerate(CA_NAMES):
        prefix = name.rsplit(".attention", 1)[0]
        parts = pack_channel_attention(mods[f"{name}.fc"], *tq[f"{prefix}.cat_in"], *tq[f"{prefix}.final_in"])
        w.blob(f"rtp.ca.{idx}", pack_parts(parts))

    # 5. head.final_layer (7x7 Conv 1024 -> 133->160)
    parts = _pack_final_conv(mods["head.final_layer"], *tq["s4.out"])
    w.blob("rtp.head.final", pack_parts(parts))

    # 6. 4 Head W8A8 Linears: 0=mlp.1 (108->128 pad -> 256), 1=gau.uv (256->1152), 2=gau.o (512->256), 3=fused cls_xy (256->1344)
    for lin_idx, lname in enumerate(("head.mlp.1", "head.gau.uv", "head.gau.o")):
        mod = mods[lname]
        rec = _quantize_linear_w8a8(lname, mod, stats[lname], device=device, out_dir=out_dir)
        codes, sc = int8_codes(rec)
        inv_s = (1.0 / rec["smooth"].float()).numpy()
        bias = np.zeros(mod.out_features, dtype=np.float32) if mod.bias is None else f32(mod.bias)
        kp = 128 if lin_idx == 0 else None
        w.blob(f"rtp.head.lin.{lin_idx}", pack_parts(_pack_w8a8_linear(codes, sc, bias, inv_s, k_pad=kp)))

    # Fused cls_xy (cls_x [576, 256] + cls_y [768, 256] = [1344, 256] sharing identical input!)
    mod_x, mod_y = mods["head.cls_x"], mods["head.cls_y"]
    st_x = stats["head.cls_x"]
    w_xy = torch.cat([mod_x.weight.detach().float(), mod_y.weight.detach().float()], dim=0).to(device)
    s_ch = smooth_vector(st_x["amax"].to(device), w_xy, 0.5)
    inv_s_t = 1.0 / s_ch
    H_xy = st_x["H"].float().to(device) * inv_s_t[:, None] * inv_s_t[None, :]
    q_xy, sc_xy = gptq(w_xy * s_ch[None, :], H_xy, FORMATS["int8_pc"])
    codes_xy, sc_xy_np = int8_codes({"w": q_xy.cpu(), "scales": sc_xy.cpu()})
    bias_xy = np.zeros(w_xy.shape[0], dtype=np.float32)
    w.blob("rtp.head.lin.3", pack_parts(_pack_w8a8_linear(codes_xy, sc_xy_np, bias_xy, f32(inv_s_t))))

    # 7. head.meta: [mlp_g (1), gau_g (1), gamma0 (128), gamma1 (128), beta0 (128), beta1 (128), res_scale (256)]
    scalars = cat_f32(
        net.head.mlp[0].g,
        net.head.gau.ln.g,
        net.head.gau.gamma[0],
        net.head.gau.gamma[1],
        net.head.gau.beta[0],
        net.head.gau.beta[1],
        net.head.gau.res_scale.scale,
    )
    assert scalars.size == 770
    w.blob("rtp.head.meta", pack_parts([scalars.tobytes()]))
    w.finish({"model": "rtmpose_l_384x288_coco_wholebody"})

    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"Exported {output_path} ({size_mb:.2f} MiB) in {time.time() - t0:.1f}s")
    return output_path


if __name__ == "__main__":
    export()
