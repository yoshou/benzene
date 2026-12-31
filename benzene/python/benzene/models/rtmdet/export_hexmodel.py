"""Export RTMDet-m (coco-person, 640x640) to a benzene .hexmodel + .tab file.

Packs every blob in the exact order defined by benzene/include/benzene/protocol.h
(namespace benzene::protocol::rtmdet):
  - rtm.conv.0 .. rtm.conv.91   (92 static INT8 sat.ub Conv2d + per-channel FP16 SiLU)
  - rtm.dw.0 .. rtm.dw.19       (20 native-tile 5x5 DW INT8 + exact FP32 SiLU)
  - rtm.add.0 .. rtm.add.9      (10 native-quad signed residual adds in Stages 1..3)
  - rtm.ca.0 .. rtm.ca.3        (4 fused ChannelAttention blocks in Stages 1..4)
  - rtm.head.out                (FP32 rtm_cls 192->1 & rtm_reg 192->4 weights/biases with folded in_q)

Usage:
  python -m benzene.models.rtmdet.export_hexmodel
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from benzene.kernels.planar_int8 import (
    cat_f32,
    pack_channel_attention,
    pack_dw5x5_silu,
    pack_sat_conv_silu,
    pack_signed_add,
    quantizer_from_stat,
    safe_post_quantizer,
    silu_post_from_out_stat,
    silu_vlut_pre_post,
)
from benzene.model_file import Writer, pack_parts
from benzene.models.cspnext.network import FP32
from benzene.models.cspnext.quantization import stem0_input_delta, stem0_input_quantizer

from .calibrate import load_calibration
from .network import load_rtmdet
from .paths import OUT_DIR, WEIGHTS

# Exact ordered list of 92 standard ConvBNAct modules (matches rtmdet.cpp!)
SAT_CONV_NAMES: list[str] = [
    # Stem (0..2)
    "backbone.stem.0",
    "backbone.stem.1",
    "backbone.stem.2",
    # Stage 1 (3..10)
    "backbone.stage1.0",
    "backbone.stage1.1.main_conv",
    "backbone.stage1.1.short_conv",
    "backbone.stage1.1.blocks.0.conv1",
    "backbone.stage1.1.blocks.0.conv2.pointwise_conv",
    "backbone.stage1.1.blocks.1.conv1",
    "backbone.stage1.1.blocks.1.conv2.pointwise_conv",
    "backbone.stage1.1.final_conv",
    # Stage 2 (11..22)
    "backbone.stage2.0",
    "backbone.stage2.1.main_conv",
    "backbone.stage2.1.short_conv",
    "backbone.stage2.1.blocks.0.conv1",
    "backbone.stage2.1.blocks.0.conv2.pointwise_conv",
    "backbone.stage2.1.blocks.1.conv1",
    "backbone.stage2.1.blocks.1.conv2.pointwise_conv",
    "backbone.stage2.1.blocks.2.conv1",
    "backbone.stage2.1.blocks.2.conv2.pointwise_conv",
    "backbone.stage2.1.blocks.3.conv1",
    "backbone.stage2.1.blocks.3.conv2.pointwise_conv",
    "backbone.stage2.1.final_conv",
    # Stage 3 (23..34)
    "backbone.stage3.0",
    "backbone.stage3.1.main_conv",
    "backbone.stage3.1.short_conv",
    "backbone.stage3.1.blocks.0.conv1",
    "backbone.stage3.1.blocks.0.conv2.pointwise_conv",
    "backbone.stage3.1.blocks.1.conv1",
    "backbone.stage3.1.blocks.1.conv2.pointwise_conv",
    "backbone.stage3.1.blocks.2.conv1",
    "backbone.stage3.1.blocks.2.conv2.pointwise_conv",
    "backbone.stage3.1.blocks.3.conv1",
    "backbone.stage3.1.blocks.3.conv2.pointwise_conv",
    "backbone.stage3.1.final_conv",
    # Stage 4 (35..44)
    "backbone.stage4.0",
    "backbone.stage4.1.conv1",
    "backbone.stage4.1.conv2",
    "backbone.stage4.2.main_conv",
    "backbone.stage4.2.short_conv",
    "backbone.stage4.2.blocks.0.conv1",
    "backbone.stage4.2.blocks.0.conv2.pointwise_conv",
    "backbone.stage4.2.blocks.1.conv1",
    "backbone.stage4.2.blocks.1.conv2.pointwise_conv",
    "backbone.stage4.2.final_conv",
    # PAFPN Top-Down (45..60)
    "neck.reduce_layers.0",
    "neck.top_down_blocks.0.main_conv",
    "neck.top_down_blocks.0.short_conv",
    "neck.top_down_blocks.0.blocks.0.conv1",
    "neck.top_down_blocks.0.blocks.0.conv2.pointwise_conv",
    "neck.top_down_blocks.0.blocks.1.conv1",
    "neck.top_down_blocks.0.blocks.1.conv2.pointwise_conv",
    "neck.top_down_blocks.0.final_conv",
    "neck.reduce_layers.1",
    "neck.top_down_blocks.1.main_conv",
    "neck.top_down_blocks.1.short_conv",
    "neck.top_down_blocks.1.blocks.0.conv1",
    "neck.top_down_blocks.1.blocks.0.conv2.pointwise_conv",
    "neck.top_down_blocks.1.blocks.1.conv1",
    "neck.top_down_blocks.1.blocks.1.conv2.pointwise_conv",
    "neck.top_down_blocks.1.final_conv",
    # PAFPN Bottom-Up (61..76)
    "neck.downsamples.0",
    "neck.bottom_up_blocks.0.main_conv",
    "neck.bottom_up_blocks.0.short_conv",
    "neck.bottom_up_blocks.0.blocks.0.conv1",
    "neck.bottom_up_blocks.0.blocks.0.conv2.pointwise_conv",
    "neck.bottom_up_blocks.0.blocks.1.conv1",
    "neck.bottom_up_blocks.0.blocks.1.conv2.pointwise_conv",
    "neck.bottom_up_blocks.0.final_conv",
    "neck.downsamples.1",
    "neck.bottom_up_blocks.1.main_conv",
    "neck.bottom_up_blocks.1.short_conv",
    "neck.bottom_up_blocks.1.blocks.0.conv1",
    "neck.bottom_up_blocks.1.blocks.0.conv2.pointwise_conv",
    "neck.bottom_up_blocks.1.blocks.1.conv1",
    "neck.bottom_up_blocks.1.blocks.1.conv2.pointwise_conv",
    "neck.bottom_up_blocks.1.final_conv",
    # Out convs (77..79)
    "neck.out_convs.0",
    "neck.out_convs.1",
    "neck.out_convs.2",
    # SepBNHead cls_convs (80..85)
    "bbox_head.cls_convs.0.0",
    "bbox_head.cls_convs.0.1",
    "bbox_head.cls_convs.1.0",
    "bbox_head.cls_convs.1.1",
    "bbox_head.cls_convs.2.0",
    "bbox_head.cls_convs.2.1",
    # SepBNHead reg_convs (86..91)
    "bbox_head.reg_convs.0.0",
    "bbox_head.reg_convs.0.1",
    "bbox_head.reg_convs.1.0",
    "bbox_head.reg_convs.1.1",
    "bbox_head.reg_convs.2.0",
    "bbox_head.reg_convs.2.1",
]
assert len(SAT_CONV_NAMES) == 92

DW_NAMES: list[str] = [
    "backbone.stage1.1.blocks.0.conv2.depthwise_conv",
    "backbone.stage1.1.blocks.1.conv2.depthwise_conv",
    "backbone.stage2.1.blocks.0.conv2.depthwise_conv",
    "backbone.stage2.1.blocks.1.conv2.depthwise_conv",
    "backbone.stage2.1.blocks.2.conv2.depthwise_conv",
    "backbone.stage2.1.blocks.3.conv2.depthwise_conv",
    "backbone.stage3.1.blocks.0.conv2.depthwise_conv",
    "backbone.stage3.1.blocks.1.conv2.depthwise_conv",
    "backbone.stage3.1.blocks.2.conv2.depthwise_conv",
    "backbone.stage3.1.blocks.3.conv2.depthwise_conv",
    "backbone.stage4.2.blocks.0.conv2.depthwise_conv",
    "backbone.stage4.2.blocks.1.conv2.depthwise_conv",
    "neck.top_down_blocks.0.blocks.0.conv2.depthwise_conv",
    "neck.top_down_blocks.0.blocks.1.conv2.depthwise_conv",
    "neck.top_down_blocks.1.blocks.0.conv2.depthwise_conv",
    "neck.top_down_blocks.1.blocks.1.conv2.depthwise_conv",
    "neck.bottom_up_blocks.0.blocks.0.conv2.depthwise_conv",
    "neck.bottom_up_blocks.0.blocks.1.conv2.depthwise_conv",
    "neck.bottom_up_blocks.1.blocks.0.conv2.depthwise_conv",
    "neck.bottom_up_blocks.1.blocks.1.conv2.depthwise_conv",
]
assert len(DW_NAMES) == 20

RES_ADD_BLOCKS: list[str] = [
    "backbone.stage1.1.blocks.0",
    "backbone.stage1.1.blocks.1",
    "backbone.stage2.1.blocks.0",
    "backbone.stage2.1.blocks.1",
    "backbone.stage2.1.blocks.2",
    "backbone.stage2.1.blocks.3",
    "backbone.stage3.1.blocks.0",
    "backbone.stage3.1.blocks.1",
    "backbone.stage3.1.blocks.2",
    "backbone.stage3.1.blocks.3",
]
assert len(RES_ADD_BLOCKS) == 10

CA_NAMES: list[str] = [
    "backbone.stage1.1.attention",
    "backbone.stage2.1.attention",
    "backbone.stage3.1.attention",
    "backbone.stage4.2.attention",
]


@torch.no_grad()
def export(
    output_path: Path = OUT_DIR / "rtmdet_m_person.hexmodel",
    weights_path: Path = WEIGHTS,
    device: str = "cuda:0",
    out_dir: Path = OUT_DIR,
) -> Path:
    t0 = time.time()
    net = load_rtmdet(weights_path, device=device, precision=FP32, fold_bn=True)
    stats, out_stats = load_calibration(out_dir / "calib.pt", device="cpu")
    mods = dict(net.named_modules())

    # ------------------------------------------------------------------
    # Hybrid vlut32 (g16_u7) + sensitive-layer per-channel (stage4, out_convs, bbox_head):
    #   - Stem, Stages 1..3, PAFPN: sorted-channel group-16 u7->u8 vlut32 (8 ops, 2x finer ch grouping!)
    #   - Stage 4 (20x20), neck.out_convs, bbox_head.{cls,reg}_convs: per-channel FP16 SiLU (preserves full AP/APl!)
    # ------------------------------------------------------------------
    def is_pc_layer(name: str) -> bool:
        return (
            name.startswith("backbone.stage4.")
            or name.startswith("neck.out_convs.")
            or name.startswith("bbox_head.")
        )

    def make_perm(key: np.ndarray) -> list[int]:
        order = np.argsort(key)
        inv = [0] * len(order)
        for slot, ch in enumerate(order):
            inv[int(ch)] = slot
        return inv

    def sort_key(conv_name: str) -> np.ndarray:
        return out_stats[conv_name]["max"].double().cpu().clamp(min=0.0).numpy()

    def safe_res_out(s_o: torch.Tensor, z_o: torch.Tensor, s_a: torch.Tensor, s_b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        min_s = torch.maximum(s_a, s_b) / 64.0
        need = s_o < min_s
        if bool(need.any()):
            old_lo = -z_o * s_o
            s_o = torch.where(need, min_s, s_o)
            z_o = torch.where(need, (-old_lo / s_o).round().clamp(0.0, 255.0), z_o)
        return s_o, z_o

    # 1) Build exact zero-cost channel permutation maps per tensor (t_perm[key][orig_ch] = dst_slot)
    t_perm: dict[str, list[int] | None] = {"input": None}
    for tkey, cname in (
        ("stem.0", "backbone.stem.0.conv"),
        ("stem.1", "backbone.stem.1.conv"),
        ("stem.2", "backbone.stem.2.conv"),
        ("s1.in", "backbone.stage1.0.conv"),
        ("s2.in", "backbone.stage2.0.conv"),
        ("s3.in", "backbone.stage3.0.conv"),
        ("red0", "neck.reduce_layers.0.conv"),
        ("red1", "neck.reduce_layers.1.conv"),
        ("bu0.down", "neck.downsamples.0.conv"),
        ("bu1.down", "neck.downsamples.1.conv"),
    ):
        t_perm[tkey] = make_perm(sort_key(cname))

    for tkey, c in (
        ("s4.in", 768),
        ("spp.mid", 384),
        ("spp.cat", 1536),
        ("s4.spp", 768),
        ("c5", 768),
        ("h0.out", 192),
        ("h1.out", 192),
        ("h2.out", 192),
    ):
        t_perm[tkey] = list(range(c))
    for lvl in range(3):
        for suf in ("cls0", "cls1", "reg0", "reg1"):
            t_perm[f"h{lvl}.{suf}"] = list(range(192))

    def build_csp_perms(prefix: str, out_tensor: str, n_blocks: int, add_id: bool, is_pc: bool):
        mid = mods[f"{prefix}.main_conv.conv"].out_channels
        out_c = mods[f"{prefix}.final_conv.conv"].out_channels
        mid_pad = ((mid + 31) // 32) * 32
        if is_pc:
            id_mid = list(range(mid))
            t_perm[f"{prefix}.short"] = id_mid
            for bi in range(n_blocks):
                b = f"{prefix}.blocks.{bi}"
                t_perm[f"{prefix}.b_in.{bi}"] = id_mid
                t_perm[f"{b}.c1"] = id_mid
                t_perm[f"{b}.dw"] = id_mid
                if add_id:
                    t_perm[f"{b}.pw"] = id_mid
            t_perm[f"{prefix}.main_end"] = id_mid
            cat_p = id_mid + [mid_pad + x for x in id_mid]
            t_perm[f"{prefix}.cat_in"] = cat_p
            t_perm[f"{prefix}.final_in"] = cat_p
            t_perm[out_tensor] = list(range(out_c))
            return

        t_perm[f"{prefix}.short"] = make_perm(sort_key(f"{prefix}.short_conv.conv"))
        if add_id:
            sconvs = [f"{prefix}.main_conv.conv"] + [
                f"{prefix}.blocks.{bi}.conv2.pointwise_conv.conv" for bi in range(n_blocks)
            ]
            res_p = make_perm(np.stack([sort_key(n) for n in sconvs], axis=0).max(axis=0))
            for bi in range(n_blocks):
                t_perm[f"{prefix}.b_in.{bi}"] = res_p
                t_perm[f"{prefix}.blocks.{bi}.pw"] = res_p
            t_perm[f"{prefix}.main_end"] = res_p
        else:
            t_perm[f"{prefix}.b_in.0"] = make_perm(sort_key(f"{prefix}.main_conv.conv"))
            for bi in range(n_blocks):
                p_pw = make_perm(sort_key(f"{prefix}.blocks.{bi}.conv2.pointwise_conv.conv"))
                if bi + 1 < n_blocks:
                    t_perm[f"{prefix}.b_in.{bi + 1}"] = p_pw
                else:
                    t_perm[f"{prefix}.main_end"] = p_pw

        for bi in range(n_blocks):
            b = f"{prefix}.blocks.{bi}"
            k1 = sort_key(f"{b}.conv1.conv")
            k2 = sort_key(f"{b}.conv2.depthwise_conv.conv")
            blk_p = make_perm(np.maximum(k1 / (np.median(k1) + 1e-6), k2 / (np.median(k2) + 1e-6)))
            t_perm[f"{b}.c1"] = blk_p
            t_perm[f"{b}.dw"] = blk_p

        cat_p = t_perm[f"{prefix}.main_end"] + [mid_pad + x for x in t_perm[f"{prefix}.short"]]
        t_perm[f"{prefix}.cat_in"] = cat_p
        t_perm[f"{prefix}.final_in"] = cat_p
        t_perm[out_tensor] = make_perm(sort_key(f"{prefix}.final_conv.conv"))

    build_csp_perms("backbone.stage1.1", "s1.out", 2, True, False)
    build_csp_perms("backbone.stage2.1", "c3", 4, True, False)
    build_csp_perms("backbone.stage3.1", "c4", 4, True, False)
    build_csp_perms("backbone.stage4.2", "c5", 2, False, True)
    t_perm["td0.cat"] = t_perm["red0"] + [384 + x for x in t_perm["c4"]]
    build_csp_perms("neck.top_down_blocks.0", "td0.out", 2, False, False)
    t_perm["td1.cat"] = t_perm["red1"] + [192 + x for x in t_perm["c3"]]
    build_csp_perms("neck.top_down_blocks.1", "p3", 2, False, False)
    t_perm["bu0.cat"] = t_perm["bu0.down"] + [192 + x for x in t_perm["red1"]]
    build_csp_perms("neck.bottom_up_blocks.0", "p4", 2, False, False)
    t_perm["bu1.cat"] = t_perm["bu1.down"] + [384 + x for x in t_perm["red0"]]
    build_csp_perms("neck.bottom_up_blocks.1", "p5", 2, False, False)

    # 2) Build canonical per-tensor (s, z) + pre-SiLU quantizers (group-32 u8 vlut32 or pc)
    pre_q: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    dw_pre_q: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    tq: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    tq["input"] = tuple(t.double().cpu() for t in stem0_input_quantizer())

    def conv_out_q(
        prod: str,
        out_tensor: str,
        stat_key: str | None = None,
        slice_range: tuple[int, int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cname = f"{prod}.conv"
        if is_pc_layer(prod):
            pre_q[prod] = quantizer_from_stat(out_stats[cname], signed=True)
            if stat_key is not None:
                s, z = quantizer_from_stat(stats[stat_key], signed=True)
                if slice_range is not None:
                    s = s[slice_range[0] : slice_range[1]]
                    z = z[slice_range[0] : slice_range[1]]
            else:
                s, z = silu_post_from_out_stat(out_stats[cname])
            return safe_post_quantizer(s, z, pre_q[prod][0])
        sp, zp, so, zo = silu_vlut_pre_post(
            out_stats[cname],
            group_size=16,
            ch_map=t_perm[out_tensor],
            qmax=127,
            pre_alphas=(1.0, 0.96, 0.92, 0.88),
            post_alphas=(1.0, 0.98, 0.95),
        )
        pre_q[prod] = (sp, zp)
        return (so, zo)

    tq["stem.0"] = conv_out_q("backbone.stem.0", "stem.0", "backbone.stem.1.conv")
    tq["stem.1"] = conv_out_q("backbone.stem.1", "stem.1", "backbone.stem.2.conv")
    tq["stem.2"] = conv_out_q("backbone.stem.2", "stem.2", "backbone.stage1.0.conv")

    # Helper to wire a CSPLayer's canonical tensor quantizers
    def wire_csp(prefix: str, in_tensor: str, out_tensor: str, n_blocks: int, add_id: bool, has_ca: bool, out_stat_key: str | None = None):
        mid = mods[f"{prefix}.main_conv.conv"].out_channels
        tq[f"{prefix}.short"] = conv_out_q(
            f"{prefix}.short_conv",
            f"{prefix}.short",
            None if has_ca else f"{prefix}.final_conv.conv",
            None if has_ca else (mid, 2 * mid),
        )
        tq[f"{prefix}.b_in.0"] = conv_out_q(f"{prefix}.main_conv", f"{prefix}.b_in.0", f"{prefix}.blocks.0.conv1.conv")
        for bi in range(n_blocks):
            b = f"{prefix}.blocks.{bi}"
            tq[f"{b}.c1"] = conv_out_q(f"{b}.conv1", f"{b}.c1", f"{b}.conv2.depthwise_conv.conv")
            dw_mod_name = f"{b}.conv2.depthwise_conv"
            if is_pc_layer(dw_mod_name):
                s_dw, z_dw = quantizer_from_stat(stats[f"{b}.conv2.pointwise_conv.conv"], signed=True)
                tq[f"{b}.dw"] = (s_dw, z_dw)
            else:
                sp_dw, zp_dw, so_dw, zo_dw = silu_vlut_pre_post(
                    out_stats[f"{dw_mod_name}.conv"],
                    group_size=16,
                    ch_map=t_perm[f"{b}.dw"],
                    qmax=127,
                    pre_alphas=(1.0, 0.96, 0.92, 0.88),
                    post_alphas=(1.0, 0.98, 0.95),
                )
                dw_pre_q[dw_mod_name] = (sp_dw, zp_dw)
                tq[f"{b}.dw"] = (so_dw, zo_dw)
            if add_id:
                tq[f"{b}.pw"] = conv_out_q(f"{b}.conv2.pointwise_conv", f"{b}.pw", None)
                if bi + 1 < n_blocks:
                    s_o, z_o = quantizer_from_stat(stats[f"{prefix}.blocks.{bi + 1}.conv1.conv"], signed=True)
                    tq[f"{prefix}.b_in.{bi + 1}"] = safe_res_out(s_o, z_o, tq[f"{b}.pw"][0], tq[f"{prefix}.b_in.{bi}"][0])
                else:
                    s_o, z_o = quantizer_from_stat(out_stats[b], signed=True)
                    tq[f"{prefix}.main_end"] = safe_res_out(s_o, z_o, tq[f"{b}.pw"][0], tq[f"{prefix}.b_in.{bi}"][0])
            else:
                if bi + 1 < n_blocks:
                    tq[f"{prefix}.b_in.{bi + 1}"] = conv_out_q(
                        f"{b}.conv2.pointwise_conv", f"{prefix}.b_in.{bi + 1}", f"{prefix}.blocks.{bi + 1}.conv1.conv"
                    )
                elif has_ca:
                    tq[f"{prefix}.main_end"] = conv_out_q(f"{b}.conv2.pointwise_conv", f"{prefix}.main_end", None)
                else:
                    tq[f"{prefix}.main_end"] = conv_out_q(
                        f"{b}.conv2.pointwise_conv", f"{prefix}.main_end", f"{prefix}.final_conv.conv", (0, mid)
                    )
        if has_ca:
            tq[f"{prefix}.cat_in"] = (
                torch.cat([tq[f"{prefix}.main_end"][0], tq[f"{prefix}.short"][0]]),
                torch.cat([tq[f"{prefix}.main_end"][1], tq[f"{prefix}.short"][1]]),
            )
            tq[f"{prefix}.final_in"] = quantizer_from_stat(stats[f"{prefix}.final_conv.conv"], signed=True)
        else:
            tq[f"{prefix}.final_in"] = (
                torch.cat([tq[f"{prefix}.main_end"][0], tq[f"{prefix}.short"][0]]),
                torch.cat([tq[f"{prefix}.main_end"][1], tq[f"{prefix}.short"][1]]),
            )
        tq[out_tensor] = conv_out_q(f"{prefix}.final_conv", out_tensor, out_stat_key)

    # Backbone Stages 1..4
    tq["s1.in"] = conv_out_q("backbone.stage1.0", "s1.in", "backbone.stage1.1.main_conv.conv")
    wire_csp("backbone.stage1.1", "s1.in", "s1.out", 2, True, True, "backbone.stage2.0.conv")

    tq["s2.in"] = conv_out_q("backbone.stage2.0", "s2.in", "backbone.stage2.1.main_conv.conv")
    wire_csp("backbone.stage2.1", "s2.in", "c3", 4, True, True, "backbone.stage3.0.conv")

    tq["s3.in"] = conv_out_q("backbone.stage3.0", "s3.in", "backbone.stage3.1.main_conv.conv")
    wire_csp("backbone.stage3.1", "s3.in", "c4", 4, True, True, "backbone.stage4.0.conv")

    tq["s4.in"] = conv_out_q("backbone.stage4.0", "s4.in", "backbone.stage4.1.conv1.conv")
    tq["spp.mid"] = conv_out_q("backbone.stage4.1.conv1", "spp.mid", "backbone.stage4.1.conv2.conv", (0, 384))
    tq["spp.cat"] = (torch.cat([tq["spp.mid"][0]] * 4), torch.cat([tq["spp.mid"][1]] * 4))
    tq["s4.spp"] = conv_out_q("backbone.stage4.1.conv2", "s4.spp", "backbone.stage4.2.main_conv.conv")
    wire_csp("backbone.stage4.2", "s4.spp", "c5", 2, False, True, "neck.reduce_layers.0.conv")

    # PAFPN Top-Down
    tq["red0"] = conv_out_q("neck.reduce_layers.0", "red0", "neck.top_down_blocks.0.main_conv.conv", (0, 384))
    tq["td0.cat"] = (torch.cat([tq["red0"][0], tq["c4"][0]]), torch.cat([tq["red0"][1], tq["c4"][1]]))
    wire_csp("neck.top_down_blocks.0", "td0.cat", "td0.out", 2, False, False, "neck.reduce_layers.1.conv")

    tq["red1"] = conv_out_q("neck.reduce_layers.1", "red1", "neck.top_down_blocks.1.main_conv.conv", (0, 192))
    tq["td1.cat"] = (torch.cat([tq["red1"][0], tq["c3"][0]]), torch.cat([tq["red1"][1], tq["c3"][1]]))
    wire_csp("neck.top_down_blocks.1", "td1.cat", "p3", 2, False, False, "neck.downsamples.0.conv")

    # PAFPN Bottom-Up
    tq["bu0.down"] = conv_out_q("neck.downsamples.0", "bu0.down", "neck.bottom_up_blocks.0.main_conv.conv", (0, 192))
    tq["bu0.cat"] = (torch.cat([tq["bu0.down"][0], tq["red1"][0]]), torch.cat([tq["bu0.down"][1], tq["red1"][1]]))
    wire_csp("neck.bottom_up_blocks.0", "bu0.cat", "p4", 2, False, False, "neck.downsamples.1.conv")

    tq["bu1.down"] = conv_out_q("neck.downsamples.1", "bu1.down", "neck.bottom_up_blocks.1.main_conv.conv", (0, 384))
    tq["bu1.cat"] = (torch.cat([tq["bu1.down"][0], tq["red0"][0]]), torch.cat([tq["bu1.down"][1], tq["red0"][1]]))
    wire_csp("neck.bottom_up_blocks.1", "bu1.cat", "p5", 2, False, False, "neck.out_convs.2.conv")

    # Out convs & SepBNHead
    for lvl, pkey in ((0, "p3"), (1, "p4"), (2, "p5")):
        tq[f"h{lvl}.out"] = conv_out_q(f"neck.out_convs.{lvl}", f"h{lvl}.out", f"bbox_head.cls_convs.{lvl}.0.conv")
        tq[f"h{lvl}.cls0"] = conv_out_q(f"bbox_head.cls_convs.{lvl}.0", f"h{lvl}.cls0", f"bbox_head.cls_convs.{lvl}.1.conv")
        tq[f"h{lvl}.cls1"] = conv_out_q(f"bbox_head.cls_convs.{lvl}.1", f"h{lvl}.cls1", f"bbox_head.rtm_cls.{lvl}")
        tq[f"h{lvl}.reg0"] = conv_out_q(f"bbox_head.reg_convs.{lvl}.0", f"h{lvl}.reg0", f"bbox_head.reg_convs.{lvl}.1.conv")
        tq[f"h{lvl}.reg1"] = conv_out_q(f"bbox_head.reg_convs.{lvl}.1", f"h{lvl}.reg1", f"bbox_head.rtm_reg.{lvl}")

    # Input/output tensor key for each of the 92 SAT_CONV_NAMES
    conv_io: dict[str, tuple[str, str]] = {
        "backbone.stem.0": ("input", "stem.0"),
        "backbone.stem.1": ("stem.0", "stem.1"),
        "backbone.stem.2": ("stem.1", "stem.2"),
        "backbone.stage1.0": ("stem.2", "s1.in"),
        "backbone.stage2.0": ("s1.out", "s2.in"),
        "backbone.stage3.0": ("c3", "s3.in"),
        "backbone.stage4.0": ("c4", "s4.in"),
        "backbone.stage4.1.conv1": ("s4.in", "spp.mid"),
        "backbone.stage4.1.conv2": ("spp.cat", "s4.spp"),
        "neck.reduce_layers.0": ("c5", "red0"),
        "neck.reduce_layers.1": ("td0.out", "red1"),
        "neck.downsamples.0": ("p3", "bu0.down"),
        "neck.downsamples.1": ("p4", "bu1.down"),
        "neck.out_convs.0": ("p3", "h0.out"),
        "neck.out_convs.1": ("p4", "h1.out"),
        "neck.out_convs.2": ("p5", "h2.out"),
    }
    for lvl in range(3):
        conv_io[f"bbox_head.cls_convs.{lvl}.0"] = (f"h{lvl}.out", f"h{lvl}.cls0")
        conv_io[f"bbox_head.cls_convs.{lvl}.1"] = (f"h{lvl}.cls0", f"h{lvl}.cls1")
        conv_io[f"bbox_head.reg_convs.{lvl}.0"] = (f"h{lvl}.out", f"h{lvl}.reg0")
        conv_io[f"bbox_head.reg_convs.{lvl}.1"] = (f"h{lvl}.reg0", f"h{lvl}.reg1")

    def register_csp_io(prefix: str, in_key: str, out_key: str, n_blocks: int, add_id: bool):
        conv_io[f"{prefix}.main_conv"] = (in_key, f"{prefix}.b_in.0")
        conv_io[f"{prefix}.short_conv"] = (in_key, f"{prefix}.short")
        for bi in range(n_blocks):
            b = f"{prefix}.blocks.{bi}"
            conv_io[f"{b}.conv1"] = (f"{prefix}.b_in.{bi}", f"{b}.c1")
            if add_id:
                pw_out = f"{b}.pw"
            elif bi + 1 < n_blocks:
                pw_out = f"{prefix}.b_in.{bi + 1}"
            else:
                pw_out = f"{prefix}.main_end"
            conv_io[f"{b}.conv2.pointwise_conv"] = (f"{b}.dw", pw_out)
        conv_io[f"{prefix}.final_conv"] = (f"{prefix}.final_in", out_key)

    register_csp_io("backbone.stage1.1", "s1.in", "s1.out", 2, True)
    register_csp_io("backbone.stage2.1", "s2.in", "c3", 4, True)
    register_csp_io("backbone.stage3.1", "s3.in", "c4", 4, True)
    register_csp_io("backbone.stage4.2", "s4.spp", "c5", 2, False)
    register_csp_io("neck.top_down_blocks.0", "td0.cat", "td0.out", 2, False)
    register_csp_io("neck.top_down_blocks.1", "td1.cat", "p3", 2, False)
    register_csp_io("neck.bottom_up_blocks.0", "bu0.cat", "p4", 2, False)
    register_csp_io("neck.bottom_up_blocks.1", "bu1.cat", "p5", 2, False)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    w = Writer(output_path)
    # 1. 92 SAT Convs
    for idx, name in enumerate(SAT_CONV_NAMES):
        conv_name = f"{name}.conv"
        in_k, out_k = conv_io[name]
        s_in, z_in = tq[in_k]
        s_pre, z_pre = pre_q[name]
        s_post, z_post = tq[out_k]
        in_map = t_perm[in_k]
        out_map = t_perm[out_k]
        in_pad = 3 if idx == 0 else (128 if name == "backbone.stage1.1.final_conv" else None)
        out_pad = None
        parts = pack_sat_conv_silu(
            conv_name,
            mods[conv_name],
            stats[conv_name],
            s_in,
            z_in,
            s_pre,
            z_pre,
            s_post,
            z_post,
            device=device,
            out_dir=out_dir,
            in_pad=in_pad,
            out_pad=out_pad,
            in_map=in_map,
            out_map=out_map,
            input_delta=stem0_input_delta() if idx == 0 else None,
            zero_pad_codes=(idx == 0),
            silu_mode="pc" if is_pc_layer(name) else "g16_u7",
        )
        w.blob(f"rtm.conv.{idx}", pack_parts(parts))

    # 2. 20 DW 5x5 Convs
    for idx, name in enumerate(DW_NAMES):
        conv_name = f"{name}.conv"
        b = name.rsplit(".conv2.depthwise_conv", 1)[0]
        s_in, z_in = tq[f"{b}.c1"]
        s_post, z_post = tq[f"{b}.dw"]
        mode = "pc" if is_pc_layer(name) else "g16_u7"
        sp_dw, zp_dw = (None, None) if mode == "pc" else dw_pre_q[name]
        parts = pack_dw5x5_silu(
            conv_name,
            mods[conv_name],
            stats[conv_name],
            s_in,
            z_in,
            s_post,
            z_post,
            out_dir,
            ch_map=t_perm[f"{b}.dw"],
            silu_mode=mode,
            s_pre=sp_dw,
            z_pre=zp_dw,
        )
        w.blob(f"rtm.dw.{idx}", pack_parts(parts))

    # 3. 10 Residual Adds (SrcPort = pw, DstPort = identity)
    for idx, b in enumerate(RES_ADD_BLOCKS):
        prefix, bi_s = b.rsplit(".blocks.", 1)
        bi = int(bi_s)
        n_blks = 2 if "stage1" in prefix else 4
        s_a, z_a = tq[f"{b}.pw"]
        s_b, z_b = tq[f"{prefix}.b_in.{bi}"]
        out_k = f"{prefix}.b_in.{bi + 1}" if bi + 1 < n_blks else f"{prefix}.main_end"
        s_o, z_o = tq[out_k]
        parts = pack_signed_add(s_a, z_a, s_b, z_b, s_o, z_o, ch_map=t_perm[out_k])
        w.blob(f"rtm.add.{idx}", pack_parts(parts))

    # 4. 4 ChannelAttentions
    for idx, name in enumerate(CA_NAMES):
        prefix = name.rsplit(".attention", 1)[0]
        s_in, z_in = tq[f"{prefix}.cat_in"]
        s_out, z_out = tq[f"{prefix}.final_in"]
        ch_pad = 128 if idx == 0 else None
        parts = pack_channel_attention(
            mods[f"{name}.fc"], s_in, z_in, s_out, z_out, ch_pad=ch_pad, ch_map=t_perm[f"{prefix}.cat_in"]
        )
        w.blob(f"rtm.ca.{idx}", pack_parts(parts))

    # 5. Head FP32 Output Weights (pre-folded with s_in/z_in of cls1 & reg1!)
    cls_ws, cls_bs, reg_ws, reg_bs = [], [], [], []
    for lvl in range(3):
        sc_c, zc_c = tq[f"h{lvl}.cls1"]
        wc = mods[f"bbox_head.rtm_cls.{lvl}"].weight.detach().double().cpu().reshape(192)
        bc = mods[f"bbox_head.rtm_cls.{lvl}"].bias.detach().double().cpu().reshape(1)
        wc_eff = wc * sc_c
        bc_eff = bc - (wc_eff * zc_c).sum()
        cls_ws.append(wc_eff.float().numpy())
        cls_bs.append(bc_eff.float().numpy())

        sc_r, zc_r = tq[f"h{lvl}.reg1"]
        wr = mods[f"bbox_head.rtm_reg.{lvl}"].weight.detach().double().cpu().reshape(4, 192)
        br = mods[f"bbox_head.rtm_reg.{lvl}"].bias.detach().double().cpu().reshape(4)
        wr_eff = wr * sc_r[None, :]
        br_eff = br - (wr_eff * zc_r[None, :]).sum(dim=1)
        reg_ws.append(wr_eff.float().numpy())
        reg_bs.append(br_eff.float().numpy())

    ho_parts = [
        cat_f32(*cls_ws).tobytes(),
        cat_f32(*cls_bs).tobytes(),
        cat_f32(*reg_ws).tobytes(),
        cat_f32(*reg_bs).tobytes(),
        np.zeros(4, dtype=np.float32).tobytes(),
    ]
    w.blob("rtm.head.out", pack_parts(ho_parts))
    w.finish({"model": "rtmdet_m_640_coco_person"})

    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"Exported {output_path} ({size_mb:.2f} MiB) in {time.time() - t0:.1f}s")
    return output_path


if __name__ == "__main__":
    export()
