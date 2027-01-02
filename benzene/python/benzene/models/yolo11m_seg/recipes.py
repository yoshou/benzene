"""Hardware-exact quantization recipes for YOLO11-m-seg (Hexagon v75 HMX/HVX co-design).

  - Input RGB uint8 [0..255] -> exact scale 1/255, zp 0 (zero input quantization error)
  - Offline zero-cost channel permutation for group vlut32 SiLU (g32_u7, g16_u7, pc)
  - Algebraic ConvTranspose2d(2x2 s2) -> Conv1x1(256->1024) + DepthToSpace2x in Proto
  - Matched-scale FastAdd option for Bottleneck residuals (4-op HVX saturating byte add)
  - Dynamic W8A8 + FP16 attention for low-compute, high-sensitivity C2PSA PSABlock
  - Exact static-int8 -> int32 -> fp32 final detection/mask-coeff projections
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from benzene.kernels.planar_int8 import (
    conv_transpose_2x2_s2_to_conv1x1,
    pack_unary_vlut,
    quantize_dw_conv,
    quantizer_from_stat,
    safe_post_quantizer,
    silu_post_from_out_stat,
    silu_vlut_pre_post,
)
from benzene.quantization import FORMATS, ActQuantLinear, gptq, int8_weight_codes

from .calibrate import load_calibration
from .network import (
    FP16,
    FP32,
    Bottleneck,
    ConvBNAct,
    PSABlock,
    YOLO11mSeg,
    load_yolo11m_seg,
)
from .paths import OUT_DIR, WEIGHTS


def _make_perm(key: np.ndarray) -> list[int]:
    order = np.argsort(key)
    inv = [0] * len(order)
    for slot, ch in enumerate(order):
        inv[int(ch)] = slot
    return inv


def _sort_key(out_stats: dict, conv_name: str) -> np.ndarray:
    return out_stats[conv_name]["max"].double().cpu().clamp(min=0.0).numpy()


def _quantize_conv_cached(
    name: str,
    w_fp: torch.Tensor,
    H: torch.Tensor,
    s_in: torch.Tensor,
    taps: int,
    device: str,
    out_dir: Path,
    tag: str = "yolo11m_gptq_v1",
) -> tuple[torch.Tensor, torch.Tensor]:
    key = {
        "kind": tag,
        "name": name,
        "shape": list(w_fp.shape),
        "s": hashlib.sha1(s_in.double().cpu().numpy().tobytes()).hexdigest()[:12],
    }
    digest = hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()[:10]
    path = out_dir / "qweights_cache" / digest / f"{name}.pt"
    if path.exists():
        rec = torch.load(path, map_location="cpu", weights_only=False)
        return rec["codes"], rec["s_w"]
    w = w_fp.detach().reshape(w_fp.shape[0], -1).double().cpu()
    codes, s_w = int8_weight_codes(w, s_in.double().cpu().repeat_interleave(taps), H, "gptq", device)
    codes = codes.to(torch.int8).cpu()
    s_w = s_w.double().cpu()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"codes": codes, "s_w": s_w}, path)
    return codes, s_w


def _set_submodule(root: nn.Module, path: str, mod: nn.Module) -> None:
    parts = path.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], mod)


class FakeQuantInput(nn.Module):
    """Exact uint8 quantization matching HMX/HVX activation representation."""

    def __init__(self, s: torch.Tensor, z: torch.Tensor):
        super().__init__()
        self.register_buffer("s", s.float().reshape(1, -1, 1, 1))
        self.register_buffer("z", z.float().round().clamp(0.0, 255.0).reshape(1, -1, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = torch.floor(x.float() / self.s + self.z + 0.5).clamp(0.0, 255.0)
        return (q - self.z) * self.s


class StaticInt8Conv2d(nn.Module):
    """Static uint8-input, int8-weight Conv2d with optional exact sat.ub or vlut32/pc SiLU output."""

    def __init__(
        self,
        orig: nn.Conv2d,
        w_dq: torch.Tensor,
        s_in: torch.Tensor,
        z_in: torch.Tensor,
        s_pre: torch.Tensor | None = None,
        z_pre: torch.Tensor | None = None,
        s_post: torch.Tensor | None = None,
        z_post: torch.Tensor | None = None,
        act_mode: str = "none",
        lut_table: torch.Tensor | None = None,
        ch_map: list[int] | None = None,
        qmax: int = 255,
    ):
        super().__init__()
        self.stride = orig.stride
        self.padding = orig.padding
        self.dilation = orig.dilation
        self.groups = orig.groups
        self.act_mode = act_mode
        self.qmax = qmax
        self.register_buffer("weight", w_dq.float())
        self.register_buffer("bias", orig.bias.detach().float() if orig.bias is not None else None)
        self.register_buffer("s_in", s_in.float().reshape(1, -1, 1, 1))
        self.register_buffer("z_in", z_in.float().round().clamp(0.0, 255.0).reshape(1, -1, 1, 1))
        self.register_buffer("s_pre", None if s_pre is None else s_pre.float().reshape(1, -1, 1, 1))
        self.register_buffer("z_pre", None if z_pre is None else z_pre.float().round().clamp(0.0, float(qmax)).reshape(1, -1, 1, 1))
        self.register_buffer("s_post", None if s_post is None else s_post.float().reshape(1, -1, 1, 1))
        self.register_buffer("z_post", None if z_post is None else z_post.float().round().clamp(0.0, 255.0).reshape(1, -1, 1, 1))
        self.register_buffer("lut", lut_table)  # [C, n_entries] uint8 indexed in original channel order

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q_in = torch.floor(x.float() / self.s_in + self.z_in + 0.5).clamp(0.0, 255.0)
        x_q = (q_in - self.z_in) * self.s_in
        y = F.conv2d(x_q, self.weight, self.bias, self.stride, self.padding, self.dilation, self.groups)
        if self.act_mode == "linear_f32":
            return y
        if self.act_mode == "none":
            if self.s_post is not None:
                q_o = torch.floor(y / self.s_post + self.z_post + 0.5).clamp(0.0, 255.0)
                return (q_o - self.z_post) * self.s_post
            return y
        if self.act_mode in ("g32_u7", "g16_u7", "g32_u8"):
            q_pre = torch.floor(y / self.s_pre + self.z_pre + 0.5).clamp(0.0, float(self.qmax)).long()
            # lut: [C, entries], q_pre: [B, C, H, W]
            b, c, h, w = q_pre.shape
            q_post = torch.gather(
                self.lut.unsqueeze(0).expand(b, c, -1), 2, q_pre.reshape(b, c, h * w)
            ).reshape(b, c, h, w).float()
            return (q_post - self.z_post) * self.s_post
        if self.act_mode == "pc":
            q_pre = torch.floor(y / self.s_pre + self.z_pre + 0.5).clamp(0.0, 255.0)
            y_pre = (q_pre - self.z_pre) * self.s_pre
            y_act = F.silu(y_pre)
            q_post = torch.floor(y_act / self.s_post + self.z_post + 0.5).clamp(0.0, 255.0)
            return (q_post - self.z_post) * self.s_post
        if self.act_mode == "silu_f32":
            return F.silu(y)
        raise ValueError(self.act_mode)


class StaticInt8ProtoUpsample(nn.Module):
    """Algebraically folded ConvTranspose2d(256->256, 2x2 s2) -> Conv1x1(256->1024) + DepthToSpace2x."""

    def __init__(
        self,
        w_dq_1x1: torch.Tensor,
        b_1x1: torch.Tensor,
        s_in: torch.Tensor,
        z_in: torch.Tensor,
        s_out: torch.Tensor,
        z_out: torch.Tensor,
    ):
        super().__init__()
        self.register_buffer("weight", w_dq_1x1.float())
        self.register_buffer("bias", b_1x1.float())
        self.register_buffer("s_in", s_in.float().reshape(1, -1, 1, 1))
        self.register_buffer("z_in", z_in.float().round().clamp(0.0, 255.0).reshape(1, -1, 1, 1))
        # Repeat (s_out, z_out) 4x across the 4 spatial phases so DepthToSpace2x is exact byte reorder
        self.register_buffer("s_out4", s_out.float().repeat(4).reshape(1, -1, 1, 1))
        self.register_buffer("z_out4", z_out.float().round().clamp(0.0, 255.0).repeat(4).reshape(1, -1, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q_in = torch.floor(x.float() / self.s_in + self.z_in + 0.5).clamp(0.0, 255.0)
        x_q = (q_in - self.z_in) * self.s_in
        y = F.conv2d(x_q, self.weight, self.bias)
        q_o = torch.floor(y / self.s_out4 + self.z_out4 + 0.5).clamp(0.0, 255.0)
        y_q = (q_o - self.z_out4) * self.s_out4
        b, c4, h, w = y_q.shape
        c = c4 // 4
        return y_q.reshape(b, 2, 2, c, h, w).permute(0, 3, 4, 1, 5, 2).reshape(b, c, 2 * h, 2 * w)


class QuantResidualBottleneck(nn.Module):
    """Bottleneck with explicit integer residual add (signed add or matched-scale FastAdd)."""

    def __init__(self, orig: Bottleneck, s_out: torch.Tensor, z_out: torch.Tensor):
        super().__init__()
        self.cv1 = orig.cv1
        self.cv2 = orig.cv2
        self.add = orig.add
        self.register_buffer("s_out", s_out.float().reshape(1, -1, 1, 1))
        self.register_buffer("z_out", z_out.float().round().clamp(0.0, 255.0).reshape(1, -1, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.cv2(self.cv1(x))
        if not self.add:
            return y
        s = x + y
        q = torch.floor(s / self.s_out + self.z_out + 0.5).clamp(0.0, 255.0)
        return (q - self.z_out) * self.s_out


class W8A8PSABlock(nn.Module):
    """Dynamic W8A8 linear + FP16 HMX self-attention + FP16 DW3x3 PE for C2PSA PSABlock."""

    def __init__(
        self,
        orig: PSABlock,
        stats: dict,
        prefix: str,
        s_in: torch.Tensor,
        z_in: torch.Tensor,
        s_out: torch.Tensor,
        z_out: torch.Tensor,
        device: str,
    ):
        super().__init__()
        self.num_heads = orig.attn.num_heads
        self.head_dim = orig.attn.head_dim
        self.key_dim = orig.attn.key_dim
        self.scale = orig.attn.scale
        self.add = orig.add

        self.register_buffer("s_in", s_in.float().reshape(1, -1, 1, 1))
        self.register_buffer("z_in", z_in.float().round().clamp(0.0, 255.0).reshape(1, -1, 1, 1))
        self.register_buffer("s_out", s_out.float().reshape(1, -1, 1, 1))
        self.register_buffer("z_out", z_out.float().round().clamp(0.0, 255.0).reshape(1, -1, 1, 1))

        def make_w8a8_lin(conv_mod: nn.Conv2d, stat_key: str) -> ActQuantLinear:
            co, ci = conv_mod.out_channels, conv_mod.in_channels
            lin = nn.Linear(ci, co, bias=True)
            with torch.no_grad():
                lin.weight.copy_(conv_mod.weight.detach().float().reshape(co, ci))
                lin.bias.copy_(conv_mod.bias.detach().float().reshape(co))
            H = stats[stat_key]["H"].to(device)
            w_q, _ = gptq(lin.weight.to(device), H, FORMATS["int8_pc"])
            return ActQuantLinear(lin, w_q.cpu(), smooth=None, mode="tok").to(device)

        self.qkv = make_w8a8_lin(orig.attn.qkv.conv, f"{prefix}.attn.qkv.conv")
        self.proj = make_w8a8_lin(orig.attn.proj.conv, f"{prefix}.attn.proj.conv")
        self.ffn0 = make_w8a8_lin(orig.ffn[0].conv, f"{prefix}.ffn.0.conv")
        self.ffn1 = make_w8a8_lin(orig.ffn[1].conv, f"{prefix}.ffn.1.conv")
        # Round PE DW3x3 weights/bias to FP16 precision but execute in FP32 (matching FP16->FP32 accum and avoiding ROCm FP16 dwconv bugs)
        pe_conv = nn.Conv2d(
            orig.attn.pe.conv.in_channels,
            orig.attn.pe.conv.out_channels,
            orig.attn.pe.conv.kernel_size,
            stride=orig.attn.pe.conv.stride,
            padding=orig.attn.pe.conv.padding,
            groups=orig.attn.pe.conv.groups,
            bias=orig.attn.pe.conv.bias is not None,
        )
        with torch.no_grad():
            pe_conv.weight.copy_(orig.attn.pe.conv.weight.detach().half().float())
            if pe_conv.bias is not None:
                pe_conv.bias.copy_(orig.attn.pe.conv.bias.detach().half().float())
        self.pe = pe_conv.to(device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q_in = torch.floor(x.float() / self.s_in + self.z_in + 0.5).clamp(0.0, 255.0)
        x_q = ((q_in - self.z_in) * self.s_in).half().float()
        b, c, h, w = x_q.shape
        n = h * w

        # [B, N, C]
        tok = x_q.permute(0, 2, 3, 1).reshape(b, n, c)
        qkv = self.qkv(tok).half().float()  # [B, N, 512]
        # Reshape into [B, N, heads, 128] -> [B, heads, N, 128]
        qkv_h = qkv.reshape(b, n, self.num_heads, self.key_dim * 2 + self.head_dim).permute(0, 2, 1, 3).contiguous()
        q, k, v = [t.contiguous() for t in qkv_h.split([self.key_dim, self.key_dim, self.head_dim], dim=-1)]
        # FP16-input, FP32-accumulate attention matching Hexagon HMX tile::attention
        scores = ((q @ k.transpose(-2, -1)) * self.scale).half().float()
        attn = scores.softmax(dim=-1).half().float()
        ctx = (attn @ v).half().float().permute(0, 2, 1, 3).reshape(b, n, c)  # [B, N, 256]

        # PE: DW3x3 on v reshaped to [B, 256, H, W]
        v_map = v.permute(0, 1, 3, 2).reshape(b, c, h, w).contiguous()
        pe_out = self.pe(v_map).half().float().permute(0, 2, 3, 1).reshape(b, n, c)
        attn_out = self.proj((ctx + pe_out).half().float()).half().float()
        tok = (tok + attn_out).half().float() if self.add else attn_out

        ffn_h = F.silu(self.ffn0(tok)).half().float()
        ffn_out = self.ffn1(ffn_h).half().float()
        tok = (tok + ffn_out).half().float() if self.add else ffn_out

        y = tok.reshape(b, h, w, c).permute(0, 3, 1, 2)
        q_o = torch.floor(y / self.s_out + self.z_out + 0.5).clamp(0.0, 255.0)
        return (q_o - self.z_out) * self.s_out


def _build_lut_tensor(
    s_pre: torch.Tensor,
    z_pre: torch.Tensor,
    s_post: torch.Tensor,
    z_post: torch.Tensor,
    act_mode: str,
    ch_map: list[int] | None,
) -> torch.Tensor:
    """Build per-original-channel [C, n_entries] uint8 LUT matching exact hardware vlut32 packing."""
    c = len(s_pre)
    c_p = ((c + 31) // 32) * 32
    cmap = list(range(c)) if ch_map is None else ch_map
    gs = 16 if act_mode == "g16_u7" else 32
    n_entries = 256 if act_mode == "g32_u8" else 128

    def _scatter(t: torch.Tensor) -> torch.Tensor:
        out = torch.zeros(c_p, dtype=torch.float64)
        src = t.double().cpu()
        for si, di in enumerate(cmap):
            out[di] = src[si]
        return out

    active = torch.zeros(c_p, dtype=torch.bool)
    for di in cmap:
        active[di] = True

    lut_bytes = pack_unary_vlut(
        _scatter(s_pre), _scatter(z_pre), _scatter(s_post), _scatter(z_post), act_mode, active, act="silu"
    )
    luts_g = np.frombuffer(lut_bytes, dtype=np.uint8).reshape(c_p // gs, n_entries)
    luts_orig = np.empty((c, n_entries), dtype=np.uint8)
    for si, di in enumerate(cmap):
        luts_orig[si] = luts_g[di // gs]
    return torch.from_numpy(luts_orig)


def build_quant_plan(
    net: YOLO11mSeg,
    stats: dict,
    out_stats: dict,
    body_mode: str = "g32_u7",
    head_mode: str = "g16_u7",
    proto_mode: str = "g16_u7",
    proto_out_mode: str = "pc",
    fast_add: bool = False,
) -> dict:
    """Build consistent channel permutations and tensor quantizers across the entire YOLO11-m-seg graph.

    Shared by both Q-sim (`build_recipe`) and `.hexmodel` export (`export_hexmodel.py`) so Q-sim
    matches device quantization bit-for-bit.
    """
    mods = dict(net.named_modules())
    t_perm: dict[str, list[int] | None] = {"input": None}
    tq: dict[str, tuple[torch.Tensor, torch.Tensor]] = {
        "input": (torch.full((3,), 1.0 / 255.0, dtype=torch.float64), torch.zeros(3, dtype=torch.float64))
    }
    pre_q: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    conv_mode: dict[str, str] = {}

    def layer_mode(name: str) -> str:
        if name.startswith("model.23.proto.cv3"):
            return proto_out_mode
        if name.startswith("model.23.proto."):
            return proto_mode
        if name.startswith("model.23."):
            return head_mode
        if name.startswith("model.10."):
            return "pc"
        return body_mode

    def _fit_conv_out(
        conv_name: str,
        out_key: str,
        mode: str,
        stat_key: str | None = None,
        slice_range: tuple[int, int] | None = None,
        forced_post_scale: torch.Tensor | None = None,
        forced_post_zp: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        conv_mode[conv_name] = mode
        if mode == "pc":
            pre_q[conv_name] = quantizer_from_stat(out_stats[conv_name], signed=True)
            if forced_post_scale is not None:
                s_o, z_o = silu_post_from_out_stat(out_stats[conv_name])
                ylo = -z_o * s_o
                s_use = torch.maximum(forced_post_scale.double().cpu(), s_o)
                z_use = (
                    forced_post_zp.double().cpu().round().clamp(0.0, 255.0)
                    if forced_post_zp is not None
                    else (-ylo / s_use).round().clamp(0.0, 255.0)
                )
                return safe_post_quantizer(s_use, z_use, pre_q[conv_name][0])
            if stat_key is not None:
                s, z = quantizer_from_stat(stats[stat_key], signed=True)
                if slice_range is not None:
                    s = s[slice_range[0] : slice_range[1]]
                    z = z[slice_range[0] : slice_range[1]]
            else:
                s, z = silu_post_from_out_stat(out_stats[conv_name])
            return safe_post_quantizer(s, z, pre_q[conv_name][0])

        assert mode in ("g32_u7", "g16_u7", "g32_u8")
        gs = 16 if mode == "g16_u7" else 32
        qmax = 255 if mode == "g32_u8" else 127
        sp, zp, so, zo = silu_vlut_pre_post(
            out_stats[conv_name],
            group_size=gs,
            ch_map=t_perm[out_key],
            qmax=qmax,
            pre_alphas=(1.0, 0.96, 0.92, 0.88),
            post_alphas=(1.0, 0.98, 0.95),
        )
        if forced_post_scale is not None:
            # For matched-scale FastAdd, enforce exact shared scale (and optional exact shared zp) per group
            so = forced_post_scale.double().cpu().clone()
            if forced_post_zp is not None:
                zo = forced_post_zp.double().cpu().round().clamp(0.0, 255.0).clone()
            else:
                zo = torch.clamp(torch.round(0.28 / so), 0.0, 32.0)
            cmap = t_perm[out_key] or list(range(len(so)))
            groups: dict[int, list[int]] = {}
            for orig_ch, dst_slot in enumerate(cmap):
                groups.setdefault(dst_slot // gs, []).append(orig_ch)
            for g_chs in groups.values():
                idx = torch.tensor(g_chs, dtype=torch.long)
                s_g = float(so[idx].max().item())
                z_g = (
                    float(zo[idx].max().item())
                    if forced_post_zp is not None
                    else float(round(min(32.0, max(0.0, 0.28 / s_g))))
                )
                so[idx] = s_g
                zo[idx] = z_g
        pre_q[conv_name] = (sp, zp)
        return (so, zo)

    def _safe_res_out(s_o: torch.Tensor, z_o: torch.Tensor, s_a: torch.Tensor, s_b: torch.Tensor):
        min_s = torch.maximum(s_a, s_b) / 64.0
        need = s_o < min_s
        if bool(need.any()):
            old_lo = -z_o * s_o
            s_o = torch.where(need, min_s, s_o)
            z_o = torch.where(need, (-old_lo / s_o).round().clamp(0.0, 255.0), z_o)
        return s_o, z_o

    def _perm_for(conv_name: str, mode: str) -> list[int]:
        c = mods[conv_name].out_channels
        return list(range(c)) if mode == "pc" else _make_perm(_sort_key(out_stats, conv_name))

    # --- Backbone 0..1 ---
    for idx, tkey in ((0, "m0"), (1, "m1")):
        cname = f"model.{idx}.conv"
        mode = layer_mode(cname)
        t_perm[tkey] = _perm_for(cname, mode)
        tq[tkey] = _fit_conv_out(cname, tkey, mode)

    # Helper for C3k2 (always n=1 C3k with 2 Bottlenecks add=True)
    def wire_c3k2(idx: int, in_key: str, out_key: str) -> None:
        p = f"model.{idx}"
        c = mods[p].c
        c_ = c // 2
        mode = layer_mode(f"{p}.cv1.conv")

        # cv1 outputs 2*c split into y0 (0..c) and y1 (c..2*c)
        if mode == "pc":
            p_y0 = list(range(c))
            p_y1 = list(range(c))
        else:
            k_cv1 = _sort_key(out_stats, f"{p}.cv1.conv")
            p_y0 = _make_perm(k_cv1[:c])
            p_y1 = _make_perm(k_cv1[c:])
        t_perm[f"{p}.y0"] = p_y0
        t_perm[f"{p}.y1"] = p_y1
        t_perm[f"{p}.cv1"] = p_y0 + [c + x for x in p_y1]

        tq[f"{p}.cv1"] = _fit_conv_out(f"{p}.cv1.conv", f"{p}.cv1", mode)
        tq[f"{p}.y0"] = (tq[f"{p}.cv1"][0][:c], tq[f"{p}.cv1"][1][:c])
        tq[f"{p}.y1"] = (tq[f"{p}.cv1"][0][c:], tq[f"{p}.cv1"][1][c:])

        # C3k m.0
        mp = f"{p}.m.0"
        t_perm[f"{mp}.short"] = _perm_for(f"{mp}.cv2.conv", mode)
        tq[f"{mp}.short"] = _fit_conv_out(f"{mp}.cv2.conv", f"{mp}.short", mode)

        # Residual chain: mp.cv1 -> m.0 (cv1, cv2, add) -> m.1 (cv1, cv2, add)
        if mode == "pc":
            res_p = list(range(c_))
        else:
            keys = [
                _sort_key(out_stats, f"{mp}.cv1.conv"),
                _sort_key(out_stats, f"{mp}.m.0.cv2.conv"),
                _sort_key(out_stats, f"{mp}.m.1.cv2.conv"),
                out_stats[f"{mp}.m.0"]["max"].double().cpu().clamp(min=0.0).numpy(),
                out_stats[f"{mp}.m.1"]["max"].double().cpu().clamp(min=0.0).numpy(),
            ]
            res_p = _make_perm(np.stack(keys, axis=0).max(axis=0))

        t_perm[f"{mp}.b0"] = res_p
        t_perm[f"{mp}.m0.cv2"] = res_p
        t_perm[f"{mp}.b1"] = res_p
        t_perm[f"{mp}.m1.cv2"] = res_p
        t_perm[f"{mp}.b2"] = res_p

        if fast_add:
            # Shared scale across b0, m0.cv2, b1, m1.cv2, b2 and shared zp across b0, b1, b2
            # so hardware FastAdd q_out = sat_u8(q_x + (q_y - z_y)) is bit-exact.
            s_b0_raw, _ = _fit_conv_out(f"{mp}.cv1.conv", f"{mp}.b0", mode)
            s_y0_raw, _ = _fit_conv_out(f"{mp}.m.0.cv2.conv", f"{mp}.m0.cv2", mode)
            s_y1_raw, _ = _fit_conv_out(f"{mp}.m.1.cv2.conv", f"{mp}.m1.cv2", mode)
            s_r0, _ = quantizer_from_stat(out_stats[f"{mp}.m.0"], signed=True)
            s_r1, _ = quantizer_from_stat(out_stats[f"{mp}.m.1"], signed=True)
            s_shared = torch.maximum(
                torch.maximum(s_b0_raw, torch.maximum(s_y0_raw, s_y1_raw)),
                torch.maximum(s_r0, s_r1),
            )
            lo_all = torch.minimum(
                torch.full_like(s_shared, -0.28),
                torch.minimum(
                    out_stats[f"{mp}.m.0"]["min"].double().cpu(),
                    out_stats[f"{mp}.m.1"]["min"].double().cpu(),
                ),
            )
            hi_all = torch.maximum(
                out_stats[f"{mp}.m.0"]["max"].double().cpu(),
                out_stats[f"{mp}.m.1"]["max"].double().cpu(),
            ).clamp(min=1e-4)
            s_shared = torch.maximum(s_shared, (hi_all - lo_all) / 255.0)
            if mode != "pc":
                gs = 16 if mode == "g16_u7" else 32
                groups: dict[int, list[int]] = {}
                for orig_ch, dst_slot in enumerate(res_p):
                    groups.setdefault(dst_slot // gs, []).append(orig_ch)
                for g_chs in groups.values():
                    idx_t = torch.tensor(g_chs, dtype=torch.long)
                    s_shared[idx_t] = float(s_shared[idx_t].max().item())
            z_need = (-lo_all / s_shared).round().clamp(0.0, 200.0)
            if mode != "pc":
                for g_chs in groups.values():
                    idx_t = torch.tensor(g_chs, dtype=torch.long)
                    z_need[idx_t] = float(z_need[idx_t].max().item())
            tq[f"{mp}.b0"] = _fit_conv_out(
                f"{mp}.cv1.conv", f"{mp}.b0", mode, forced_post_scale=s_shared, forced_post_zp=z_need
            )
            s_chain, z_chain = tq[f"{mp}.b0"]
            for bi in range(2):
                bp = f"{mp}.m.{bi}"
                t_perm[f"{bp}.cv1"] = _perm_for(f"{bp}.cv1.conv", mode)
                tq[f"{bp}.cv1"] = _fit_conv_out(f"{bp}.cv1.conv", f"{bp}.cv1", mode)
                tq[f"{mp}.m{bi}.cv2"] = _fit_conv_out(
                    f"{bp}.cv2.conv", f"{mp}.m{bi}.cv2", mode, forced_post_scale=s_chain
                )
                tq[f"{mp}.b{bi + 1}"] = (s_chain, z_chain)
        else:
            tq[f"{mp}.b0"] = _fit_conv_out(f"{mp}.cv1.conv", f"{mp}.b0", mode)
            for bi in range(2):
                bp = f"{mp}.m.{bi}"
                t_perm[f"{bp}.cv1"] = _perm_for(f"{bp}.cv1.conv", mode)
                tq[f"{bp}.cv1"] = _fit_conv_out(f"{bp}.cv1.conv", f"{bp}.cv1", mode)
                tq[f"{mp}.m{bi}.cv2"] = _fit_conv_out(f"{bp}.cv2.conv", f"{mp}.m{bi}.cv2", mode)
                s_o, z_o = quantizer_from_stat(out_stats[bp], signed=True)
                tq[f"{mp}.b{bi + 1}"] = _safe_res_out(s_o, z_o, tq[f"{mp}.m{bi}.cv2"][0], tq[f"{mp}.b{bi}"][0])

        t_perm[f"{mp}.cat"] = t_perm[f"{mp}.b2"] + [c_ + x for x in t_perm[f"{mp}.short"]]
        tq[f"{mp}.cat"] = (
            torch.cat([tq[f"{mp}.b2"][0], tq[f"{mp}.short"][0]]),
            torch.cat([tq[f"{mp}.b2"][1], tq[f"{mp}.short"][1]]),
        )
        t_perm[f"{p}.y2"] = _perm_for(f"{mp}.cv3.conv", mode)
        tq[f"{p}.y2"] = _fit_conv_out(f"{mp}.cv3.conv", f"{p}.y2", mode)

        t_perm[f"{p}.cat"] = (
            t_perm[f"{p}.y0"] + [c + x for x in t_perm[f"{p}.y1"]] + [2 * c + x for x in t_perm[f"{p}.y2"]]
        )
        tq[f"{p}.cat"] = (
            torch.cat([tq[f"{p}.y0"][0], tq[f"{p}.y1"][0], tq[f"{p}.y2"][0]]),
            torch.cat([tq[f"{p}.y0"][1], tq[f"{p}.y1"][1], tq[f"{p}.y2"][1]]),
        )
        t_perm[out_key] = _perm_for(f"{p}.cv2.conv", mode)
        tq[out_key] = _fit_conv_out(f"{p}.cv2.conv", out_key, mode)

    # Backbone 2..8
    wire_c3k2(2, "m1", "p2")
    for idx, tkey in ((3, "m3"),):
        cname = f"model.{idx}.conv"
        mode = layer_mode(cname)
        t_perm[tkey] = _perm_for(cname, mode)
        tq[tkey] = _fit_conv_out(cname, tkey, mode)
    wire_c3k2(4, "m3", "p3")
    for idx, tkey in ((5, "m5"),):
        cname = f"model.{idx}.conv"
        mode = layer_mode(cname)
        t_perm[tkey] = _perm_for(cname, mode)
        tq[tkey] = _fit_conv_out(cname, tkey, mode)
    wire_c3k2(6, "m5", "p4")
    for idx, tkey in ((7, "m7"),):
        cname = f"model.{idx}.conv"
        mode = layer_mode(cname)
        t_perm[tkey] = _perm_for(cname, mode)
        tq[tkey] = _fit_conv_out(cname, tkey, mode)
    wire_c3k2(8, "m7", "m8")

    # SPPF (model.9)
    m9_mode = layer_mode("model.9.cv1.conv")
    t_perm["sppf.mid"] = _perm_for("model.9.cv1.conv", m9_mode)
    tq["sppf.mid"] = _fit_conv_out("model.9.cv1.conv", "sppf.mid", m9_mode)
    t_perm["sppf.cat"] = [k * 256 + x for k in range(4) for x in t_perm["sppf.mid"]]
    tq["sppf.cat"] = (torch.cat([tq["sppf.mid"][0]] * 4), torch.cat([tq["sppf.mid"][1]] * 4))
    t_perm["sppf.out"] = _perm_for("model.9.cv2.conv", m9_mode)
    tq["sppf.out"] = _fit_conv_out("model.9.cv2.conv", "sppf.out", m9_mode)

    # C2PSA (model.10): keep identity order (pc) so PSABlock W8A8/FP16 has clean channel order
    t_perm["m10.cv1"] = list(range(512))
    tq["m10.cv1"] = _fit_conv_out("model.10.cv1.conv", "m10.cv1", "pc")
    tq["m10.a"] = (tq["m10.cv1"][0][:256], tq["m10.cv1"][1][:256])
    tq["m10.b_in"] = (tq["m10.cv1"][0][256:], tq["m10.cv1"][1][256:])
    tq["m10.b_out"] = quantizer_from_stat(out_stats["model.10.m.0"], signed=True)
    t_perm["m10.cat"] = list(range(512))
    tq["m10.cat"] = (
        torch.cat([tq["m10.a"][0], tq["m10.b_out"][0]]),
        torch.cat([tq["m10.a"][1], tq["m10.b_out"][1]]),
    )
    t_perm["p5"] = list(range(512))
    tq["p5"] = _fit_conv_out("model.10.cv2.conv", "p5", "pc")

    # Neck Top-Down (11..16)
    t_perm["m12.cat"] = t_perm["p5"] + [512 + x for x in t_perm["p4"]]
    tq["m12.cat"] = (torch.cat([tq["p5"][0], tq["p4"][0]]), torch.cat([tq["p5"][1], tq["p4"][1]]))
    wire_c3k2(13, "m12.cat", "n4")

    t_perm["m15.cat"] = t_perm["n4"] + [512 + x for x in t_perm["p3"]]
    tq["m15.cat"] = (torch.cat([tq["n4"][0], tq["p3"][0]]), torch.cat([tq["n4"][1], tq["p3"][1]]))
    wire_c3k2(16, "m15.cat", "f3")

    # Neck Bottom-Up (17..22)
    m17_mode = layer_mode("model.17.conv")
    t_perm["m17"] = _perm_for("model.17.conv", m17_mode)
    tq["m17"] = _fit_conv_out("model.17.conv", "m17", m17_mode)
    t_perm["m18.cat"] = t_perm["m17"] + [256 + x for x in t_perm["n4"]]
    tq["m18.cat"] = (torch.cat([tq["m17"][0], tq["n4"][0]]), torch.cat([tq["m17"][1], tq["n4"][1]]))
    wire_c3k2(19, "m18.cat", "f4")

    m20_mode = layer_mode("model.20.conv")
    t_perm["m20"] = _perm_for("model.20.conv", m20_mode)
    tq["m20"] = _fit_conv_out("model.20.conv", "m20", m20_mode)
    t_perm["m21.cat"] = t_perm["m20"] + [512 + x for x in t_perm["p5"]]
    tq["m21.cat"] = (torch.cat([tq["m20"][0], tq["p5"][0]]), torch.cat([tq["m20"][1], tq["p5"][1]]))
    wire_c3k2(22, "m21.cat", "f5")

    # Proto branch (model.23.proto)
    pm = layer_mode("model.23.proto.cv1.conv")
    t_perm["proto.cv1"] = _perm_for("model.23.proto.cv1.conv", pm)
    tq["proto.cv1"] = _fit_conv_out("model.23.proto.cv1.conv", "proto.cv1", pm)
    # proto.upsample (linear ConvTranspose -> Conv1x1 + D2S): keep identity order, per-channel MSE output quant
    t_perm["proto.up"] = list(range(256))
    tq["proto.up"] = quantizer_from_stat(stats["model.23.proto.cv2.conv"], signed=True)
    t_perm["proto.cv2"] = _perm_for("model.23.proto.cv2.conv", pm)
    tq["proto.cv2"] = _fit_conv_out("model.23.proto.cv2.conv", "proto.cv2", pm)
    p3_mode = layer_mode("model.23.proto.cv3.conv")
    t_perm["proto.cv3"] = list(range(32))
    if p3_mode == "silu_f32":
        conv_mode["model.23.proto.cv3.conv"] = "silu_f32"
        tq["proto.cv3"] = (torch.ones(32, dtype=torch.float64), torch.zeros(32, dtype=torch.float64))
    else:
        tq["proto.cv3"] = _fit_conv_out("model.23.proto.cv3.conv", "proto.cv3", p3_mode)

    # Detection & Mask-Coeff heads (model.23.cv2, cv3, cv4)
    hm = layer_mode("model.23.cv2.0.0.conv")
    for lvl, fkey in ((0, "f3"), (1, "f4"), (2, "f5")):
        # cv2 (box)
        t_perm[f"cv2.{lvl}.0"] = _perm_for(f"model.23.cv2.{lvl}.0.conv", hm)
        tq[f"cv2.{lvl}.0"] = _fit_conv_out(f"model.23.cv2.{lvl}.0.conv", f"cv2.{lvl}.0", hm)
        t_perm[f"cv2.{lvl}.1"] = _perm_for(f"model.23.cv2.{lvl}.1.conv", hm)
        tq[f"cv2.{lvl}.1"] = _fit_conv_out(f"model.23.cv2.{lvl}.1.conv", f"cv2.{lvl}.1", hm)
        conv_mode[f"model.23.cv2.{lvl}.2"] = "linear_f32"

        # cv3 (cls): DW3x3 -> PW1x1 -> DW3x3 -> PW1x1 -> 1x1(->80)
        # DW3x3 input and output share the same channel permutation.
        t_perm[f"cv3.{lvl}.0.dw"] = t_perm[fkey]
        tq[f"cv3.{lvl}.0.dw"] = _fit_conv_out(f"model.23.cv3.{lvl}.0.0.conv", f"cv3.{lvl}.0.dw", hm)
        # PW0 output shares permutation with DW1.
        if hm == "pc":
            p_pw0 = list(range(256))
        else:
            k0 = _sort_key(out_stats, f"model.23.cv3.{lvl}.0.1.conv")
            k1 = _sort_key(out_stats, f"model.23.cv3.{lvl}.1.0.conv")
            p_pw0 = _make_perm(np.maximum(k0 / (np.median(k0) + 1e-6), k1 / (np.median(k1) + 1e-6)))
        t_perm[f"cv3.{lvl}.0.pw"] = p_pw0
        tq[f"cv3.{lvl}.0.pw"] = _fit_conv_out(f"model.23.cv3.{lvl}.0.1.conv", f"cv3.{lvl}.0.pw", hm)
        t_perm[f"cv3.{lvl}.1.dw"] = p_pw0
        tq[f"cv3.{lvl}.1.dw"] = _fit_conv_out(f"model.23.cv3.{lvl}.1.0.conv", f"cv3.{lvl}.1.dw", hm)
        t_perm[f"cv3.{lvl}.1.pw"] = _perm_for(f"model.23.cv3.{lvl}.1.1.conv", hm)
        tq[f"cv3.{lvl}.1.pw"] = _fit_conv_out(f"model.23.cv3.{lvl}.1.1.conv", f"cv3.{lvl}.1.pw", hm)
        conv_mode[f"model.23.cv3.{lvl}.2"] = "linear_f32"

        # cv4 (mask coeffs)
        t_perm[f"cv4.{lvl}.0"] = _perm_for(f"model.23.cv4.{lvl}.0.conv", hm)
        tq[f"cv4.{lvl}.0"] = _fit_conv_out(f"model.23.cv4.{lvl}.0.conv", f"cv4.{lvl}.0", hm)
        t_perm[f"cv4.{lvl}.1"] = _perm_for(f"model.23.cv4.{lvl}.1.conv", hm)
        tq[f"cv4.{lvl}.1"] = _fit_conv_out(f"model.23.cv4.{lvl}.1.conv", f"cv4.{lvl}.1", hm)
        conv_mode[f"model.23.cv4.{lvl}.2"] = "linear_f32"

    # Build conv -> (in_key, out_key) map
    conv_io: dict[str, tuple[str, str]] = {
        "model.0.conv": ("input", "m0"),
        "model.1.conv": ("m0", "m1"),
        "model.3.conv": ("p2", "m3"),
        "model.5.conv": ("p3", "m5"),
        "model.7.conv": ("p4", "m7"),
        "model.9.cv1.conv": ("m8", "sppf.mid"),
        "model.9.cv2.conv": ("sppf.cat", "sppf.out"),
        "model.10.cv1.conv": ("sppf.out", "m10.cv1"),
        "model.10.cv2.conv": ("m10.cat", "p5"),
        "model.17.conv": ("f3", "m17"),
        "model.20.conv": ("f4", "m20"),
        "model.23.proto.cv1.conv": ("f3", "proto.cv1"),
        "model.23.proto.cv2.conv": ("proto.up", "proto.cv2"),
        "model.23.proto.cv3.conv": ("proto.cv2", "proto.cv3"),
    }
    for idx, in_k, out_k in (
        (2, "m1", "p2"),
        (4, "m3", "p3"),
        (6, "m5", "p4"),
        (8, "m7", "m8"),
        (13, "m12.cat", "n4"),
        (16, "m15.cat", "f3"),
        (19, "m18.cat", "f4"),
        (22, "m21.cat", "f5"),
    ):
        p = f"model.{idx}"
        mp = f"{p}.m.0"
        conv_io[f"{p}.cv1.conv"] = (in_k, f"{p}.cv1")
        conv_io[f"{mp}.cv1.conv"] = (f"{p}.y1", f"{mp}.b0")
        conv_io[f"{mp}.cv2.conv"] = (f"{p}.y1", f"{mp}.short")
        conv_io[f"{mp}.m.0.cv1.conv"] = (f"{mp}.b0", f"{mp}.m.0.cv1")
        conv_io[f"{mp}.m.0.cv2.conv"] = (f"{mp}.m.0.cv1", f"{mp}.m0.cv2")
        conv_io[f"{mp}.m.1.cv1.conv"] = (f"{mp}.b1", f"{mp}.m.1.cv1")
        conv_io[f"{mp}.m.1.cv2.conv"] = (f"{mp}.m.1.cv1", f"{mp}.m1.cv2")
        conv_io[f"{mp}.cv3.conv"] = (f"{mp}.cat", f"{p}.y2")
        conv_io[f"{p}.cv2.conv"] = (f"{p}.cat", out_k)

    for lvl, fkey in ((0, "f3"), (1, "f4"), (2, "f5")):
        conv_io[f"model.23.cv2.{lvl}.0.conv"] = (fkey, f"cv2.{lvl}.0")
        conv_io[f"model.23.cv2.{lvl}.1.conv"] = (f"cv2.{lvl}.0", f"cv2.{lvl}.1")
        conv_io[f"model.23.cv2.{lvl}.2"] = (f"cv2.{lvl}.1", f"cv2.{lvl}.out")

        conv_io[f"model.23.cv3.{lvl}.0.0.conv"] = (fkey, f"cv3.{lvl}.0.dw")
        conv_io[f"model.23.cv3.{lvl}.0.1.conv"] = (f"cv3.{lvl}.0.dw", f"cv3.{lvl}.0.pw")
        conv_io[f"model.23.cv3.{lvl}.1.0.conv"] = (f"cv3.{lvl}.0.pw", f"cv3.{lvl}.1.dw")
        conv_io[f"model.23.cv3.{lvl}.1.1.conv"] = (f"cv3.{lvl}.1.dw", f"cv3.{lvl}.1.pw")
        conv_io[f"model.23.cv3.{lvl}.2"] = (f"cv3.{lvl}.1.pw", f"cv3.{lvl}.out")

        conv_io[f"model.23.cv4.{lvl}.0.conv"] = (fkey, f"cv4.{lvl}.0")
        conv_io[f"model.23.cv4.{lvl}.1.conv"] = (f"cv4.{lvl}.0", f"cv4.{lvl}.1")
        conv_io[f"model.23.cv4.{lvl}.2"] = (f"cv4.{lvl}.1", f"cv4.{lvl}.out")

    return {"t_perm": t_perm, "tq": tq, "pre_q": pre_q, "conv_mode": conv_mode, "conv_io": conv_io}


RECIPE_CONFIGS: dict[str, dict] = {
    "static_int8_pc": {
        "body_mode": "pc",
        "head_mode": "pc",
        "proto_mode": "pc",
        "proto_out_mode": "pc",
        "fast_add": False,
    },
    "hybrid_g16_u7": {
        "body_mode": "g16_u7",
        "head_mode": "pc",
        "proto_mode": "pc",
        "proto_out_mode": "pc",
        "fast_add": False,
    },
    "hybrid_g32_u7": {
        "body_mode": "g32_u7",
        "head_mode": "pc",
        "proto_mode": "pc",
        "proto_out_mode": "pc",
        "fast_add": False,
    },
    "all_g32_u7_head_g16": {
        "body_mode": "g32_u7",
        "head_mode": "g16_u7",
        "proto_mode": "g16_u7",
        "proto_out_mode": "pc",
        "fast_add": False,
    },
    "all_g32_u7": {
        "body_mode": "g32_u7",
        "head_mode": "g32_u7",
        "proto_mode": "g32_u7",
        "proto_out_mode": "pc",
        "fast_add": False,
    },
    "all_g32_u7_fastadd": {
        "body_mode": "g32_u7",
        "head_mode": "g32_u7",
        "proto_mode": "g32_u7",
        "proto_out_mode": "pc",
        "fast_add": True,
    },
    "body_g32_u7_fastadd_head_g16": {
        "body_mode": "g32_u7",
        "head_mode": "g16_u7",
        "proto_mode": "g32_u7",
        "proto_out_mode": "pc",
        "fast_add": True,
    },
    "all_g32_u7_fastadd_proto_f32": {
        "body_mode": "g32_u7",
        "head_mode": "g32_u7",
        "proto_mode": "g32_u7",
        "proto_out_mode": "silu_f32",
        "fast_add": True,
    },
    "all_g32_u7_fastadd_proto_g32": {
        "body_mode": "g32_u7",
        "head_mode": "g32_u7",
        "proto_mode": "g32_u7",
        "proto_out_mode": "g32_u7",
        "fast_add": True,
    },
}


@torch.no_grad()
def build_recipe(
    recipe_name: str,
    weights_path: Path = WEIGHTS,
    device: str = "cuda:0",
    out_dir: Path = OUT_DIR,
) -> nn.Module:
    if recipe_name == "fp32":
        return load_yolo11m_seg(weights_path, device=device, precision=FP32, fold_bn=True)
    if recipe_name == "fp16":
        return load_yolo11m_seg(weights_path, device=device, precision=FP16, fold_bn=True)
    if recipe_name not in RECIPE_CONFIGS:
        raise ValueError(f"Unknown recipe {recipe_name!r}; expected one of {sorted(RECIPE_CONFIGS)}")

    cfg = RECIPE_CONFIGS[recipe_name]
    net = load_yolo11m_seg(weights_path, device=device, precision=FP32, fold_bn=True)
    stats, out_stats = load_calibration(out_dir / "calib.pt", device=device)
    plan = build_quant_plan(net, stats, out_stats, **cfg)
    t_perm, tq, pre_q, conv_mode, conv_io = (
        plan["t_perm"],
        plan["tq"],
        plan["pre_q"],
        plan["conv_mode"],
        plan["conv_io"],
    )
    mods = dict(net.named_modules())

    # 1. Replace every Conv2d in conv_io (regular and DW3x3)
    for cname, (in_k, out_k) in conv_io.items():
        mod = mods[cname]
        assert isinstance(mod, nn.Conv2d)
        s_in, z_in = tq[in_k]
        mode = conv_mode[cname]
        is_dw = mod.groups == mod.in_channels and mod.groups > 1

        if is_dw:
            w_dq, _, _ = quantize_dw_conv(mod, s_in.float(), stats[cname].get("H"), method="gptq")
        else:
            taps = mod.kernel_size[0] * mod.kernel_size[1]
            codes, s_w = _quantize_conv_cached(cname, mod.weight, stats[cname]["H"], s_in, taps, device, out_dir)
            w_dq = (codes.double() * s_w[:, None] / s_in.double().repeat_interleave(taps)[None, :]).reshape(
                mod.weight.shape
            ).float()

        if mode in ("linear_f32", "silu_f32"):
            rep = StaticInt8Conv2d(mod, w_dq, s_in, z_in, act_mode=mode).to(device)
        else:
            s_pre, z_pre = pre_q[cname]
            s_post, z_post = tq[out_k]
            qmax = 127 if mode in ("g32_u7", "g16_u7") else 255
            lut = _build_lut_tensor(s_pre, z_pre, s_post, z_post, mode, t_perm[out_k]) if mode != "pc" else None
            rep = StaticInt8Conv2d(
                mod, w_dq, s_in, z_in, s_pre, z_pre, s_post, z_post, act_mode=mode, lut_table=lut, qmax=qmax
            ).to(device)

        _set_submodule(net, cname, rep)
        # Disable redundant nn.SiLU on parent ConvBNAct since activation is fused inside StaticInt8Conv2d
        if cname.endswith(".conv"):
            parent_name = cname.rsplit(".conv", 1)[0]
            parent = mods[parent_name]
            if isinstance(parent, ConvBNAct):
                parent.act = nn.Identity()

    # 2. Replace Proto.upsample (ConvTranspose2d -> folded Conv1x1 + DepthToSpace2x)
    up_orig = mods["model.23.proto.upsample"]
    assert isinstance(up_orig, nn.ConvTranspose2d)
    conv_1x1 = conv_transpose_2x2_s2_to_conv1x1(up_orig.weight.detach().cpu(), up_orig.bias.detach().cpu())
    s_in, z_in = tq["proto.cv1"]
    s_out, z_out = tq["proto.up"]
    codes_up, s_w_up = _quantize_conv_cached(
        "model.23.proto.upsample_1x1", conv_1x1.weight, stats["model.23.proto.upsample"]["H"], s_in, 1, device, out_dir
    )
    w_dq_up = (codes_up.double() * s_w_up[:, None] / s_in.double()[None, :]).reshape(conv_1x1.weight.shape).float()
    rep_up = StaticInt8ProtoUpsample(w_dq_up, conv_1x1.bias, s_in, z_in, s_out, z_out).to(device)
    _set_submodule(net, "model.23.proto.upsample", rep_up)

    # 3. Replace Bottleneck residual adds with exact quantized output
    for idx in (2, 4, 6, 8, 13, 16, 19, 22):
        mp = f"model.{idx}.m.0"
        for bi in range(2):
            bp = f"{mp}.m.{bi}"
            s_o, z_o = tq[f"{mp}.b{bi + 1}"]
            _set_submodule(net, bp, QuantResidualBottleneck(mods[bp], s_o, z_o).to(device))

    # 4. Replace C2PSA PSABlock with Dynamic W8A8 + FP16 HMX attention
    psa_orig = mods["model.10.m.0"]
    assert isinstance(psa_orig, PSABlock)
    s_bi, z_bi = tq["m10.b_in"]
    s_bo, z_bo = tq["m10.b_out"]
    _set_submodule(
        net, "model.10.m.0", W8A8PSABlock(psa_orig, stats, "model.10.m.0", s_bi, z_bi, s_bo, z_bo, device).to(device)
    )

    return net


TABLE_RECIPES = [
    "fp32",
    "static_int8_pc",
    "hybrid_g16_u7",
    "hybrid_g32_u7",
    "all_g32_u7_head_g16",
    "all_g32_u7",
    "body_g32_u7_fastadd_head_g16",
    "all_g32_u7_fastadd",
]
