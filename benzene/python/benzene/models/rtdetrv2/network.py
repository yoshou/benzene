"""Standalone PyTorch implementation of RT-DETRv2-R50 (rtdetrv2_r50vd_6x_coco).

Faithfully reproduces lyuwenyu/RT-DETR (rtdetrv2_pytorch) without external framework
dependencies, loads the official EMA checkpoint cleanly, exposes explicit q/k/v/out
Linear projections for quantization, and folds all BatchNorm2d/FrozenBatchNorm2d and
RepVggBlock branches into plain Conv2d(bias=True) modules.
"""

from __future__ import annotations

import copy
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .paths import WEIGHTS

MSCOCO_CATEGORY_IDS: tuple[int, ...] = (
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
    11, 13, 14, 15, 16, 17, 18, 19, 20, 21,
    22, 23, 24, 25, 27, 28, 31, 32, 33, 34,
    35, 36, 37, 38, 39, 40, 41, 42, 43, 44,
    46, 47, 48, 49, 50, 51, 52, 53, 54, 55,
    56, 57, 58, 59, 60, 61, 62, 63, 64, 65,
    67, 70, 72, 73, 74, 75, 76, 77, 78, 79,
    80, 81, 82, 84, 85, 86, 87, 88, 89, 90,
)
MSCOCO_LABEL_TO_CAT: dict[int, int] = {i: cid for i, cid in enumerate(MSCOCO_CATEGORY_IDS)}
MSCOCO_CAT_TO_LABEL: dict[int, int] = {cid: i for i, cid in enumerate(MSCOCO_CATEGORY_IDS)}


@dataclass(frozen=True)
class Precision:
    backbone: torch.dtype | None = None
    encoder: torch.dtype | None = None
    decoder: torch.dtype | None = None


FP32 = Precision()
FP16 = Precision(torch.float16, torch.float16, torch.float16)


def _autocast(device: torch.device, dtype: torch.dtype | None):
    if dtype is None:
        return torch.autocast(device_type=device.type, enabled=False)
    return torch.autocast(device_type=device.type, dtype=dtype, enabled=True)


def get_activation(act: str | None) -> nn.Module:
    if act is None:
        return nn.Identity()
    a = act.lower()
    if a == "relu":
        return nn.ReLU(inplace=True)
    if a in ("silu", "swish"):
        return nn.SiLU(inplace=True)
    if a == "gelu":
        return nn.GELU()
    raise ValueError(f"Unsupported activation: {act}")


def inverse_sigmoid(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    x = x.clip(min=0.0, max=1.0)
    return torch.log(x.clip(min=eps) / (1.0 - x).clip(min=eps))


class FrozenBatchNorm2d(nn.Module):
    def __init__(self, num_features: int, eps: float = 1e-5):
        super().__init__()
        self.register_buffer("weight", torch.ones(num_features))
        self.register_buffer("bias", torch.zeros(num_features))
        self.register_buffer("running_mean", torch.zeros(num_features))
        self.register_buffer("running_var", torch.ones(num_features))
        self.eps = eps
        self.num_features = num_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight.reshape(1, -1, 1, 1)
        b = self.bias.reshape(1, -1, 1, 1)
        rv = self.running_var.reshape(1, -1, 1, 1)
        rm = self.running_mean.reshape(1, -1, 1, 1)
        scale = w * (rv + self.eps).rsqrt()
        bias = b - rm * scale
        return x * scale + bias


class ConvNormLayer(nn.Module):
    def __init__(
        self,
        ch_in: int,
        ch_out: int,
        kernel_size: int,
        stride: int,
        padding: int | None = None,
        bias: bool = False,
        act: str | None = None,
        frozen_bn: bool = False,
    ):
        super().__init__()
        self.conv = nn.Conv2d(
            ch_in,
            ch_out,
            kernel_size,
            stride,
            padding=(kernel_size - 1) // 2 if padding is None else padding,
            bias=bias,
        )
        self.norm: nn.Module = FrozenBatchNorm2d(ch_out) if frozen_bn else nn.BatchNorm2d(ch_out)
        self.act = get_activation(act)

    def fold_bn(self) -> None:
        if isinstance(self.norm, nn.Identity):
            return
        w, b = fuse_conv_bn_weights(self.conv, self.norm)
        c = self.conv
        fused = nn.Conv2d(c.in_channels, c.out_channels, c.kernel_size, c.stride, c.padding, bias=True).to(
            w.device, w.dtype
        )
        fused.weight.data.copy_(w)
        fused.bias.data.copy_(b)
        self.conv = fused
        self.norm = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


def fuse_conv_bn_weights(conv: nn.Conv2d, bn: nn.Module) -> tuple[torch.Tensor, torch.Tensor]:
    """Fold Conv2d + (Frozen)BatchNorm2d into (weight, bias) in float32."""
    w = conv.weight.detach().float()
    b_conv = conv.bias.detach().float() if conv.bias is not None else torch.zeros(w.shape[0], device=w.device)
    gamma = bn.weight.detach().float()
    beta = bn.bias.detach().float()
    rm = bn.running_mean.detach().float()
    rv = bn.running_var.detach().float()
    eps = float(bn.eps)
    scale = gamma * torch.rsqrt(rv + eps)
    w_fused = w * scale.reshape(-1, 1, 1, 1)
    b_fused = (b_conv - rm) * scale + beta
    return w_fused, b_fused


class ExplicitMHA(nn.Module):
    """MultiheadAttention with explicit q/k/v/out nn.Linear projections for per-layer quantization."""

    def __init__(self, embed_dim: int = 256, num_heads: int = 8):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, q_in: torch.Tensor, k_in: torch.Tensor, v_in: torch.Tensor) -> torch.Tensor:
        b, nq, _ = q_in.shape
        nk = k_in.shape[1]
        q = self.q_proj(q_in).reshape(b, nq, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(k_in).reshape(b, nk, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(v_in).reshape(b, nk, self.num_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(b, nq, self.embed_dim)
        return self.out_proj(out)


# --------------------------------------------------------------------------- Backbone (PResNet-50-vd)
class BottleNeck(nn.Module):
    expansion = 4

    def __init__(self, ch_in: int, ch_out: int, stride: int, shortcut: bool, act: str = "relu"):
        super().__init__()
        self.branch2a = ConvNormLayer(ch_in, ch_out, 1, 1, act=act, frozen_bn=True)
        self.branch2b = ConvNormLayer(ch_out, ch_out, 3, stride, act=act, frozen_bn=True)
        self.branch2c = ConvNormLayer(ch_out, ch_out * self.expansion, 1, 1, act=None, frozen_bn=True)
        self.shortcut = shortcut
        if not shortcut:
            if stride == 2:
                self.short: nn.Module = nn.Sequential(
                    OrderedDict(
                        [
                            ("pool", nn.AvgPool2d(2, 2, 0, ceil_mode=True)),
                            ("conv", ConvNormLayer(ch_in, ch_out * self.expansion, 1, 1, act=None, frozen_bn=True)),
                        ]
                    )
                )
            else:
                self.short = ConvNormLayer(ch_in, ch_out * self.expansion, 1, stride, act=None, frozen_bn=True)
        self.act = get_activation(act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.branch2c(self.branch2b(self.branch2a(x)))
        short = x if self.shortcut else self.short(x)
        return self.act(out + short)


class Blocks(nn.Module):
    def __init__(self, ch_in: int, ch_out: int, count: int, stage_num: int, act: str = "relu"):
        super().__init__()
        self.blocks = nn.ModuleList()
        for i in range(count):
            self.blocks.append(
                BottleNeck(
                    ch_in,
                    ch_out,
                    stride=2 if i == 0 and stage_num != 2 else 1,
                    shortcut=(i != 0),
                    act=act,
                )
            )
            if i == 0:
                ch_in = ch_out * BottleNeck.expansion

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return x


class PResNet50vd(nn.Module):
    def __init__(self, return_idx: tuple[int, ...] = (1, 2, 3)):
        super().__init__()
        self.conv1 = nn.Sequential(
            OrderedDict(
                [
                    ("conv1_1", ConvNormLayer(3, 32, 3, 2, act="relu", frozen_bn=True)),
                    ("conv1_2", ConvNormLayer(32, 32, 3, 1, act="relu", frozen_bn=True)),
                    ("conv1_3", ConvNormLayer(32, 64, 3, 1, act="relu", frozen_bn=True)),
                ]
            )
        )
        block_nums = (3, 4, 6, 3)
        ch_out_list = (64, 128, 256, 512)
        ch_in = 64
        self.res_layers = nn.ModuleList()
        for i in range(4):
            self.res_layers.append(Blocks(ch_in, ch_out_list[i], block_nums[i], stage_num=i + 2))
            ch_in = ch_out_list[i] * 4
        self.return_idx = return_idx

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        x = self.conv1(x)
        x = F.max_pool2d(x, kernel_size=3, stride=2, padding=1)
        outs: list[torch.Tensor] = []
        for idx, stage in enumerate(self.res_layers):
            x = stage(x)
            if idx in self.return_idx:
                outs.append(x)
        return outs


# --------------------------------------------------------------------------- Hybrid Encoder (AIFI + CCFF)
class RepVggBlock(nn.Module):
    def __init__(self, ch_in: int, ch_out: int, act: str = "silu"):
        super().__init__()
        self.ch_in = ch_in
        self.ch_out = ch_out
        self.conv1: nn.Module = ConvNormLayer(ch_in, ch_out, 3, 1, padding=1, act=None)
        self.conv2: nn.Module = ConvNormLayer(ch_in, ch_out, 1, 1, padding=0, act=None)
        self.act = get_activation(act)
        self.conv: nn.Conv2d | None = None

    def convert_to_deploy(self) -> None:
        if self.conv is not None:
            return
        k3, b3 = fuse_conv_bn_weights(self.conv1.conv, self.conv1.norm)
        k1, b1 = fuse_conv_bn_weights(self.conv2.conv, self.conv2.norm)
        k = k3 + F.pad(k1, [1, 1, 1, 1])
        b = b3 + b1
        conv = nn.Conv2d(self.ch_in, self.ch_out, 3, 1, padding=1, bias=True).to(k.device, k.dtype)
        conv.weight.data.copy_(k)
        conv.bias.data.copy_(b)
        self.conv = conv
        self.conv1 = nn.Identity()
        self.conv2 = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.conv is not None:
            y = self.conv(x)
        else:
            y = self.conv1(x) + self.conv2(x)
        return self.act(y)


class CSPRepLayer(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, num_blocks: int = 3, expansion: float = 1.0, act: str = "silu"):
        super().__init__()
        hidden = int(out_channels * expansion)
        self.conv1 = ConvNormLayer(in_channels, hidden, 1, 1, bias=False, act=act)
        self.conv2 = ConvNormLayer(in_channels, hidden, 1, 1, bias=False, act=act)
        self.bottlenecks = nn.Sequential(*[RepVggBlock(hidden, hidden, act=act) for _ in range(num_blocks)])
        self.conv3: nn.Module = (
            ConvNormLayer(hidden, out_channels, 1, 1, bias=False, act=act) if hidden != out_channels else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_1 = self.bottlenecks(self.conv1(x))
        x_2 = self.conv2(x)
        return self.conv3(x_1 + x_2)


class TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model: int = 256, nhead: int = 8, dim_feedforward: int = 1024, activation: str = "gelu"):
        super().__init__()
        self.self_attn = ExplicitMHA(d_model, nhead)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.activation = get_activation(activation)

    def forward(self, src: torch.Tensor, pos_embed: torch.Tensor) -> torch.Tensor:
        q = k = src + pos_embed
        attn_out = self.self_attn(q, k, src)
        src = self.norm1(src + attn_out)
        ffn_out = self.linear2(self.activation(self.linear1(src)))
        return self.norm2(src + ffn_out)


class TransformerEncoder(nn.Module):
    def __init__(self, encoder_layer: TransformerEncoderLayer, num_layers: int = 1):
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(encoder_layer) for _ in range(num_layers)])

    def forward(self, src: torch.Tensor, pos_embed: torch.Tensor) -> torch.Tensor:
        out = src
        for layer in self.layers:
            out = layer(out, pos_embed=pos_embed)
        return out


def build_2d_sincos_position_embedding(w: int, h: int, embed_dim: int = 256, temperature: float = 10000.0) -> torch.Tensor:
    grid_w = torch.arange(int(w), dtype=torch.float32)
    grid_h = torch.arange(int(h), dtype=torch.float32)
    grid_h, grid_w = torch.meshgrid(grid_h, grid_w, indexing="ij")
    pos_dim = embed_dim // 4
    omega = torch.arange(pos_dim, dtype=torch.float32) / pos_dim
    omega = 1.0 / (temperature**omega)
    out_w = grid_w.flatten()[..., None] @ omega[None]
    out_h = grid_h.flatten()[..., None] @ omega[None]
    return torch.concat([out_h.sin(), out_h.cos(), out_w.sin(), out_w.cos()], dim=1)[None, :, :]


class HybridEncoder(nn.Module):
    def __init__(
        self,
        in_channels: tuple[int, ...] = (512, 1024, 2048),
        feat_strides: tuple[int, ...] = (8, 16, 32),
        hidden_dim: int = 256,
        nhead: int = 8,
        dim_feedforward: int = 1024,
        eval_spatial_size: tuple[int, int] = (640, 640),
    ):
        super().__init__()
        self.in_channels = in_channels
        self.feat_strides = feat_strides
        self.hidden_dim = hidden_dim
        self.eval_spatial_size = eval_spatial_size

        self.input_proj = nn.ModuleList(
            [ConvNormLayer(c, hidden_dim, 1, 1, padding=0, bias=False, act=None) for c in in_channels]
        )

        enc_layer = TransformerEncoderLayer(hidden_dim, nhead=nhead, dim_feedforward=dim_feedforward, activation="gelu")
        self.encoder = nn.ModuleList([TransformerEncoder(enc_layer, num_layers=1)])

        self.lateral_convs = nn.ModuleList([ConvNormLayer(hidden_dim, hidden_dim, 1, 1, act="silu") for _ in range(2)])
        self.fpn_blocks = nn.ModuleList([CSPRepLayer(hidden_dim * 2, hidden_dim, 3, 1.0, act="silu") for _ in range(2)])

        self.downsample_convs = nn.ModuleList([ConvNormLayer(hidden_dim, hidden_dim, 3, 2, act="silu") for _ in range(2)])
        self.pan_blocks = nn.ModuleList([CSPRepLayer(hidden_dim * 2, hidden_dim, 3, 1.0, act="silu") for _ in range(2)])

        h5 = eval_spatial_size[0] // feat_strides[2]
        w5 = eval_spatial_size[1] // feat_strides[2]
        self.register_buffer("pos_embed2", build_2d_sincos_position_embedding(w5, h5, hidden_dim), persistent=False)

    def forward(self, feats: list[torch.Tensor]) -> list[torch.Tensor]:
        proj_feats = [self.input_proj[i](feat) for i, feat in enumerate(feats)]

        # AIFI on S5 (idx=2)
        h, w = proj_feats[2].shape[2:]
        src_flat = proj_feats[2].flatten(2).permute(0, 2, 1)
        pos = (
            self.pos_embed2.to(src_flat.device, src_flat.dtype)
            if (h, w) == (self.eval_spatial_size[0] // 32, self.eval_spatial_size[1] // 32)
            else build_2d_sincos_position_embedding(w, h, self.hidden_dim).to(src_flat.device, src_flat.dtype)
        )
        mem = self.encoder[0](src_flat, pos_embed=pos)
        proj_feats[2] = mem.permute(0, 2, 1).reshape(-1, self.hidden_dim, h, w).contiguous()

        # Top-down FPN
        inner_outs = [proj_feats[2]]
        for idx in (2, 1):
            feat_hi = self.lateral_convs[2 - idx](inner_outs[0])
            inner_outs[0] = feat_hi
            up = F.interpolate(feat_hi, scale_factor=2.0, mode="nearest")
            inner_out = self.fpn_blocks[2 - idx](torch.concat([up, proj_feats[idx - 1]], dim=1))
            inner_outs.insert(0, inner_out)

        # Bottom-up PAN
        outs = [inner_outs[0]]
        for idx in (0, 1):
            down = self.downsample_convs[idx](outs[-1])
            outs.append(self.pan_blocks[idx](torch.concat([down, inner_outs[idx + 1]], dim=1)))

        return outs


# --------------------------------------------------------------------------- Decoder (RTDETRTransformerv2)
class MLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, num_layers: int):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x


def deformable_attention_core(
    value: torch.Tensor,
    spatial_shapes: list[tuple[int, int]],
    sampling_locations: torch.Tensor,
    attention_weights: torch.Tensor,
    num_points_list: tuple[int, ...] = (4, 4, 4),
) -> torch.Tensor:
    bs, _, n_head, head_dim = value.shape
    _, len_q, _, _, _ = sampling_locations.shape
    split_shape = [h * w for h, w in spatial_shapes]
    value_list = value.permute(0, 2, 3, 1).flatten(0, 1).split(split_shape, dim=-1)
    sampling_grids = (2.0 * sampling_locations - 1.0).permute(0, 2, 1, 3, 4).flatten(0, 1)
    loc_list = sampling_grids.split(list(num_points_list), dim=-2)

    sampled_list = []
    for lvl, (h, w) in enumerate(spatial_shapes):
        val_l = value_list[lvl].reshape(bs * n_head, head_dim, h, w)
        sampled_l = F.grid_sample(
            val_l.float(), loc_list[lvl].float(), mode="bilinear", padding_mode="zeros", align_corners=False
        )
        sampled_list.append(sampled_l)

    weights = attention_weights.float().permute(0, 2, 1, 3).reshape(bs * n_head, 1, len_q, sum(num_points_list))
    out = (torch.concat(sampled_list, dim=-1) * weights).sum(-1).reshape(bs, n_head * head_dim, len_q)
    return out.permute(0, 2, 1).to(value.dtype)


class MSDeformableAttention(nn.Module):
    def __init__(
        self,
        embed_dim: int = 256,
        num_heads: int = 8,
        num_levels: int = 3,
        num_points: tuple[int, ...] = (4, 4, 4),
        offset_scale: float = 0.5,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.num_levels = num_levels
        self.num_points_list = num_points
        self.offset_scale = offset_scale
        self.head_dim = embed_dim // num_heads
        self.total_points = num_heads * sum(num_points)

        num_points_scale = [1.0 / n for n in num_points for _ in range(n)]
        self.register_buffer("num_points_scale", torch.tensor(num_points_scale, dtype=torch.float32))

        self.sampling_offsets = nn.Linear(embed_dim, self.total_points * 2)
        self.attention_weights = nn.Linear(embed_dim, self.total_points)
        self.value_proj = nn.Linear(embed_dim, embed_dim)
        self.output_proj = nn.Linear(embed_dim, embed_dim)

    def forward(
        self,
        query: torch.Tensor,
        reference_points: torch.Tensor,
        value: torch.Tensor,
        spatial_shapes: list[tuple[int, int]],
    ) -> torch.Tensor:
        bs, len_q = query.shape[:2]
        len_v = value.shape[1]
        val = self.value_proj(value).reshape(bs, len_v, self.num_heads, self.head_dim)
        offsets = self.sampling_offsets(query).reshape(bs, len_q, self.num_heads, sum(self.num_points_list), 2)
        weights = F.softmax(
            self.attention_weights(query).float().reshape(bs, len_q, self.num_heads, sum(self.num_points_list)), dim=-1
        )
        scale = self.num_points_scale.to(query.device, dtype=torch.float32).unsqueeze(-1)
        ref = reference_points.float()
        locs = ref[:, :, None, :, :2] + offsets.float() * scale * ref[:, :, None, :, 2:] * self.offset_scale
        out = deformable_attention_core(val, spatial_shapes, locs, weights, self.num_points_list)
        return self.output_proj(out)


class TransformerDecoderLayer(nn.Module):
    def __init__(self, d_model: int = 256, n_head: int = 8, dim_feedforward: int = 1024, num_levels: int = 3):
        super().__init__()
        self.self_attn = ExplicitMHA(d_model, n_head)
        self.norm1 = nn.LayerNorm(d_model)
        self.cross_attn = MSDeformableAttention(d_model, n_head, num_levels, (4, 4, 4))
        self.norm2 = nn.LayerNorm(d_model)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm3 = nn.LayerNorm(d_model)

    def forward(
        self,
        target: torch.Tensor,
        reference_points: torch.Tensor,
        memory: torch.Tensor,
        spatial_shapes: list[tuple[int, int]],
        query_pos_embed: torch.Tensor,
    ) -> torch.Tensor:
        q = k = target + query_pos_embed
        t2 = self.self_attn(q, k, target)
        target = self.norm1(target + t2)

        t2 = self.cross_attn(target + query_pos_embed, reference_points, memory, spatial_shapes)
        target = self.norm2(target + t2)

        t2 = self.linear2(F.relu(self.linear1(target)))
        return self.norm3(target + t2)


class TransformerDecoder(nn.Module):
    def __init__(self, decoder_layer: TransformerDecoderLayer, num_layers: int = 6):
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(decoder_layer) for _ in range(num_layers)])
        self.num_layers = num_layers

    def forward(
        self,
        target: torch.Tensor,
        ref_points_unact: torch.Tensor,
        memory: torch.Tensor,
        spatial_shapes: list[tuple[int, int]],
        bbox_head: nn.ModuleList,
        score_head: nn.ModuleList,
        query_pos_head: nn.Module,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ref_points = torch.sigmoid(ref_points_unact.float()).to(target.dtype)
        output = target
        for i, layer in enumerate(self.layers):
            query_pos_embed = query_pos_head(ref_points)
            output = layer(output, ref_points.unsqueeze(2), memory, spatial_shapes, query_pos_embed)
            delta = bbox_head[i](output).float()
            inter_ref = torch.sigmoid(delta + inverse_sigmoid(ref_points.float()))
            if i == self.num_layers - 1:
                return inter_ref, score_head[i](output).float()
            ref_points = inter_ref.to(target.dtype)
        raise RuntimeError("unreachable")


class RTDETRTransformerv2(nn.Module):
    def __init__(
        self,
        num_classes: int = 80,
        hidden_dim: int = 256,
        num_queries: int = 300,
        feat_strides: tuple[int, ...] = (8, 16, 32),
        num_layers: int = 6,
        eval_spatial_size: tuple[int, int] = (640, 640),
        eps: float = 1e-2,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.num_queries = num_queries
        self.feat_strides = feat_strides
        self.eval_spatial_size = eval_spatial_size
        self.eps = eps

        self.input_proj = nn.ModuleList(
            [ConvNormLayer(hidden_dim, hidden_dim, 1, 1, padding=0, bias=False, act=None) for _ in range(3)]
        )

        dec_layer = TransformerDecoderLayer(hidden_dim, 8, 1024, 3)
        self.decoder = TransformerDecoder(dec_layer, num_layers)
        self.denoising_class_embed = nn.Embedding(num_classes + 1, hidden_dim, padding_idx=num_classes)
        self.query_pos_head = MLP(4, 2 * hidden_dim, hidden_dim, 2)

        self.enc_output = nn.Sequential(
            OrderedDict([("proj", nn.Linear(hidden_dim, hidden_dim)), ("norm", nn.LayerNorm(hidden_dim))])
        )
        self.enc_score_head = nn.Linear(hidden_dim, num_classes)
        self.enc_bbox_head = MLP(hidden_dim, hidden_dim, 4, 3)

        self.dec_score_head = nn.ModuleList([nn.Linear(hidden_dim, num_classes) for _ in range(num_layers)])
        self.dec_bbox_head = nn.ModuleList([MLP(hidden_dim, hidden_dim, 4, 3) for _ in range(num_layers)])

        anchors, valid_mask = self._generate_anchors()
        self.register_buffer("anchors", anchors)
        self.register_buffer("valid_mask", valid_mask)

    def _generate_anchors(self, spatial_shapes: list[tuple[int, int]] | None = None, grid_size: float = 0.05):
        if spatial_shapes is None:
            eh, ew = self.eval_spatial_size
            spatial_shapes = [(eh // s, ew // s) for s in self.feat_strides]
        anchors = []
        for lvl, (h, w) in enumerate(spatial_shapes):
            gy, gx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
            gxy = (torch.stack([gx, gy], dim=-1).unsqueeze(0) + 0.5) / torch.tensor([w, h], dtype=torch.float32)
            wh = torch.ones_like(gxy) * grid_size * (2.0**lvl)
            anchors.append(torch.concat([gxy, wh], dim=-1).reshape(-1, h * w, 4))
        anchors = torch.concat(anchors, dim=1)
        valid_mask = ((anchors > self.eps) & (anchors < 1.0 - self.eps)).all(-1, keepdim=True)
        anchors_unact = torch.log(anchors / (1.0 - anchors))
        anchors_unact = torch.where(valid_mask, anchors_unact, torch.tensor(float("inf")))
        return anchors_unact, valid_mask

    def forward(self, feats: list[torch.Tensor]) -> dict[str, torch.Tensor]:
        proj_feats = [self.input_proj[i](f) for i, f in enumerate(feats)]
        spatial_shapes = [(f.shape[2], f.shape[3]) for f in proj_feats]
        memory = torch.concat([f.flatten(2).permute(0, 2, 1) for f in proj_feats], dim=1)

        if spatial_shapes == [(self.eval_spatial_size[0] // s, self.eval_spatial_size[1] // s) for s in self.feat_strides]:
            anchors = self.anchors.to(memory.device, dtype=torch.float32)
            valid_mask = self.valid_mask.to(memory.device, memory.dtype)
        else:
            anchors, valid_mask = self._generate_anchors(spatial_shapes)
            anchors = anchors.to(memory.device, dtype=torch.float32)
            valid_mask = valid_mask.to(memory.device, memory.dtype)

        masked_mem = valid_mask * memory
        out_mem = self.enc_output(masked_mem)
        enc_logits = self.enc_score_head(out_mem).float()

        _, topk_ind = torch.topk(enc_logits.max(-1).values, self.num_queries, dim=-1)
        init_content = out_mem.gather(1, topk_ind.unsqueeze(-1).expand(-1, -1, self.hidden_dim))
        topk_anchors = anchors.expand(memory.shape[0], -1, -1).gather(1, topk_ind.unsqueeze(-1).expand(-1, -1, 4))
        init_ref_unact = self.enc_bbox_head(init_content).float() + topk_anchors

        pred_boxes, pred_logits = self.decoder(
            init_content,
            init_ref_unact,
            memory,
            spatial_shapes,
            self.dec_bbox_head,
            self.dec_score_head,
            self.query_pos_head,
        )
        return {"pred_logits": pred_logits, "pred_boxes": pred_boxes}


class RTDETRv2(nn.Module):
    def __init__(self, eval_spatial_size: tuple[int, int] = (640, 640), precision: Precision = FP32):
        super().__init__()
        self.precision = precision
        self.backbone = PResNet50vd(return_idx=(1, 2, 3))
        self.encoder = HybridEncoder(eval_spatial_size=eval_spatial_size)
        self.decoder = RTDETRTransformerv2(eval_spatial_size=eval_spatial_size)

    def convert_to_deploy(self, fold_bn: bool = True) -> RTDETRv2:
        for m in self.modules():
            if isinstance(m, RepVggBlock):
                m.convert_to_deploy()
        if fold_bn:
            for m in self.modules():
                if isinstance(m, ConvNormLayer):
                    m.fold_bn()
        return self

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        with _autocast(x.device, self.precision.backbone):
            feats = self.backbone(x)
        with _autocast(x.device, self.precision.encoder):
            feats = self.encoder(feats)
        with _autocast(x.device, self.precision.decoder):
            return self.decoder(feats)


def _convert_checkpoint_state_dict(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Split nn.MultiheadAttention in_proj_{weight,bias} into explicit q/k/v_proj tensors."""
    out: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if k.endswith(".self_attn.in_proj_weight"):
            prefix = k[: -len("in_proj_weight")]
            wq, wk, wv = v.chunk(3, dim=0)
            out[prefix + "q_proj.weight"] = wq
            out[prefix + "k_proj.weight"] = wk
            out[prefix + "v_proj.weight"] = wv
        elif k.endswith(".self_attn.in_proj_bias"):
            prefix = k[: -len("in_proj_bias")]
            bq, bk, bv = v.chunk(3, dim=0)
            out[prefix + "q_proj.bias"] = bq
            out[prefix + "k_proj.bias"] = bk
            out[prefix + "v_proj.bias"] = bv
        else:
            out[k] = v
    return out


def load_rtdetrv2(
    weights_path: Path = WEIGHTS,
    device: str = "cpu",
    precision: Precision = FP32,
    deploy: bool = True,
    fold_bn: bool = True,
) -> RTDETRv2:
    model = RTDETRv2(eval_spatial_size=(640, 640), precision=precision)
    ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
    raw_sd = ckpt["ema"]["module"] if "ema" in ckpt else ckpt["model"]
    sd = _convert_checkpoint_state_dict(raw_sd)
    model.load_state_dict(sd, strict=True)
    model.eval()
    if deploy:
        model.convert_to_deploy(fold_bn=fold_bn)
    return model.to(device)


def postprocess(
    pred_logits: torch.Tensor,
    pred_boxes: torch.Tensor,
    orig_sizes: torch.Tensor,
    num_top_queries: int = 300,
) -> list[dict[str, torch.Tensor]]:
    """Exact RTDETRPostProcessor: cxcywh->xyxy scaled by [orig_w, orig_h], top-300 over 300*80."""
    cx, cy, w, h = pred_boxes.unbind(-1)
    boxes_xyxy = torch.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dim=-1)
    boxes_xyxy = boxes_xyxy * orig_sizes.repeat(1, 2).unsqueeze(1).to(boxes_xyxy.device, boxes_xyxy.dtype)

    num_classes = pred_logits.shape[-1]
    scores_all = torch.sigmoid(pred_logits)
    scores, flat_idx = torch.topk(scores_all.flatten(1), num_top_queries, dim=-1)
    labels = flat_idx % num_classes
    box_idx = flat_idx // num_classes
    boxes = boxes_xyxy.gather(1, box_idx.unsqueeze(-1).expand(-1, -1, 4))

    results = []
    for lab, box, sco in zip(labels, boxes, scores):
        results.append({"labels": lab, "boxes": box, "scores": sco})
    return results
