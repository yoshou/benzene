"""Shared CSPNeXt backbone and building blocks for RTMDet and RTMPose.

Matches OpenMMLab MMDetection's CSPNeXt (arch='P5', channel_attention=True,
SiLU activations, 5x5 depthwise separable CSPNeXtBlock, SPPBottleneck(5, 9, 13))
with zero external OpenMMLab runtime dependencies.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
import torch.nn as nn

# ImageNet RGB normalization (used directly by RTMPose; RTMDet folds BGR->RGB into stem.0)
IMAGENET_RGB_MEAN = (123.675, 116.28, 103.53)
IMAGENET_RGB_STD = (58.395, 57.12, 57.375)


@dataclass(frozen=True)
class Precision:
    dtype: torch.dtype
    name: str


FP32 = Precision(torch.float32, "fp32")
FP16 = Precision(torch.float16, "fp16")


class ConvBNAct(nn.Module):
    """Conv2d + BatchNorm2d + optional SiLU matching OpenMMLab ConvModule."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        groups: int = 1,
        act: bool = True,
        norm_eps: float = 1e-5,
    ):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            groups=groups,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_channels, eps=norm_eps)
        self.activate = nn.SiLU(inplace=True) if act else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activate(self.bn(self.conv(x)))


class DepthwiseSeparableConv(nn.Module):
    """Depthwise kxk ConvBNAct + Pointwise 1x1 ConvBNAct."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 5,
        stride: int = 1,
        padding: int = 2,
        norm_eps: float = 1e-5,
    ):
        super().__init__()
        self.depthwise_conv = ConvBNAct(
            in_channels,
            in_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            groups=in_channels,
            norm_eps=norm_eps,
        )
        self.pointwise_conv = ConvBNAct(
            in_channels,
            out_channels,
            1,
            stride=1,
            padding=0,
            norm_eps=norm_eps,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pointwise_conv(self.depthwise_conv(x))


class CSPNeXtBlock(nn.Module):
    """3x3 ConvBNAct + 5x5 DepthwiseSeparableConv + optional identity residual."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        expansion: float = 1.0,
        add_identity: bool = True,
        kernel_size: int = 5,
        norm_eps: float = 1e-5,
    ):
        super().__init__()
        hidden = int(out_channels * expansion)
        self.conv1 = ConvBNAct(in_channels, hidden, 3, stride=1, padding=1, norm_eps=norm_eps)
        self.conv2 = DepthwiseSeparableConv(
            hidden, out_channels, kernel_size=kernel_size, stride=1, padding=kernel_size // 2, norm_eps=norm_eps
        )
        self.add_identity = add_identity and in_channels == out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv2(self.conv1(x))
        return out + x if self.add_identity else out


class ChannelAttention(nn.Module):
    """GlobalAvgPool -> 1x1 Conv2d -> Hardsigmoid channel reweighting."""

    def __init__(self, channels: int):
        super().__init__()
        self.global_avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Conv2d(channels, channels, 1, stride=1, padding=0, bias=True)
        self.act = nn.Hardsigmoid(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.global_avgpool(x.float()).to(x.dtype)
        out = self.act(self.fc(out))
        return x * out


class CSPLayer(nn.Module):
    """Cross Stage Partial layer with CSPNeXtBlocks and optional ChannelAttention."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        expand_ratio: float = 0.5,
        num_blocks: int = 1,
        add_identity: bool = True,
        channel_attention: bool = False,
        norm_eps: float = 1e-5,
    ):
        super().__init__()
        mid = int(out_channels * expand_ratio)
        self.has_attention = channel_attention
        self.main_conv = ConvBNAct(in_channels, mid, 1, norm_eps=norm_eps)
        self.short_conv = ConvBNAct(in_channels, mid, 1, norm_eps=norm_eps)
        self.final_conv = ConvBNAct(2 * mid, out_channels, 1, norm_eps=norm_eps)
        self.blocks = nn.Sequential(
            *[CSPNeXtBlock(mid, mid, 1.0, add_identity=add_identity, norm_eps=norm_eps) for _ in range(num_blocks)]
        )
        if channel_attention:
            self.attention = ChannelAttention(2 * mid)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_short = self.short_conv(x)
        x_main = self.blocks(self.main_conv(x))
        x_cat = torch.cat((x_main, x_short), dim=1)
        if self.has_attention:
            x_cat = self.attention(x_cat)
        return self.final_conv(x_cat)


class SPPBottleneck(nn.Module):
    """Spatial Pyramid Pooling bottleneck (kernel_sizes=(5, 9, 13))."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_sizes: tuple[int, ...] = (5, 9, 13),
        norm_eps: float = 1e-5,
    ):
        super().__init__()
        mid = in_channels // 2
        self.conv1 = ConvBNAct(in_channels, mid, 1, norm_eps=norm_eps)
        self.poolings = nn.ModuleList([nn.MaxPool2d(kernel_size=ks, stride=1, padding=ks // 2) for ks in kernel_sizes])
        self.conv2 = ConvBNAct(mid * (len(kernel_sizes) + 1), out_channels, 1, norm_eps=norm_eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        xf = x.float()
        pooled = [xf] + [p(xf) for p in self.poolings]
        return self.conv2(torch.cat(pooled, dim=1).to(x.dtype))


class CSPNeXt(nn.Module):
    """CSPNeXt P5 backbone shared by RTMDet-m (0.67/0.75) and RTMPose-l (1.0/1.0)."""

    ARCH_P5 = (
        (64, 128, 3, True, False),
        (128, 256, 6, True, False),
        (256, 512, 6, True, False),
        (512, 1024, 3, False, True),
    )

    def __init__(
        self,
        deepen_factor: float = 1.0,
        widen_factor: float = 1.0,
        out_indices: tuple[int, ...] = (2, 3, 4),
        expand_ratio: float = 0.5,
        channel_attention: bool = True,
        norm_eps: float = 1e-5,
    ):
        super().__init__()
        self.deepen_factor = deepen_factor
        self.widen_factor = widen_factor
        self.out_indices = tuple(out_indices)
        c0 = int(self.ARCH_P5[0][0] * widen_factor)
        c0_half = int(self.ARCH_P5[0][0] * widen_factor // 2)
        self.stem = nn.Sequential(
            ConvBNAct(3, c0_half, 3, stride=2, padding=1, norm_eps=norm_eps),
            ConvBNAct(c0_half, c0_half, 3, stride=1, padding=1, norm_eps=norm_eps),
            ConvBNAct(c0_half, c0, 3, stride=1, padding=1, norm_eps=norm_eps),
        )
        self.layer_names = ["stem"]
        for i, (in_c, out_c, n_blk, add_id, use_spp) in enumerate(self.ARCH_P5):
            ic = int(in_c * widen_factor)
            oc = int(out_c * widen_factor)
            nb = max(round(n_blk * deepen_factor), 1)
            mods: list[nn.Module] = [ConvBNAct(ic, oc, 3, stride=2, padding=1, norm_eps=norm_eps)]
            if use_spp:
                mods.append(SPPBottleneck(oc, oc, kernel_sizes=(5, 9, 13), norm_eps=norm_eps))
            mods.append(
                CSPLayer(
                    oc,
                    oc,
                    expand_ratio=expand_ratio,
                    num_blocks=nb,
                    add_identity=add_id,
                    channel_attention=channel_attention,
                    norm_eps=norm_eps,
                )
            )
            name = f"stage{i + 1}"
            self.add_module(name, nn.Sequential(*mods))
            self.layer_names.append(name)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        outs: list[torch.Tensor] = []
        for idx, name in enumerate(self.layer_names):
            x = getattr(self, name)(x)
            if idx in self.out_indices:
                outs.append(x)
        return tuple(outs)


@torch.no_grad()
def fold_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Conv2d:
    """Fold BatchNorm2d into Conv2d in float64 for minimal rounding error."""
    w = conv.weight.detach().double()
    b = torch.zeros(conv.out_channels, dtype=torch.float64, device=w.device) if conv.bias is None else conv.bias.detach().double()
    gamma = bn.weight.detach().double()
    beta = bn.bias.detach().double()
    mean = bn.running_mean.detach().double()
    var = bn.running_var.detach().double()
    scale = gamma / torch.sqrt(var + bn.eps)
    w_f = w * scale.reshape(-1, 1, 1, 1)
    b_f = (b - mean) * scale + beta
    fused = nn.Conv2d(
        conv.in_channels,
        conv.out_channels,
        conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=True,
    ).to(device=conv.weight.device, dtype=conv.weight.dtype)
    fused.weight.copy_(w_f.to(conv.weight.dtype))
    fused.bias.copy_(b_f.to(conv.weight.dtype))
    return fused


@torch.no_grad()
def fold_all_bn(module: nn.Module) -> nn.Module:
    """In-place fold every ConvBNAct's BatchNorm2d into its Conv2d."""
    for mod in module.modules():
        if isinstance(mod, ConvBNAct) and isinstance(mod.bn, nn.BatchNorm2d):
            mod.conv = fold_conv_bn(mod.conv, mod.bn)
            mod.bn = nn.Identity()
    return module


@torch.no_grad()
def swap_stem_bgr_to_rgb(stem0_conv: nn.Conv2d) -> None:
    """Reorder stem.0 input channels [2, 1, 0] so a BGR-trained checkpoint takes RGB."""
    w = copy.deepcopy(stem0_conv.weight.detach())
    stem0_conv.weight.copy_(w[:, [2, 1, 0], :, :])
