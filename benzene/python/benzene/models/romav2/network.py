"""RoMa v2 as the port runs it: the modules of the checkouts (paths.SRC_DIR, Parskatt/RoMaV2 at commit 95c9968, and
paths.DINOV3_DIR, facebookresearch/dinov3 at its pinned hub revision adc2544) with the weights of paths.WEIGHTS
(romav2.0.1.pt, its DINOv3 ViT-L/16 in bf16), and the inference written out here step by step instead of
RoMaV2.forward: that one runs every part in its own autocast, and the recipes need each part's precision explicit and
its layers replaceable. One direction (A -> B) at one resolution: RoMaV2.forward without the high-resolution pass and
with bidirectional off, as its "base", "fast" and "turbo" settings run.

Steps (images [1, 3, H, W] in [0, 1], H and W multiples of 16):
  features  DINOv3 ViT-L/16 on each image, ImageNet-normalized: the patch embedding, cls and 4 storage tokens, blocks
            0 .. 17 (RoPE: coordinates normalized per axis, fp32), the outputs of blocks 11 and 17 through the final
            LayerNorm (eps 1e-5), their patch tokens -> f11, f17 [1, h, w, 1024] (h = H / 16, w = W / 16). Blocks 18 ..
            23 do not feed the outputs and are not run.
  matcher   the multi-view ViT-B (MatchTransformer vit_base) on [f11 | f17] of both images: projector 2048 -> 768,
            12 blocks - even ones over both images' tokens without RoPE, odd ones within each image with RoPE (its
            tables in bf16, as the module defines them) -, LayerNorm (eps 1e-6), output_projector 768 -> 1024 ->
            m_A, m_B (fp32); match_emb = softmax over B of cos(m_A, m_B) / 0.1, times the Fourier embedding
            [sin, cos](grid_B (scale omega)^T) of B's patch grid (1024); the DPT head (RoMa's: four projects, the
            first two on f11_A, the last two on f17_A + m_A + match_emb; its fusion, output_conv1, bilinear
            (align_corners) to H / 4, then output_conv2 in fp32) -> warp [1, H/4, W/4, 2] and the overlap logit.
  fine      VGG19-BN conv1_1 .. conv3_4 (BatchNorm folded) with ReLU on each ImageNet-normalized image: the maps before
            its pools, 64 channels at 1, 128 at 1/2, 256 at 1/4.
  refiners  at 1/4, 1/2, 1 (proj 192 / 48 / 12, hidden 512 / 128 / 32): the warp and confidence bilinearly to the
            scale; proj (Linear) of both fine maps; B's projected map sampled at the warp (bilinear, zeros outside);
            the displacement embedding (1x1 conv of (W / 512, H / 512) (warp - grid)); the local correlation of A's
            projected map with B's at the warp plus a (2r + 1)^2 window of one-pixel steps, divided by sqrt(proj)
            (r = 3, 1, none); concatenated [A, B at warp, displacement, correlation] through nine blocks (depthwise 5x5
            with BatchNorm folded, ReLU, pointwise 1x1); the warp head (2) and the confidence head (4) in fp32.
            warp += displacement / (4 (W, H)) at the scale; confidence += [overlap, Cholesky -> precision (p00, p10,
            p11)], the matcher's one channel padded with zeros.
Outputs: warp [1, H, W, 2] (positions in B, normalized to [-1, 1], pixel centres at -1 + (2 i + 1) / size) and
confidence [1, H, W, 4] (overlap logit, precision p00, p10, p11) at the input resolution.

Precision: Precision gives the autocast dtype of each part (None: fp32). RoMa's own precision, the "bf16" recipe, has
the DINOv3 weights in bf16 too (bf16_dinov3). Hooks for the recipes: Hooks.activation(name, x) sees and may replace the
tensor at quantization point `name`, Hooks.convolution(name, x, layer) may compute convolution `name` (None: the float
one); the names are those of conv_layers() and the points of the fine features and refiners (see Network).
"""

from __future__ import annotations

import contextlib
import sys
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from .paths import DINOV3_DIR, SRC_DIR, WEIGHTS

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
FEATURE_BLOCKS = (11, 17)  # RoMa v2's Descriptor layer_idx
DINOV3_BLOCKS = FEATURE_BLOCKS[-1] + 1  # the blocks run
DINOV3_PREFIX = 5  # cls + 4 storage tokens
PATCH = 16
ANCHOR = 512  # RoMaV2.Cfg anchor_width / anchor_height
REFINE_INIT = 4.0  # ConvRefiner.Cfg.refine_init
CHOLESKY_EPS = 1e-6
SCALES = (4, 2, 1)
CORRELATION_RADIUS = {4: 3, 2: 1, 1: None}
FINE_CHANNELS = {1: 64, 2: 128, 4: 256}


def autocast(dtype):
    """CUDA autocast to dtype (None: off)."""
    return torch.autocast("cuda", dtype=dtype or torch.float32, enabled=dtype is not None)


@dataclass(frozen=True)
class Precision:
    dinov3: torch.dtype | None = None
    matcher: torch.dtype | None = None  # the multi-view ViT-B
    dpt: torch.dtype | None = None  # the DPT head up to output_conv1 and the interpolation (output_conv2: fp32)
    fine: torch.dtype | None = None  # VGG19-BN
    refiners: torch.dtype | None = None  # the refiners' nine blocks (proj, sampling, correlation, heads: fp32)


BF16 = Precision(torch.bfloat16, torch.bfloat16, torch.bfloat16, torch.bfloat16, torch.bfloat16)  # RoMa's own


@dataclass
class Convolution:
    weight: torch.Tensor  # [N, K / groups, kh, kw] fp32
    bias: torch.Tensor  # [N] fp32
    groups: int = 1

    @property
    def padding(self) -> int:
        return self.weight.shape[-1] // 2

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(x, self.weight.to(x.dtype), self.bias.to(x.dtype), padding=self.padding, groups=self.groups)


def fold(conv: nn.Conv2d | nn.Linear, bn: nn.BatchNorm2d | None = None) -> Convolution:
    """A convolution (a Linear as a 1x1 one) with the eval BatchNorm after it folded in."""
    weight = conv.weight.detach().float()
    if weight.dim() == 2:
        weight = weight[:, :, None, None]
    bias = conv.bias.detach().float() if conv.bias is not None else torch.zeros(weight.shape[0], device=weight.device)
    if bn is not None:
        g = bn.weight.detach().float() / torch.sqrt(bn.running_var.float() + bn.eps)
        weight = weight * g[:, None, None, None]
        bias = (bias - bn.running_mean.float()) * g + bn.bias.detach().float()
    return Convolution(weight.contiguous(), bias.contiguous(), getattr(conv, "groups", 1))


@dataclass
class Hooks:
    activation: Callable[[str, torch.Tensor], torch.Tensor] | None = None
    convolution: Callable[[str, torch.Tensor, Convolution], torch.Tensor | None] | None = None


@contextlib.contextmanager
def _local_sources():
    """RoMaV2() with its DINOv3 from DINOV3_DIR and its weights from WEIGHTS instead of the network."""
    for path in (str(SRC_DIR / "src"), str(DINOV3_DIR)):
        if path not in sys.path:
            sys.path.insert(0, path)
    hub_load, from_url = torch.hub.load, torch.hub.load_state_dict_from_url

    def load(repo_or_dir, model, *args, **kwargs):
        assert repo_or_dir.startswith("facebookresearch/dinov3:"), repo_or_dir
        kwargs.pop("skip_validation", None)
        return hub_load(str(DINOV3_DIR), model, *args, source="local", **kwargs)

    def state_dict(url, *args, **kwargs):
        assert url.endswith("/" + WEIGHTS.name), url
        return torch.load(WEIGHTS, map_location=kwargs.get("map_location", "cpu"), weights_only=True)

    torch.hub.load, torch.hub.load_state_dict_from_url = load, state_dict
    try:
        yield
    finally:
        torch.hub.load, torch.hub.load_state_dict_from_url = hub_load, from_url


def grid(h: int, w: int, device) -> torch.Tensor:
    """get_normalized_grid: [1, h, w, 2] (x, y) pixel centres in [-1, 1]."""
    ys = torch.linspace(-1 + 1 / h, 1 - 1 / h, h, device=device)
    xs = torch.linspace(-1 + 1 / w, 1 - 1 / w, w, device=device)
    y, x = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack((x, y), dim=-1)[None]


def bhwc_interpolate(x: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    return F.interpolate(x.permute(0, 3, 1, 2), size=size, mode="bilinear", align_corners=False).permute(0, 2, 3, 1)


def bhwc_grid_sample(x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """x [1, h, w, C] sampled bilinearly (zeros outside, align_corners False) at positions [1, h', w', 2]."""
    return F.grid_sample(x.permute(0, 3, 1, 2), positions, mode="bilinear", padding_mode="zeros",
                         align_corners=False).permute(0, 2, 3, 1)


def correlation_window(radius: int, h: int, w: int, device) -> torch.Tensor:
    """local_correlation's window: [(2r + 1)^2, 2] offsets (x, y) in normalized units, rows (y) outer."""
    ys = torch.linspace(-2 * radius / h, 2 * radius / h, 2 * radius + 1, device=device)
    xs = torch.linspace(-2 * radius / w, 2 * radius / w, 2 * radius + 1, device=device)
    y, x = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack((x, y), dim=-1).reshape(-1, 2)


def local_correlation(f_A: torch.Tensor, f_B: torch.Tensor, warp: torch.Tensor, radius: int) -> torch.Tensor:
    """native_torch_local_correlation: [1, h, w, K] of f_A [1, h, w, C] and f_B sampled at warp + the window."""
    _, h, w, c = f_A.shape
    window = correlation_window(radius, h, w, f_A.device)
    positions = (warp[:, :, :, None] + window[None, None, None]).reshape(1, h, w * len(window), 2)
    sampled = bhwc_grid_sample(f_B, positions).reshape(1, h, w, len(window), c)
    return (f_A[:, :, :, None] / c**0.5 * sampled).sum(-1)


class Network:
    """The network on one device. Quantization points (Hooks.activation) and convolutions (Hooks.convolution):
      fine.<i>                  VGG convolution i (BatchNorm folded) and its ReLU output (the pools read the outputs of
                                1, 3, 7)
      ref<s>.proj               the refiner's proj (as a 1x1 convolution) on each fine map; point: its output
      ref<s>.input              point: the blocks' input [A, B at warp, displacement, correlation]
      ref<s>.disp               the displacement embedding (1x1)
      ref<s>.block<j>.dw / .pw  block j's depthwise 5x5 (BatchNorm folded) and pointwise 1x1; points .mid (after the
                                ReLU), .out (the pointwise output)
      ref<s>.head               the warp (2) and confidence (4) heads as one 1x1 convolution
    """

    def __init__(self, device: str = "cuda:0") -> None:
        torch.cuda.set_device(torch.device(device))
        with _local_sources():
            from romav2 import RoMaV2

            model = RoMaV2().eval()
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.dinov3 = model.f.float()  # the module of the dinov3 checkout (RoMaV2 keeps it in bf16)
        self.mv_vit = model.matcher.mv_vit
        self.omega = model.matcher.omega.float()
        self.scale = float(model.matcher.scale)
        self.temperature = float(model.matcher.temp)
        self.dpt = model.matcher.head
        self.mean = torch.tensor(IMAGENET_MEAN, device=self.device)[None, :, None, None]
        self.std = torch.tensor(IMAGENET_STD, device=self.device)[None, :, None, None]
        self.precision = Precision()
        self.hooks = Hooks()
        self.bf16_dinov3 = False
        self.convolutions: dict[str, Convolution] = {}
        self.fine_pooled: list[bool] = []
        modules = list(model.refiner_features.layers)
        for index, module in enumerate(modules):
            if isinstance(module, nn.Conv2d):
                assert isinstance(modules[index + 1], nn.BatchNorm2d) and isinstance(modules[index + 2], nn.ReLU)
                self.convolutions[f"fine.{len(self.fine_pooled)}"] = fold(module, modules[index + 1])
                self.fine_pooled.append(index + 3 < len(modules) and isinstance(modules[index + 3], nn.MaxPool2d))
        self.refiner_blocks = {}
        for scale in SCALES:
            refiner = model.refiners[str(scale)]
            p = f"ref{scale}"
            self.convolutions[f"{p}.proj"] = fold(refiner.proj)
            self.convolutions[f"{p}.disp"] = fold(refiner.disp_emb)
            blocks = [refiner.block1, *refiner.hidden_blocks]
            for j, block in enumerate(blocks):
                self.convolutions[f"{p}.block{j}.dw"] = fold(block.conv_depthwise, block.norm)
                self.convolutions[f"{p}.block{j}.pw"] = fold(block.conv_pointwise)
            warp, confidence = fold(refiner.warp_head), fold(refiner.confidence_head)
            self.convolutions[f"{p}.head"] = Convolution(torch.cat([warp.weight, confidence.weight]),
                                                         torch.cat([warp.bias, confidence.bias]))
            self.refiner_blocks[scale] = len(blocks)

    def set_bf16_dinov3(self, on: bool) -> None:
        """The DINOv3 weights in bf16 (RoMa's own) or fp32."""
        self.dinov3.to(torch.bfloat16 if on else torch.float32)
        self.bf16_dinov3 = on

    def act(self, name: str, x: torch.Tensor) -> torch.Tensor:
        return self.hooks.activation(name, x) if self.hooks.activation is not None else x

    def conv(self, name: str, x: torch.Tensor) -> torch.Tensor:
        layer = self.convolutions[name]
        if self.hooks.convolution is not None:
            y = self.hooks.convolution(name, x, layer)
            if y is not None:
                return y
        return layer(x)

    # ---- features
    def features(self, image: torch.Tensor) -> list[torch.Tensor]:
        """DINOv3 f11, f17 [1, h, w, 1024] fp32."""
        dinov3 = self.dinov3
        x = (image - self.mean) / self.std
        if self.bf16_dinov3:
            x = x.to(torch.bfloat16)
        outputs = []
        with autocast(self.precision.dinov3):
            x, (h, w) = dinov3.prepare_tokens_with_masks(x)
            rope = dinov3.rope_embed(H=h, W=w)
            for index in range(DINOV3_BLOCKS):
                x = dinov3.blocks[index](x, rope)
                if index in FEATURE_BLOCKS:
                    outputs.append(dinov3.norm(x)[:, DINOV3_PREFIX:])
        return [o.float().reshape(1, h, w, -1) for o in outputs]

    # ---- matcher
    def fourier_embedding(self, h: int, w: int) -> torch.Tensor:
        x = F.linear(grid(h, w, self.device).reshape(1, h * w, 2), self.scale * self.omega)
        return torch.cat((x.sin(), x.cos()), dim=-1).reshape(1, h, w, -1)

    def multiview(self, f_A: torch.Tensor, f_B: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The multi-view ViT-B on [f11 | f17] of both images -> m_A, m_B [1, h, w, 1024] fp32."""
        _, h, w, _ = f_A.shape
        with autocast(self.precision.matcher):
            m = self.mv_vit(torch.stack((f_A, f_B), dim=1))["x_norm_patchtokens"]
        m = m.float().reshape(1, 2, h, w, -1)
        return m[:, 0], m[:, 1]

    def match_embedding(self, m_A: torch.Tensor, m_B: torch.Tensor) -> torch.Tensor:
        """softmax over B of cos(m_A, m_B) / temperature, times B's Fourier embedding: [1, h, w, 1024] fp32."""
        _, h, w, d = m_A.shape
        a = m_A / m_A.norm(dim=-1, keepdim=True)
        b = m_B / m_B.norm(dim=-1, keepdim=True)
        logits = torch.einsum("bxyd,buvd->bxyuv", a, b).reshape(1, h * w, h * w) / self.temperature
        attention = torch.softmax(logits, dim=2)
        return (attention @ self.fourier_embedding(h, w).reshape(1, h * w, -1)).reshape(1, h, w, -1)

    def dpt_head(self, tokens: list[torch.Tensor], image_size: tuple[int, int]) -> torch.Tensor:
        """RoMa's DPTHead._forward_impl on [t0, t0, t1, t1] -> [1, H/4, W/4, 3] fp32."""
        head = self.dpt
        _, h, w, d = tokens[0].shape
        H, W = image_size
        with autocast(self.precision.dpt):
            maps = []
            for index, x in enumerate((tokens[0], tokens[0], tokens[1], tokens[1])):
                x = head.norm(x.reshape(1, h * w, d))
                x = x.permute(0, 2, 1).reshape(1, d, h, w)
                maps.append(head.resize_layers[index](head.projects[index](x)))
            out = head.scratch_forward(maps)
            out = F.interpolate(out, size=(H // 4, W // 4), mode="bilinear", align_corners=True)
        out = head.scratch.output_conv2(out.float())
        return out.permute(0, 2, 3, 1)

    def matcher(self, f_A: list[torch.Tensor], f_B: list[torch.Tensor], image_size: tuple[int, int]):
        """warp [1, H/4, W/4, 2], overlap logit [1, H/4, W/4, 1] and the intermediate tensors."""
        m_A, m_B = self.multiview(torch.cat(f_A, dim=-1), torch.cat(f_B, dim=-1))
        match_emb = self.match_embedding(m_A, m_B)
        out = self.dpt_head([f_A[0], f_A[-1] + m_A + match_emb], image_size)
        return out[..., :2], out[..., 2:], {"m_A": m_A, "m_B": m_B, "match_emb": match_emb}

    # ---- fine features
    def fine_features(self, image: torch.Tensor) -> dict[int, torch.Tensor]:
        """VGG19-BN's maps before its pools: {1: [1, 64, H, W], 2: [1, 128, H/2, W/2], 4: [1, 256, H/4, W/4]}."""
        x = (image - self.mean) / self.std
        maps, scale = {}, 1
        with autocast(self.precision.fine):
            for index, pooled in enumerate(self.fine_pooled):
                x = self.act(f"fine.{index}", F.relu(self.conv(f"fine.{index}", x)))
                if pooled:
                    maps[scale] = x.float()
                    scale *= 2
                    if scale > SCALES[0]:
                        break
                    x = F.max_pool2d(x, 2, 2)
        return maps

    # ---- refiners
    def refine(self, scale: int, fine_A: torch.Tensor, fine_B: torch.Tensor, warp: torch.Tensor,
               confidence: torch.Tensor, image_size: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor]:
        """ConvRefiner.forward at `scale` on the fine maps [1, C, h, w] with warp [1, h, w, 2] and confidence
        [1, h, w, 1 or 4] -> the refined warp and confidence [1, h, w, 4]."""
        p = f"ref{scale}"
        _, _, h, w = fine_A.shape
        H, W = image_size
        proj_A = self.act(f"{p}.proj", self.conv(f"{p}.proj", fine_A)).permute(0, 2, 3, 1)
        proj_B = self.act(f"{p}.proj", self.conv(f"{p}.proj", fine_B)).permute(0, 2, 3, 1)
        sampled = bhwc_grid_sample(proj_B, warp)
        scale_factor = torch.tensor((W / ANCHOR, H / ANCHOR), device=self.device)
        displacement = (scale_factor * (warp - grid(h, w, self.device))).permute(0, 3, 1, 2)
        parts = [proj_A.permute(0, 3, 1, 2), sampled.permute(0, 3, 1, 2), self.conv(f"{p}.disp", displacement)]
        radius = CORRELATION_RADIUS[scale]
        if radius is not None:
            parts.append(local_correlation(proj_A, proj_B, warp, radius).permute(0, 3, 1, 2))
        x = self.act(f"{p}.input", torch.cat(parts, dim=1))
        with autocast(self.precision.refiners):
            for j in range(self.refiner_blocks[scale]):
                x = self.act(f"{p}.block{j}.mid", F.relu(self.conv(f"{p}.block{j}.dw", x)))
                x = self.act(f"{p}.block{j}.out", self.conv(f"{p}.block{j}.pw", x))
        out = self.conv(f"{p}.head", x.float()).permute(0, 2, 3, 1)
        displacement, delta = out[..., :2], out[..., 2:]
        warp = warp + displacement / (REFINE_INIT * torch.tensor((w, h), device=self.device))
        l00 = F.softplus(delta[..., 1]) + CHOLESKY_EPS
        l10 = delta[..., 2]
        l11 = F.softplus(delta[..., 3]) + CHOLESKY_EPS
        delta = torch.stack([delta[..., 0], l00 * l00, l00 * l10, l10 * l10 + l11 * l11], dim=-1)
        if confidence.shape[-1] != delta.shape[-1]:
            confidence = F.pad(confidence, (0, delta.shape[-1] - confidence.shape[-1]))
        return warp, confidence + delta

    @torch.inference_mode()
    def __call__(self, image_A: torch.Tensor, image_B: torch.Tensor, keep: bool = False) -> dict:
        """warp [1, H, W, 2] and confidence [1, H, W, 4] of A -> B (images [1, 3, H, W] in [0, 1]); keep: also the
        intermediate tensors."""
        image_size = tuple(image_A.shape[-2:])
        f_A, f_B = self.features(image_A), self.features(image_B)
        warp, confidence, inner = self.matcher(f_A, f_B, image_size)
        fine_A, fine_B = self.fine_features(image_A), self.fine_features(image_B)
        out = {"matcher_warp": warp, "matcher_confidence": confidence} if keep else {}
        H, W = image_size
        for scale in SCALES:
            size = (H // scale, W // scale)
            warp, confidence = bhwc_interpolate(warp, size), bhwc_interpolate(confidence, size)
            warp, confidence = self.refine(scale, fine_A[scale], fine_B[scale], warp, confidence, image_size)
            if keep:
                out[f"warp{scale}"], out[f"confidence{scale}"] = warp, confidence
        if keep:
            out.update({"f11_A": f_A[0], "f17_A": f_A[1], "f11_B": f_B[0], "f17_B": f_B[1], **inner})
        return {"warp": warp, "confidence": confidence, **out}


def load_network(device: str = "cuda:0") -> Network:
    return Network(device)


def overlap_and_precision(confidence: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """RoMa's _map_confidence (no threshold): the overlap probability [.., h, w] and the precision matrices
    [.., h, w, 2, 2]."""
    p = confidence[..., 1:4]
    precision = torch.stack([torch.stack([p[..., 0], p[..., 1]], -1), torch.stack([p[..., 1], p[..., 2]], -1)], -2)
    return confidence[..., 0].sigmoid(), precision

