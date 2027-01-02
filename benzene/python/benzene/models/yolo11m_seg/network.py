"""Standalone YOLO11-m-seg (640x640, COCO 80-class) PyTorch model, preprocessing, and decoding."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import pickle

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

from .paths import WEIGHTS

INPUT_SIZE = 640
PROTO_SIZE = 160
STRIDES = (8, 16, 32)
LEVEL_SIZES = ((80, 80), (40, 40), (20, 20))
NUM_ANCHORS = 80 * 80 + 40 * 40 + 20 * 20  # 8400
NUM_CLASSES = 80
NUM_MASKS = 32
REG_MAX = 16
LETTERBOX_PAD = 114


@dataclass(frozen=True)
class Precision:
    name: str
    dtype: torch.dtype


FP32 = Precision("fp32", torch.float32)
FP16 = Precision("fp16", torch.float16)


class ConvBNAct(nn.Module):
    """Conv2d + BatchNorm2d + SiLU (or Identity) matching Ultralytics Conv."""

    def __init__(
        self,
        c1: int,
        c2: int,
        k: int = 1,
        s: int = 1,
        p: int | None = None,
        g: int = 1,
        act: bool = True,
        norm_eps: float = 1e-3,
    ):
        super().__init__()
        pad = k // 2 if p is None else p
        self.conv = nn.Conv2d(c1, c2, k, s, pad, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c2, eps=norm_eps, momentum=0.03)
        self.act: nn.Module = nn.SiLU(inplace=True) if act else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class Bottleneck(nn.Module):
    """Standard residual bottleneck with two 3x3 ConvBNAct layers."""

    def __init__(self, c1: int, c2: int, shortcut: bool = True, k: tuple[int, int] = (3, 3)):
        super().__init__()
        self.cv1 = ConvBNAct(c1, c2, k[0], 1)
        self.cv2 = ConvBNAct(c2, c2, k[1], 1)
        self.add = shortcut and c1 == c2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.cv2(self.cv1(x))
        return x + y if self.add else y


class C3k(nn.Module):
    """CSP Bottleneck with 3 convolutions and 2 nested Bottlenecks (YOLO11)."""

    def __init__(self, c1: int, c2: int, n: int = 2, shortcut: bool = True, e: float = 0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = ConvBNAct(c1, c_, 1, 1)
        self.cv2 = ConvBNAct(c1, c_, 1, 1)
        self.cv3 = ConvBNAct(2 * c_, c2, 1, 1)
        self.m = nn.Sequential(*(Bottleneck(c_, c_, shortcut=shortcut, k=(3, 3)) for _ in range(n)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), dim=1))


class C3k2(nn.Module):
    """YOLO11 C3k2 block (for scale='m', every C3k2 contains one C3k module)."""

    def __init__(self, c1: int, c2: int, n: int = 1, e: float = 0.5):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = ConvBNAct(c1, 2 * self.c, 1, 1)
        self.cv2 = ConvBNAct((2 + n) * self.c, c2, 1, 1)
        self.m = nn.ModuleList(C3k(self.c, self.c, n=2, shortcut=True) for _ in range(n))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = list(self.cv1(x).chunk(2, dim=1))
        for m in self.m:
            y.append(m(y[-1]))
        return self.cv2(torch.cat(y, dim=1))


class SPPF(nn.Module):
    """Spatial Pyramid Pooling - Fast (3 sequential 5x5 max pools)."""

    def __init__(self, c1: int, c2: int, k: int = 5):
        super().__init__()
        c_ = c1 // 2
        self.cv1 = ConvBNAct(c1, c_, 1, 1)
        self.cv2 = ConvBNAct(c_ * 4, c2, 1, 1)
        self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y0 = self.cv1(x)
        y1 = self.m(y0)
        y2 = self.m(y1)
        y3 = self.m(y2)
        return self.cv2(torch.cat((y0, y1, y2, y3), dim=1))


class Attention(nn.Module):
    """YOLO11 Multi-Head Self-Attention with 3x3 depthwise positional encoding."""

    def __init__(self, dim: int, num_heads: int = 4, attn_ratio: float = 0.5):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.key_dim = int(self.head_dim * attn_ratio)
        self.scale = self.key_dim**-0.5
        nh_kd = self.key_dim * num_heads
        h = dim + nh_kd * 2
        self.qkv = ConvBNAct(dim, h, 1, act=False)
        self.proj = ConvBNAct(dim, dim, 1, act=False)
        self.pe = ConvBNAct(dim, dim, 3, 1, g=dim, act=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        n = h * w
        qkv = self.qkv(x)
        q, k, v = qkv.view(b, self.num_heads, self.key_dim * 2 + self.head_dim, n).split(
            [self.key_dim, self.key_dim, self.head_dim], dim=2
        )
        attn = (q.transpose(-2, -1) @ k) * self.scale
        attn = attn.softmax(dim=-1)
        out = (v @ attn.transpose(-2, -1)).view(b, c, h, w) + self.pe(v.reshape(b, c, h, w))
        return self.proj(out)


class PSABlock(nn.Module):
    """Position-Sensitive Attention block: Attention + FFN with residual connections."""

    def __init__(self, c: int, attn_ratio: float = 0.5, num_heads: int = 4, shortcut: bool = True):
        super().__init__()
        self.attn = Attention(c, num_heads=num_heads, attn_ratio=attn_ratio)
        self.ffn = nn.Sequential(ConvBNAct(c, c * 2, 1), ConvBNAct(c * 2, c, 1, act=False))
        self.add = shortcut

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(x) if self.add else self.attn(x)
        x = x + self.ffn(x) if self.add else self.ffn(x)
        return x


class C2PSA(nn.Module):
    """CSP block with Position-Sensitive Attention."""

    def __init__(self, c1: int, c2: int, n: int = 1, e: float = 0.5):
        super().__init__()
        assert c1 == c2
        self.c = int(c1 * e)
        self.cv1 = ConvBNAct(c1, 2 * self.c, 1, 1)
        self.cv2 = ConvBNAct(2 * self.c, c1, 1, 1)
        self.m = nn.Sequential(*(PSABlock(self.c, attn_ratio=0.5, num_heads=self.c // 64) for _ in range(n)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.cv1(x).split((self.c, self.c), dim=1)
        b = self.m(b)
        return self.cv2(torch.cat((a, b), dim=1))


class DFL(nn.Module):
    """Distribution Focal Loss expectation projection over 16 bins."""

    def __init__(self, c1: int = REG_MAX):
        super().__init__()
        self.c1 = c1
        self.conv = nn.Conv2d(c1, 1, 1, bias=False)
        with torch.no_grad():
            self.conv.weight.copy_(torch.arange(c1, dtype=torch.float32).view(1, c1, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, a = x.shape
        return self.conv(x.view(b, 4, self.c1, a).transpose(2, 1).softmax(dim=1)).view(b, 4, a)


class Proto(nn.Module):
    """YOLO11-seg mask prototype generator: 80x80x256 -> 160x160x32."""

    def __init__(self, c1: int = 256, c_: int = 256, c2: int = NUM_MASKS):
        super().__init__()
        self.cv1 = ConvBNAct(c1, c_, 3, 1)
        self.upsample = nn.ConvTranspose2d(c_, c_, kernel_size=2, stride=2, padding=0, bias=True)
        self.cv2 = ConvBNAct(c_, c_, 3, 1)
        self.cv3 = ConvBNAct(c_, c2, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.cv3(self.cv2(self.upsample(self.cv1(x))))


class SegmentHead(nn.Module):
    """YOLO11-m-seg decoupled detection + mask coefficient + prototype head."""

    def __init__(
        self,
        nc: int = NUM_CLASSES,
        nm: int = NUM_MASKS,
        npr: int = 256,
        ch: tuple[int, int, int] = (256, 512, 512),
    ):
        super().__init__()
        self.nc = nc
        self.nm = nm
        self.npr = npr
        self.reg_max = REG_MAX
        c2 = max(16, ch[0] // 4, self.reg_max * 4)  # 64
        c3 = max(ch[0], min(self.nc, 100))  # 256
        c4 = max(ch[0] // 4, self.nm)  # 64

        self.cv2 = nn.ModuleList(
            nn.Sequential(ConvBNAct(x, c2, 3), ConvBNAct(c2, c2, 3), nn.Conv2d(c2, 4 * self.reg_max, 1)) for x in ch
        )
        self.cv3 = nn.ModuleList(
            nn.Sequential(
                nn.Sequential(ConvBNAct(x, x, 3, g=x), ConvBNAct(x, c3, 1)),
                nn.Sequential(ConvBNAct(c3, c3, 3, g=c3), ConvBNAct(c3, c3, 1)),
                nn.Conv2d(c3, self.nc, 1),
            )
            for x in ch
        )
        self.dfl = DFL(self.reg_max)
        self.proto = Proto(ch[0], self.npr, self.nm)
        self.cv4 = nn.ModuleList(
            nn.Sequential(ConvBNAct(x, c4, 3), ConvBNAct(c4, c4, 3), nn.Conv2d(c4, self.nm, 1)) for x in ch
        )

    def forward(self, feats: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> dict[str, torch.Tensor]:
        b = feats[0].shape[0]
        protos = self.proto(feats[0]).float()

        reg_list: list[torch.Tensor] = []
        cls_list: list[torch.Tensor] = []
        mc_list: list[torch.Tensor] = []
        for idx, (x, stride) in enumerate(zip(feats, STRIDES)):
            box_raw = self.cv2[idx](x).float().reshape(b, 4 * self.reg_max, -1)
            dist = self.dfl(box_raw) * float(stride)  # [B, 4, HW] ltrb in 640px units
            cls_lg = self.cv3[idx](x).float().reshape(b, self.nc, -1)
            mc = self.cv4[idx](x).float().reshape(b, self.nm, -1)
            reg_list.append(dist.transpose(1, 2))
            cls_list.append(cls_lg.transpose(1, 2))
            mc_list.append(mc.transpose(1, 2))

        return {
            "reg_dists": torch.cat(reg_list, dim=1),  # [B, 8400, 4]
            "cls_logits": torch.cat(cls_list, dim=1),  # [B, 8400, 80]
            "mask_coeffs": torch.cat(mc_list, dim=1),  # [B, 8400, 32]
            "protos": protos,  # [B, 32, 160, 160]
        }


class YOLO11mSeg(nn.Module):
    """YOLO11-m-seg taking RGB uint8-range float [B, 3, 640, 640] in [0, 255]."""

    def __init__(self):
        super().__init__()
        self.model = nn.ModuleList(
            [
                ConvBNAct(3, 64, 3, 2),  # 0: 320x320x64
                ConvBNAct(64, 128, 3, 2),  # 1: 160x160x128
                C3k2(128, 256, n=1, e=0.25),  # 2: 160x160x256
                ConvBNAct(256, 256, 3, 2),  # 3: 80x80x256
                C3k2(256, 512, n=1, e=0.25),  # 4: 80x80x512  (P3)
                ConvBNAct(512, 512, 3, 2),  # 5: 40x40x512
                C3k2(512, 512, n=1, e=0.5),  # 6: 40x40x512  (P4)
                ConvBNAct(512, 512, 3, 2),  # 7: 20x20x512
                C3k2(512, 512, n=1, e=0.5),  # 8: 20x20x512
                SPPF(512, 512, k=5),  # 9: 20x20x512
                C2PSA(512, 512, n=1, e=0.5),  # 10: 20x20x512 (P5)
                nn.Upsample(scale_factor=2.0, mode="nearest"),  # 11: 40x40x512
                nn.Identity(),  # 12: Concat([11, 6]) -> 40x40x1024
                C3k2(1024, 512, n=1, e=0.5),  # 13: 40x40x512 (N4)
                nn.Upsample(scale_factor=2.0, mode="nearest"),  # 14: 80x80x512
                nn.Identity(),  # 15: Concat([14, 4]) -> 80x80x1024
                C3k2(1024, 256, n=1, e=0.5),  # 16: 80x80x256 (F3)
                ConvBNAct(256, 256, 3, 2),  # 17: 40x40x256
                nn.Identity(),  # 18: Concat([17, 13]) -> 40x40x768
                C3k2(768, 512, n=1, e=0.5),  # 19: 40x40x512 (F4)
                ConvBNAct(512, 512, 3, 2),  # 20: 20x20x512
                nn.Identity(),  # 21: Concat([20, 10]) -> 20x20x1024
                C3k2(1024, 512, n=1, e=0.5),  # 22: 20x20x512 (F5)
                SegmentHead(nc=NUM_CLASSES, nm=NUM_MASKS, npr=256, ch=(256, 512, 512)),  # 23
            ]
        )

    def forward(self, rgb_u8_float: torch.Tensor) -> dict[str, torch.Tensor]:
        m = self.model
        x = (rgb_u8_float.float() / 255.0).to(m[0].conv.weight.dtype)
        x = m[0](x)
        x = m[1](x)
        x = m[2](x)
        x = m[3](x)
        p3 = m[4](x)
        x = m[5](p3)
        p4 = m[6](x)
        x = m[7](p4)
        x = m[8](x)
        x = m[9](x)
        p5 = m[10](x)

        x = m[11](p5)
        x = torch.cat((x, p4), dim=1)
        n4 = m[13](x)

        x = m[14](n4)
        x = torch.cat((x, p3), dim=1)
        f3 = m[16](x)

        x = m[17](f3)
        x = torch.cat((x, n4), dim=1)
        f4 = m[19](x)

        x = m[20](f4)
        x = torch.cat((x, p5), dim=1)
        f5 = m[22](x)

        return m[23]((f3, f4, f5))


def _extract_ultralytics_state_dict(weights_path: Path) -> dict[str, torch.Tensor]:
    """Load tensors from an Ultralytics .pt checkpoint without importing ultralytics."""

    class _DummyMeta(type):
        def __getattr__(cls, name: str):
            return _DummyObj()

    class _DummyObj(metaclass=_DummyMeta):
        def __init__(self, *args, **kwargs):
            pass

        def __setstate__(self, state):
            if isinstance(state, dict):
                self.__dict__.update(state)

        def __getattr__(self, name: str):
            return _DummyObj()

    class _DummyUnpickler(pickle.Unpickler):
        def find_class(self, module: str, name: str):
            if module.startswith("ultralytics") or module.startswith("dill"):
                return type(f"{module}.{name}", (_DummyObj,), {})
            return super().find_class(module, name)

    class _DummyPickle:
        Unpickler = _DummyUnpickler
        load = staticmethod(lambda f, **kw: _DummyUnpickler(f).load())

    ckpt = torch.load(weights_path, map_location="cpu", pickle_module=_DummyPickle, weights_only=False)
    root = ckpt.get("ema") or ckpt["model"]

    sd: dict[str, torch.Tensor] = {}

    def walk(obj, prefix: str = "") -> None:
        d = getattr(obj, "__dict__", {})
        for k, v in d.get("_parameters", {}).items():
            if v is not None:
                key = f"{prefix}.{k}" if prefix else k
                sd[key] = v.detach().clone()
        for k, v in d.get("_buffers", {}).items():
            if v is not None and k != "num_batches_tracked":
                key = f"{prefix}.{k}" if prefix else k
                sd[key] = v.detach().clone()
        for k, v in d.get("_modules", {}).items():
            if v is not None:
                walk(v, f"{prefix}.{k}" if prefix else k)

    walk(root)
    return sd


@torch.no_grad()
def fold_all_bn(module: nn.Module) -> None:
    """Fold every BatchNorm2d inside ConvBNAct into its preceding Conv2d in float64."""
    for mod in module.modules():
        if isinstance(mod, ConvBNAct) and isinstance(mod.bn, nn.BatchNorm2d):
            conv = mod.conv
            bn = mod.bn
            w = conv.weight.detach().double()
            mean = bn.running_mean.detach().double()
            var = bn.running_var.detach().double()
            gamma = bn.weight.detach().double()
            beta = bn.bias.detach().double()
            scale = gamma / torch.sqrt(var + bn.eps)
            w_fold = w * scale.view(-1, 1, 1, 1)
            b_fold = beta - mean * scale
            if conv.bias is not None:
                b_fold = b_fold + conv.bias.detach().double() * scale
            new_conv = nn.Conv2d(
                conv.in_channels,
                conv.out_channels,
                conv.kernel_size,
                stride=conv.stride,
                padding=conv.padding,
                dilation=conv.dilation,
                groups=conv.groups,
                bias=True,
            )
            new_conv.weight.copy_(w_fold.to(conv.weight.dtype))
            new_conv.bias.copy_(b_fold.to(conv.weight.dtype))
            mod.conv = new_conv
            mod.bn = nn.Identity()


def load_yolo11m_seg(
    weights_path: Path = WEIGHTS,
    device: str = "cuda:0",
    precision: Precision = FP32,
    fold_bn: bool = True,
) -> YOLO11mSeg:
    sd = _extract_ultralytics_state_dict(weights_path)
    model = YOLO11mSeg()
    missing, unexpected = model.load_state_dict(sd, strict=False)
    missing = [k for k in missing if not k.endswith("num_batches_tracked")]
    unexpected = [k for k in unexpected if not k.endswith("num_batches_tracked")]
    if missing or unexpected:
        raise RuntimeError(f"YOLO11mSeg state_dict mismatch: missing={missing[:10]}, unexpected={unexpected[:10]}")
    model.eval()
    if fold_bn:
        fold_all_bn(model)
    model.to(device=device, dtype=precision.dtype)
    model.model[23].dfl.float()
    return model


def load_letterbox_rgb_u8(
    image_path: Path, size: int = INPUT_SIZE
) -> tuple[np.ndarray, tuple[int, int], float, tuple[int, int]]:
    """Ultralytics centered letterbox: resize keeping aspect ratio and pad with 114."""
    with Image.open(image_path) as im:
        rgb = im.convert("RGB")
        orig_w, orig_h = rgb.size
        scale = min(size / orig_w, size / orig_h)
        new_w = int(round(orig_w * scale))
        new_h = int(round(orig_h * scale))
        dw = (size - new_w) / 2.0
        dh = (size - new_h) / 2.0
        left = int(round(dw - 0.1))
        top = int(round(dh - 0.1))
        resized = rgb.resize((new_w, new_h), Image.BILINEAR)
        canvas = np.full((size, size, 3), LETTERBOX_PAD, dtype=np.uint8)
        canvas[top : top + new_h, left : left + new_w, :] = np.asarray(resized, dtype=np.uint8)
    return canvas, (orig_w, orig_h), scale, (left, top)


def make_anchor_centers() -> np.ndarray:
    """Return [8400, 2] (cx, cy) anchor centers with Ultralytics offset=0.5 and strides=(8, 16, 32)."""
    pts = []
    for (h, w), s in zip(LEVEL_SIZES, STRIDES):
        ys, xs = np.meshgrid(
            (np.arange(h, dtype=np.float32) + 0.5) * s,
            (np.arange(w, dtype=np.float32) + 0.5) * s,
            indexing="ij",
        )
        pts.append(np.stack([xs.ravel(), ys.ravel()], axis=-1))
    return np.concatenate(pts, axis=0)


ANCHOR_CENTERS = make_anchor_centers()


def nms_xyxy_batched(boxes: np.ndarray, scores: np.ndarray, labels: np.ndarray, iou_thr: float = 0.7) -> np.ndarray:
    """Class-offset greedy NMS matching torchvision.ops.batched_nms / Ultralytics NMS."""
    if len(boxes) == 0:
        return np.empty((0,), dtype=np.int64)
    offsets = labels.astype(np.float32) * 7680.0
    b = boxes + offsets[:, None]
    order = np.argsort(-scores, kind="mergesort")
    x1, y1, x2, y2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    keep = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / np.maximum(areas[i] + areas[rest] - inter, 1e-12)
        order = rest[iou <= iou_thr]
    return np.array(keep, dtype=np.int64)


def decode_masks_for_image(
    protos: np.ndarray,
    mask_coeffs: np.ndarray,
    boxes_orig: np.ndarray,
    orig_size: tuple[int, int],
    scale: float,
    pad: tuple[int, int],
    device: str = "cpu",
) -> np.ndarray:
    """Decode [N, 32] coefficients + [32, 160, 160] prototypes into [N, H_orig, W_orig] bool masks."""
    ow, oh = orig_size
    n = len(mask_coeffs)
    if n == 0:
        return np.zeros((0, oh, ow), dtype=bool)

    mc_t = torch.from_numpy(mask_coeffs).to(device=device, dtype=torch.float32)
    pr_t = torch.from_numpy(protos).to(device=device, dtype=torch.float32)
    # [N, 160, 160] raw logits
    masks_lr = (mc_t @ pr_t.reshape(NUM_MASKS, -1)).reshape(n, PROTO_SIZE, PROTO_SIZE)

    # Upsample to 640x640, strip letterbox padding, resize to (oh, ow) (matches Ultralytics process_mask_native)
    masks_640 = F.interpolate(masks_lr.unsqueeze(1), size=(INPUT_SIZE, INPUT_SIZE), mode="bilinear", align_corners=False)
    left, top = pad
    new_w = int(round(ow * scale))
    new_h = int(round(oh * scale))
    masks_unpad = masks_640[:, :, top : top + new_h, left : left + new_w]
    masks_orig = F.interpolate(masks_unpad, size=(oh, ow), mode="bilinear", align_corners=False).squeeze(1)

    # Crop to predicted bounding boxes in original image coordinates and threshold logit > 0 (sigmoid > 0.5)
    b_t = torch.from_numpy(boxes_orig).to(device=device, dtype=torch.float32)
    ys = torch.arange(oh, device=device, dtype=torch.float32).view(1, oh, 1)
    xs = torch.arange(ow, device=device, dtype=torch.float32).view(1, 1, ow)
    x1, y1, x2, y2 = b_t[:, 0:1, None], b_t[:, 1:2, None], b_t[:, 2:3, None], b_t[:, 3:4, None]
    inside = (xs >= x1) & (xs < x2) & (ys >= y1) & (ys < y2)
    bin_masks = (masks_orig > 0.0) & inside
    return bin_masks.cpu().numpy()


def decode_yolo11_seg(
    reg_dists: np.ndarray,
    cls_logits: np.ndarray,
    mask_coeffs: np.ndarray,
    protos: np.ndarray,
    orig_sizes: list[tuple[int, int]],
    scales: list[float],
    pads: list[tuple[int, int]],
    conf_thr: float = 0.001,
    iou_thr: float = 0.7,
    max_det: int = 300,
    decode_masks: bool = True,
    mask_device: str = "cpu",
) -> list[dict[str, np.ndarray]]:
    """Decode model outputs into per-image boxes [N,4], scores [N], labels [N], and optional masks [N,H,W]."""
    results: list[dict[str, np.ndarray]] = []
    cx = ANCHOR_CENTERS[:, 0]
    cy = ANCHOR_CENTERS[:, 1]
    for b in range(cls_logits.shape[0]):
        lg = cls_logits[b].astype(np.float32)
        scores_mat = 1.0 / (1.0 + np.exp(-np.clip(lg, -40.0, 40.0)))
        a_idx, c_idx = np.where(scores_mat > conf_thr)
        ow, oh = orig_sizes[b]
        if a_idx.size == 0:
            res: dict[str, np.ndarray] = {
                "boxes": np.zeros((0, 4), dtype=np.float32),
                "scores": np.zeros((0,), dtype=np.float32),
                "labels": np.zeros((0,), dtype=np.int64),
            }
            if decode_masks:
                res["masks"] = np.zeros((0, oh, ow), dtype=bool)
            results.append(res)
            continue

        sc = scores_mat[a_idx, c_idx]
        if sc.size > 30000:
            top = np.argpartition(-sc, 30000)[:30000]
            a_idx, c_idx, sc = a_idx[top], c_idx[top], sc[top]

        d = reg_dists[b, a_idx]
        bx1 = cx[a_idx] - d[:, 0]
        by1 = cy[a_idx] - d[:, 1]
        bx2 = cx[a_idx] + d[:, 2]
        by2 = cy[a_idx] + d[:, 3]
        boxes_640 = np.stack([bx1, by1, bx2, by2], axis=-1).astype(np.float32)

        keep = nms_xyxy_batched(boxes_640, sc, c_idx, iou_thr=iou_thr)[:max_det]
        boxes_640 = boxes_640[keep]
        sc = sc[keep]
        labels = c_idx[keep].astype(np.int64)
        mc_k = mask_coeffs[b, a_idx[keep]].astype(np.float32)

        left, top = pads[b]
        s = scales[b]
        x1 = np.clip((boxes_640[:, 0] - left) / s, 0.0, float(ow))
        y1 = np.clip((boxes_640[:, 1] - top) / s, 0.0, float(oh))
        x2 = np.clip((boxes_640[:, 2] - left) / s, 0.0, float(ow))
        y2 = np.clip((boxes_640[:, 3] - top) / s, 0.0, float(oh))
        boxes_orig = np.stack([x1, y1, x2, y2], axis=-1).astype(np.float32)

        res = {"boxes": boxes_orig, "scores": sc, "labels": labels}
        if decode_masks:
            res["masks"] = decode_masks_for_image(
                protos[b], mc_k, boxes_orig, (ow, oh), s, (left, top), device=mask_device
            )
        else:
            res["mask_coeffs"] = mc_k
            res["protos"] = protos[b]
            res["scale"] = s
            res["pad"] = (left, top)
        results.append(res)
    return results
