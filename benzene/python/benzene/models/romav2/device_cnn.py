"""The fine features and the refiners as the device computes them (the int8 recipes' device form, "dev"): their records
(cnn_records: the quantization points' scales and zero points, every convolution's integer weight codes and output
constants, from the fp32 network and the calibration of the settings) and their arithmetic (DeviceCnn).

Activations between convolutions are uint8 codes per channel, x = s (q - z). A convolution sums its integer weight
codes times (q - z) exactly (padding pixels read z: x = 0), then writes either the output point's codes or fp32 rows
v = f32(f32(acc) S) + B (LoMa's device form). The codes of (m, b): the VGG convolutions and the refiner blocks' 1x1
convolutions store them with one HMX sat.ub store (saturated: benzene.kernels.convolution_int8.saturated_uint8, the
scale in fp16, the sum in steps of 1/16 to 1/8 of a code), the depthwise layers write
q = trunc(clamp(f32(f32(acc) m) + b, 0, 255.5)).
  image      the first convolution reads the image's codes (0 .. 255) as channels 0 .. 2 of 32 (the rest zero codes,
             zero weights), with zero points z_c = round(255 mean_c) and scales 1 / (255 std_c): x = (q - z_c) / (255
             std_c), off the normalized image by the constant (z_c - 255 mean_c) / (255 std_c), which the bias takes
             (exact inside the image; a padded tap reads 0 as the reference's zero-padded normalized image)
  VGG        the eight 3x3 convolutions to codes (ReLU: zero point 0), 2x2 max pools of codes between scales
  refiner    proj (1x1) of both fine maps to fp32 rows; the blocks' input [A, B at the warp, displacement embedding,
             correlation (its dot products summed as the device's lanes: lane_tree_sum)] in fp32 (refiner_input),
             quantized: q = trunc(clamp(f32(f32(v R) + Zq), 0, 255.5)),
             R = f32(1 / s), Zq = f32(z + 0.5); nine blocks (5x5 depthwise to codes with the ReLU, 1x1 to codes);
             the head (1x1) to fp32 rows; the updates in fp32: warp + head f32(1 / (4 w)) (a multiplication: the
             device has no vector division), softplus as the refiners compute it (softplus_f32)
Every fp32 operation is rounded on its own (the device fuses no multiply and add).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from benzene.kernels.convolution_int8 import saturated_uint8, saturated_words
from benzene.quantization import FORMATS, activation_quantizer, int8_weight_codes, rtn
from benzene.vector import f32, softplus_f32

from .calibrate import load_cnn_stats
from .network import ANCHOR, CHOLESKY_EPS, CORRELATION_RADIUS, IMAGENET_MEAN, IMAGENET_STD, REFINE_INIT, SCALES
from .recipes import SIGNED_POINTS, int8_convolution_inputs, int8_point_names

IMAGE_CHANNELS = 32  # the first convolution's input codes per pixel: R, G, B, then zeros
DEAD_SCALE = 1e-9  # activation_quantizer's scale of a channel that was 0 in all calibration data


def lane_tree_sum(products: torch.Tensor) -> torch.Tensor:
    """The device's dot product from the fp32 products [..., C]: lane c % 32 accumulates the groups of 32 channels in
    order (zeros past C), then lane_sums's tree adds lanes m and m + 16, then m + 8, .. m + 1."""
    groups = (products.shape[-1] + 31) // 32
    products = F.pad(products, (0, 32 * groups - products.shape[-1]))
    lanes = products[..., :32]
    for g in range(1, groups):
        lanes = lanes + products[..., 32 * g:32 * (g + 1)]
    width = 32
    while width > 1:
        width //= 2
        lanes = lanes[..., :width] + lanes[..., width:2 * width]
    return lanes[..., 0]


def output_point(name: str) -> str | None:
    """The quantization point convolution `name` writes (None: fp32 rows)."""
    if name.startswith("fine."):
        return name
    if name.endswith(".dw"):
        return name[: -len("dw")] + "mid"
    if name.endswith(".pw"):
        return name[: -len("pw")] + "out"
    return None  # proj, head


def saturated(name: str) -> bool:
    """Whether the device stores convolution `name`'s codes with an HMX sat.ub store (export_hexmodel
    saturated_convolution)."""
    return name.startswith("fine.") or name.endswith(".pw")


def output_constants(record: dict, S: torch.Tensor, B: torch.Tensor, point: str | None, quantizers: dict) -> None:
    """m, b of a codes output (a dead channel writes its zero point) or S, B of fp32 rows."""
    if point is None:
        record.update(output="f32", S=S.float(), B=B.float())
        return
    scale, zero = quantizers[point]
    dead = scale < DEAD_SCALE
    m = torch.where(dead, torch.zeros_like(S), S / scale)
    b = torch.where(dead, zero + 0.5, B / scale + zero + 0.5)
    record.update(output="u8", m=m.float(), b=b.float())


def image_quantizer() -> tuple[torch.Tensor, torch.Tensor]:
    """(scale, zero point) fp64 of the image channels as the first convolution's input."""
    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float64)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float64)
    return 1.0 / (255.0 * std), (255.0 * mean).round()


@torch.no_grad()
def cnn_records(net, settings, device: str, verbose: bool = False) -> dict:
    """{"activations": {point: {scale, zero}}, "layers": {convolution: record}} (module docstring); record: kind
    ("image", "3x3", "1x1", "dw"), codes int8 [N, K / groups, k, k] in the network's channel order (the image's: 3
    channels), bias2 int64 [N] (-sum w z over the input zero points; depthwise: the initial sum), padding uint8 [C]
    (the input zero points), output "u8" (m, b) or "f32" (S, B)."""
    calibration = load_cnn_stats(settings)
    parts = ("fine", "ref")
    quantizers = {name: activation_quantizer(calibration["activations"][name], "mse", "channel",
                                             name.endswith(SIGNED_POINTS)) for name in int8_point_names(net, parts)}
    layers = {}
    for name, point in int8_convolution_inputs(net, parts).items():
        layer = net.convolutions[name]
        weight = layer.weight.double().cpu()
        bias = layer.bias.double().cpu()
        record: dict = {}
        if point is None:  # the image
            s_in, z_in = image_quantizer()
            mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float64)
            delta = (z_in - 255.0 * mean) * s_in  # the codes' offset from the normalized image per channel
            bias = bias + (weight * delta[None, :, None, None]).sum((1, 2, 3))
            kind = "image"
        else:
            s_in, z_in = quantizers[point]
            kind = "dw" if layer.groups > 1 else ("3x3" if weight.shape[-1] == 3 else "1x1")
        if kind == "dw":  # 5x5 depthwise, RTN per channel
            q, s_w = rtn((weight.reshape(weight.shape[0], 25) * s_in[:, None]).float(), FORMATS["int8_pc"])
            s_w = s_w.double().reshape(-1)
            codes = torch.where(s_w[:, None] > 0, (q.double() / torch.where(s_w > 0, s_w, 1)[:, None]).round(), 0)
            s_w = torch.where(s_w > 0, s_w, torch.ones_like(s_w))
            bias2 = (-z_in * codes.sum(1)).round().to(torch.int64)
            codes = codes.reshape(-1, 1, 5, 5)
        else:
            taps = weight.shape[-1] ** 2
            matrix = weight.reshape(weight.shape[0], -1)
            codes, s_w = int8_weight_codes(matrix, s_in.repeat_interleave(taps), calibration["hessians"][name]["H"],
                                           "gptq", device)
            bias2 = (-(codes * z_in.repeat_interleave(taps)[None]).sum(1)).round().to(torch.int64)
            codes = codes.reshape(weight.shape)
        record.update(kind=kind, codes=codes.to(torch.int8), bias2=bias2, padding=z_in.round().to(torch.uint8))
        output_constants(record, s_w, bias, output_point(name), quantizers)
        assert record["codes"].abs().max() <= 127
        layers[name] = record
        if verbose:
            print(f"  {name}: {kind} {tuple(record['codes'].shape)} -> {record['output']}", flush=True)
    return {"settings": settings.name, "activations": {n: {"scale": s, "zero": z} for n, (s, z) in quantizers.items()},
            "layers": layers}


class DeviceCnn:
    """The device's fine features and refiners on records (cnn_records)."""

    def __init__(self, records: dict, net, device: str) -> None:
        self.device = torch.device(device)
        self.layers = {name: {k: (v.to(self.device) if isinstance(v, torch.Tensor) else v) for k, v in r.items()}
                       for name, r in records["layers"].items()}
        self.activations = {name: {k: v.to(self.device) for k, v in a.items()}
                            for name, a in records["activations"].items()}
        self.words = {}  # the sat.ub words of the saturated layers (the sums of accumulate hold bias2: no base)
        for name, layer in self.layers.items():
            if layer["output"] == "u8" and saturated(name):
                m, b = layer["m"].cpu().numpy(), layer["b"].cpu().numpy()
                words = saturated_words(layer["codes"].cpu().numpy(), m, b)
                self.words[name] = torch.from_numpy(words.astype(np.int64)).to(self.device)
        self.fine_pooled = net.fine_pooled
        self.refiner_blocks = net.refiner_blocks
        self.displacement = {s: net.convolutions[f"ref{s}.disp"] for s in SCALES}

    # ---- integer convolutions
    def accumulate(self, name: str, codes: torch.Tensor) -> torch.Tensor:
        """Exact integer sums [N, H, W] (float64) of layer `name` over input codes [C, H, W]."""
        layer = self.layers[name]
        w = layer["codes"].double()
        k = w.shape[-1]
        x = codes.double()
        if k > 1:
            C, H, W = x.shape
            pad = k // 2
            padded = layer["padding"].double()[:, None, None].expand(C, H + 2 * pad, W + 2 * pad).clone()
            padded[:, pad : pad + H, pad : pad + W] = x
            x = padded
        acc = F.conv2d(x[None], w, groups=x.shape[0] if layer["kind"] == "dw" else 1)[0]
        return acc.round() + layer["bias2"].double()[:, None, None]

    def output(self, name: str, acc: torch.Tensor) -> torch.Tensor:
        layer = self.layers[name]
        if name in self.words:
            return saturated_uint8(acc.long(), self.words[name], channel_dim=0).float()
        a = acc.float()
        if layer["output"] == "u8":
            v = a * layer["m"][:, None, None]
            v = v + layer["b"][:, None, None]
            return torch.trunc(v.clamp(0.0, 255.5))
        v = a * layer["S"][:, None, None]
        return v + layer["B"][:, None, None]

    def convolution(self, name: str, codes: torch.Tensor) -> torch.Tensor:
        return self.output(name, self.accumulate(name, codes))

    def quantize(self, point: str, x: torch.Tensor) -> torch.Tensor:
        a = self.activations[point]
        R = (f32(1.0).to(self.device).double() / a["scale"]).float()
        Zq = (a["zero"] + 0.5).float()
        q = x * R[:, None, None]
        q = q + Zq[:, None, None]
        return torch.trunc(q.clamp(0.0, 255.5))

    # ---- fine features
    @torch.inference_mode()
    def fine_features(self, codes: torch.Tensor) -> dict[int, torch.Tensor]:
        """Image codes [3, H, W] (uint8) -> the fine maps' codes {1, 2, 4: [C, h, w]}."""
        x = codes.to(self.device).float()
        maps, scale = {}, 1
        for index, pooled in enumerate(self.fine_pooled):
            x = self.convolution(f"fine.{index}", x)
            if pooled:
                maps[scale] = x
                scale *= 2
                if scale > SCALES[0]:
                    break
                x = F.max_pool2d(x[None], 2, 2)[0]
        return maps

    # ---- refiners (fp32 steps)
    @staticmethod
    def grid(h: int, w: int, device) -> tuple[torch.Tensor, torch.Tensor]:
        """Pixel centres normalized: x = f32(f32(2 i + 1) / w) - 1 [w], likewise y [h]."""
        xs = (f32(2.0).to(device) * torch.arange(w, device=device).float() + f32(1.0).to(device)) / f32(w).to(device)
        ys = (f32(2.0).to(device) * torch.arange(h, device=device).float() + f32(1.0).to(device)) / f32(h).to(device)
        return xs - f32(1.0).to(device), ys - f32(1.0).to(device)

    @staticmethod
    def unnormalize(coordinate: torch.Tensor, size: int) -> torch.Tensor:
        """grid_sample's source coordinate (align_corners False): f32(f32(f32(x + 1) size) - 1) / 2."""
        one = f32(1.0).to(coordinate.device)
        u = (coordinate + one) * f32(size).to(coordinate.device)
        return (u - one) / f32(2.0).to(coordinate.device)

    @staticmethod
    def neighbours(rows: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """rows [C, h, w] at integer positions (x, y) [...] (0 outside) -> [..., C]."""
        C, h, w = rows.shape
        valid = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        values = rows.reshape(C, -1)[:, (y.clamp(0, h - 1) * w + x.clamp(0, w - 1)).reshape(-1)].T
        values = values.reshape(*x.shape, C)
        return torch.where(valid[..., None], values, torch.zeros_like(values))

    def refiner_input(self, scale: int, proj_A: torch.Tensor, proj_B: torch.Tensor, warp: torch.Tensor,
                      image_size: tuple[int, int]) -> torch.Tensor:
        """The blocks' input [hidden, h, w] fp32 (before its quantization): proj_A, proj_B sampled at the warp
        (bilinear, zeros outside), the displacement embedding, the local correlation (module docstring)."""
        device = self.device
        C, h, w = proj_A.shape
        H, W = image_size
        gx, gy = self.grid(h, w, device)
        sx, sy = f32(W / ANCHOR).to(device), f32(H / ANCHOR).to(device)
        dx = (warp[..., 0] - gx[None, :]) * sx
        dy = (warp[..., 1] - gy[:, None]) * sy
        disp = self.displacement[scale]
        weight, bias = disp.weight.reshape(-1, 2).float().to(device), disp.bias.float().to(device)
        embedding = weight[:, 0, None, None] * dx[None]
        embedding = embedding + weight[:, 1, None, None] * dy[None]
        embedding = embedding + bias[:, None, None]

        ix, iy = self.unnormalize(warp[..., 0], w), self.unnormalize(warp[..., 1], h)
        x0, y0 = torch.floor(ix), torch.floor(iy)
        wx1, wy1 = ix - x0, iy - y0
        wx0, wy0 = f32(1.0).to(device) - wx1, f32(1.0).to(device) - wy1
        x0, y0 = x0.long(), y0.long()
        weights = ((0, 0, wy0 * wx0), (0, 1, wy0 * wx1), (1, 0, wy1 * wx0), (1, 1, wy1 * wx1))

        def sample(ox: int, oy: int) -> torch.Tensor:
            total = None
            for dyy, dxx, wt in weights:
                term = wt[..., None] * self.neighbours(proj_B, x0 + dxx + ox, y0 + dyy + oy)
                total = term if total is None else total + term
            return total  # [h, w, C]

        parts = [proj_A, sample(0, 0).permute(2, 0, 1), embedding]
        radius = CORRELATION_RADIUS[scale]
        if radius is not None:  # the dot products on the integer grid around (x0, y0), then each offset's bilinear sum
            a = proj_A.permute(1, 2, 0)  # [h, w, C]
            inverse = f32(1.0).to(device) / torch.sqrt(f32(C).to(device))
            dots = {(i, j): lane_tree_sum(a * self.neighbours(proj_B, x0 + i, y0 + j))
                    for j in range(-radius, radius + 2) for i in range(-radius, radius + 2)}
            correlation = []
            for oy in range(-radius, radius + 1):
                for ox in range(-radius, radius + 1):
                    c = weights[0][2] * dots[(ox, oy)]
                    c = c + weights[1][2] * dots[(ox + 1, oy)]
                    c = c + weights[2][2] * dots[(ox, oy + 1)]
                    c = c + weights[3][2] * dots[(ox + 1, oy + 1)]
                    correlation.append(c * inverse)
            parts.append(torch.stack(correlation))
        return torch.cat(parts)

    def refine(self, scale: int, fine_A: torch.Tensor, fine_B: torch.Tensor, warp: torch.Tensor,
               confidence: torch.Tensor, image_size: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor]:
        """warp [h, w, 2] and confidence [h, w, 1 or 4] at the scale, refined (fp32)."""
        p = f"ref{scale}"
        device = self.device
        proj_A = self.convolution(f"{p}.proj", fine_A)
        proj_B = self.convolution(f"{p}.proj", fine_B)
        x = self.quantize(f"{p}.input", self.refiner_input(scale, proj_A, proj_B, warp, image_size))
        for j in range(self.refiner_blocks[scale]):
            x = self.convolution(f"{p}.block{j}.pw", self.convolution(f"{p}.block{j}.dw", x))
        out = self.convolution(f"{p}.head", x).permute(1, 2, 0)  # [h, w, 6]
        h, w = warp.shape[:2]
        factor_x = f32(np.float32(1.0) / np.float32(REFINE_INIT * w)).to(device)
        factor_y = f32(np.float32(1.0) / np.float32(REFINE_INIT * h)).to(device)
        warp = torch.stack([warp[..., 0] + out[..., 0] * factor_x, warp[..., 1] + out[..., 1] * factor_y], -1)
        delta = out[..., 2:]
        l00 = softplus_f32(delta[..., 1]) + f32(CHOLESKY_EPS).to(device)
        l10 = delta[..., 2]
        l11 = softplus_f32(delta[..., 3]) + f32(CHOLESKY_EPS).to(device)
        delta = torch.stack([delta[..., 0], l00 * l00, l00 * l10, l10 * l10 + l11 * l11], -1)
        if confidence.shape[-1] != 4:
            confidence = F.pad(confidence, (0, 4 - confidence.shape[-1]))
        return warp, confidence + delta


class DeviceRomaV2:
    """RoMa v2 with the transformers of a W8A8 recipe network (fake quantization, the device's float floor) and the
    fine features and refiners as the device computes them (DeviceCnn on cnn_records); evaluate.recipe_runner calls
    run_pair."""

    def __init__(self, net, records: dict) -> None:
        self.net = net
        self.cnn = DeviceCnn(records, net, str(net.device))

    @torch.inference_mode()
    def warp(self, codes_A: torch.Tensor, codes_B: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Image codes [3, H, W] (uint8) of A and B -> warp [H, W, 2], confidence [H, W, 4] (fp32)."""
        from ..loma.device_model import bilinear

        net = self.net
        device = net.device
        images = [c.to(device).float()[None] / 255 for c in (codes_A, codes_B)]
        image_size = tuple(images[0].shape[-2:])
        f_A, f_B = net.features(images[0]), net.features(images[1])
        warp, overlap, _ = net.matcher(f_A, f_B, image_size)
        warp, confidence = warp[0].float(), overlap[0].float()
        fine_A, fine_B = self.cnn.fine_features(codes_A), self.cnn.fine_features(codes_B)
        H, W = image_size
        for scale in SCALES:
            size = (H // scale, W // scale)
            if tuple(warp.shape[:2]) != size:
                warp = bilinear(warp.permute(2, 0, 1), size).permute(1, 2, 0)
                confidence = bilinear(confidence.permute(2, 0, 1), size).permute(1, 2, 0)
            warp, confidence = self.cnn.refine(scale, fine_A[scale], fine_B[scale], warp, confidence, image_size)
        return warp, confidence

    def run_pair(self, rec: dict, settings, seed: int) -> dict:
        from .runner import network_codes, outputs

        codes = [network_codes(rec[f"rgb{i}"].numpy(), settings) for i in (0, 1)]
        warp, confidence = self.warp(codes[0], codes[1])
        return outputs(rec, warp, confidence, settings, seed)
