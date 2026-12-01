"""Quantization recipes for RoMa v2 and their application to the network (network.Network).

A recipe sets each part's autocast precision (network.Precision) and quantizes layers:
  fp32        the reference: everything in fp32
  bf16        RoMa's own precision: the DINOv3 weights and every part's autocast in bf16
  fp16        the device's float floor: every part in autocast fp16 where RoMa uses bf16 (the residual streams,
              LayerNorms, the match embedding, the refiners' proj, sampling, correlation and heads stay fp32)
  w8a8        fp16, and every Linear of the DINOv3 blocks and of the multi-view ViT-B (projector, blocks,
              output_projector) W8A8 as the VGGT / Cosmos 3 Edge device path: SmoothQuant 0.5 (s = amax^0.5 /
              wmax^0.5 per input channel; on the device folded into the norms / output stages), per-channel int8
              weights by GPTQ on W s, per-token dynamic int8 activations with fp16 scales
              (benzene.quantization.ActQuantLinear "tok")
  w8a8_dino / w8a8_mv   only the DINOv3 blocks / only the ViT-B W8A8
  w8a8_fq     w8a8, and the fine features and refiners in int8 fake quantization as LoMa's convolutional networks on
              the device: every convolution int8 per output channel with its input's per-channel scales folded in
              (GPTQ; the depthwise 5x5 ones RTN per channel), every quantization point (the VGG ReLU outputs, the
              refiners' block inputs, their ReLU outputs and pointwise outputs) uint8 per channel x = s (q - z) from
              the calibration histograms (clip "mse"); the image (exact codes), the refiners' proj, sampling,
              correlation, displacement embedding and heads' outputs stay fp32
  w8a8_fqf / w8a8_fqr   only the fine features / only the refiners int8
  w8a8_dev    w8a8_fq's quantization of the CNNs in the device's arithmetic (device_cnn.DeviceRomaV2): integer
              convolutions, the image's codes with zero points, fp32 steps in the device's order
Calibration: calibrate.py (the Hessians and |x| maxima of the Linears; the CNN points' histograms and the convolutions'
Hessians); the quantized weights are cached under OUT_DIR/qweights/<H>x<W>-<resize>/.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch

from benzene.quantization import FORMATS, ActQuantLinear, gptq, smooth_vector

from .calibrate import input_name, load_linear_stats
from .network import BF16, Network, Precision, load_network
from .paths import OUT_DIR

FP16 = Precision(torch.float16, torch.float16, torch.float16, torch.float16, torch.float16)
SMOOTH_ALPHA = 0.5
BLOCK_LINEARS = ("attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2")


@dataclass(frozen=True)
class Recipe:
    precision: Precision
    w8a8: tuple[str, ...] = ()  # "dinov3", "matcher"
    bf16_dinov3: bool = False
    int8: tuple[str, ...] = ()  # "fine", "ref": int8 fake quantization of the fine features / refiners
    clip: str = "mse"
    device: bool = False  # the int8 parts in the device's arithmetic (device_cnn)


W8A8 = ("dinov3", "matcher")
RECIPES = {
    "fp32": Recipe(Precision()),
    "bf16": Recipe(BF16, bf16_dinov3=True),
    "fp16": Recipe(FP16),
    "w8a8": Recipe(FP16, W8A8),
    "w8a8_dino": Recipe(FP16, ("dinov3",)),
    "w8a8_mv": Recipe(FP16, ("matcher",)),
    "w8a8_fq": Recipe(FP16, W8A8, int8=("fine", "ref")),
    "w8a8_fqf": Recipe(FP16, W8A8, int8=("fine",)),
    "w8a8_fqr": Recipe(FP16, W8A8, int8=("ref",)),
    "w8a8_fq_p4": Recipe(FP16, W8A8, int8=("fine", "ref"), clip="p4"),
    # the device recipe: w8a8_fq's quantization of the CNNs in the device's arithmetic (device_cnn.DeviceRomaV2)
    "w8a8_dev": Recipe(FP16, W8A8, int8=("fine", "ref"), device=True),
}
SIGNED_POINTS = (".input", ".out")  # quantization points without a ReLU before them


def int8_point_names(net: Network, parts: tuple[str, ...]) -> list[str]:
    """The quantization points of the int8 parts."""
    names = []
    if "fine" in parts:
        names += [f"fine.{i}" for i in range(len(net.fine_pooled))]
    if "ref" in parts:
        for scale, blocks in net.refiner_blocks.items():
            names.append(f"ref{scale}.input")
            for j in range(blocks):
                names += [f"ref{scale}.block{j}.mid", f"ref{scale}.block{j}.out"]
    return names


def int8_convolution_inputs(net: Network, parts: tuple[str, ...]) -> dict[str, str | None]:
    """The int8 convolutions and the quantization point each reads (None: the image or an fp32 map)."""
    out = {}
    if "fine" in parts:
        for i in range(len(net.fine_pooled)):
            out[f"fine.{i}"] = None if i == 0 else f"fine.{i - 1}"
    if "ref" in parts:
        for scale, blocks in net.refiner_blocks.items():
            p = f"ref{scale}"
            fine_point = f"fine.{[i for i, pooled in enumerate(net.fine_pooled) if pooled][{1: 0, 2: 1, 4: 2}[scale]]}"
            out[f"{p}.proj"] = fine_point if "fine" in parts else None
            for j in range(blocks):
                out[f"{p}.block{j}.dw"] = f"{p}.input" if j == 0 else f"{p}.block{j - 1}.out"
                out[f"{p}.block{j}.pw"] = f"{p}.block{j}.mid"
            out[f"{p}.head"] = f"{p}.block{blocks - 1}.out"
    return out


def fake_quantize(net: Network, parts: tuple[str, ...], settings, clip: str, verbose: bool = True) -> None:
    """Sets net's hooks to the int8 fake quantization of `parts` (module docstring)."""
    from benzene.quantization import activation_quantizer, int8_weight_codes, quantize_activation, rtn

    from .calibrate import load_cnn_stats
    from .network import Convolution, Hooks

    calibration = load_cnn_stats(settings)
    scales = {name: activation_quantizer(calibration["activations"][name], clip, "channel",
                                         name.endswith(SIGNED_POINTS))
              for name in int8_point_names(net, parts)}
    weights: dict[str, Convolution] = {}
    cache = OUT_DIR / "qweights" / input_name(settings) / f"cnn-{clip}"
    for name, point in int8_convolution_inputs(net, parts).items():
        layer = net.convolutions[name]
        path = cache / f"{name}.pt"
        if path.exists():
            weights[name] = Convolution(torch.load(path).to(net.device), layer.bias, layer.groups)
            continue
        channels = layer.weight.shape[1] * layer.groups
        s_in = scales[point][0] if point is not None else torch.ones(channels, dtype=torch.float64)
        taps = layer.weight.shape[-1] ** 2
        if layer.groups > 1:  # depthwise: per channel its taps, the input scale of its channel folded in
            w = layer.weight.double().cpu().reshape(layer.weight.shape[0], -1) * s_in[:, None]
            q, _ = rtn(w.float(), FORMATS["int8_pc"])
            dequantized = (q.double() / s_in[:, None]).reshape(layer.weight.shape)
        else:
            matrix = layer.weight.double().cpu().reshape(layer.weight.shape[0], -1)
            codes, s_w = int8_weight_codes(matrix, s_in.repeat_interleave(taps), calibration["hessians"][name]["H"],
                                           "gptq", str(net.device))
            dequantized = (codes * s_w[:, None] / s_in.repeat_interleave(taps)[None]).reshape(layer.weight.shape)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dequantized.float(), path)
        weights[name] = Convolution(dequantized.float().to(net.device), layer.bias, layer.groups)

    def activation(name: str, x: torch.Tensor) -> torch.Tensor:
        if name not in scales:
            return x
        scale, zero = scales[name]
        return quantize_activation(x.float(), scale, zero, 1).to(x.dtype)

    def convolution(name: str, x: torch.Tensor, layer) -> torch.Tensor | None:
        return weights[name](x) if name in weights else None

    net.hooks = Hooks(activation, convolution)
    if verbose:
        print(f"  int8 {'+'.join(parts)}: {len(weights)} convolutions, {len(scales)} points", flush=True)


def linear_modules(net: Network, parts: tuple[str, ...] = ("dinov3", "matcher")) -> dict[str, torch.nn.Linear]:
    """The Linears a W8A8 recipe quantizes, by name."""
    out = {}
    if "dinov3" in parts:
        for i in range(18):
            for part in BLOCK_LINEARS:
                out[f"dinov3.blocks.{i}.{part}"] = net.dinov3.get_submodule(f"blocks.{i}.{part}")
    if "matcher" in parts:
        out["matcher.projector"] = net.mv_vit.projector
        for i in range(len(net.mv_vit.blocks)):
            for part in BLOCK_LINEARS:
                out[f"matcher.blocks.{i}.{part}"] = net.mv_vit.get_submodule(f"blocks.{i}.{part}")
        out["matcher.output_projector"] = net.mv_vit.output_projector
    return out


def effective_bias(linear: torch.nn.Linear) -> torch.Tensor | None:
    """The bias a Linear adds (DINOv3's qkv masks the key bias out: LinearKMaskedBias)."""
    if linear.bias is None:
        return None
    mask = getattr(linear, "bias_mask", None)
    return linear.bias if mask is None else linear.bias * mask.to(linear.bias.dtype)


def weight_record(name: str, linear: torch.nn.Linear, stats: dict, settings, device) -> dict:
    """The W8A8 record {"w" (dequantized int8 of W s), "scales", "smooth"} of a Linear; cached."""
    path = OUT_DIR / "qweights" / input_name(settings) / f"{name}.pt"
    if path.exists():
        return torch.load(path, map_location=device)
    w = linear.weight.detach().float()
    smooth = smooth_vector(stats["amax"].to(w.device), w, SMOOTH_ALPHA)
    H = stats["H"].float().to(w.device) / smooth[:, None] / smooth[None, :]
    q, scales = gptq(w * smooth[None, :], H, FORMATS["int8_pc"])
    record = {"w": q, "scales": scales, "smooth": smooth}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.cpu() for k, v in record.items()}, path)
    return record


def quantize_linears(net: Network, parts: tuple[str, ...], settings, verbose: bool = True) -> None:
    stats = load_linear_stats(settings, str(net.device))
    t0 = time.time()
    modules = linear_modules(net, parts)
    for name, linear in modules.items():
        record = weight_record(name, linear, stats[name], settings, net.device)
        plain = torch.nn.Linear(linear.in_features, linear.out_features, bias=linear.bias is not None,
                                device=net.device)
        plain.weight.data.copy_(linear.weight.detach().float())
        if linear.bias is not None:
            plain.bias.data.copy_(effective_bias(linear).detach().float())
        quantized = ActQuantLinear(plain, record["w"].float().to(net.device), record["smooth"].float().to(net.device),
                                   mode="tok")
        owner = net.dinov3 if name.startswith("dinov3.") else net.mv_vit
        parent, _, child = name.split(".", 1)[1].rpartition(".")
        setattr(owner.get_submodule(parent) if parent else owner, child, quantized)
    if verbose:
        print(f"  w8a8 {'+'.join(parts)}: {len(modules)} linears ({time.time() - t0:.0f}s)", flush=True)


def load_recipe(name: str, settings, device: str, verbose: bool = True) -> Network:
    recipe = RECIPES[name]
    net = load_network(device)
    net.precision = recipe.precision
    if recipe.bf16_dinov3:
        net.set_bf16_dinov3(True)
    if recipe.w8a8:
        quantize_linears(net, recipe.w8a8, settings, verbose)
    if recipe.device:
        from .device_cnn import DeviceRomaV2, cnn_records

        return DeviceRomaV2(net, cnn_records(net, settings, device, verbose))
    if recipe.int8:
        fake_quantize(net, recipe.int8, settings, recipe.clip, verbose)
    return net
