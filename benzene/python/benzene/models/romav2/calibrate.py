"""Calibration statistics of the fp32 RoMa v2 network over the calibration pairs (benzene.models.lightglue.prepare_data
--split calib with their colour images, at the input of a runner.Settings):
  linears  per Linear the recipes quantize W8A8 (recipes.linear_modules: the DINOv3 blocks 0 .. 17 and the multi-view
           ViT-B's projector, blocks and output_projector) the Hessian X^T X / n of its input and the per-channel |x|
           maximum -> OUT_DIR/calib/linears-<H>x<W>-<resize>.pt
  cnn      the fine features' and refiners' quantization points (network.Network's activation names): per channel
           min, max and a histogram of NB bins over [min, max] (two passes); per convolution (network.Network's names)
           the Hessian X^T X / n of its GEMM input (3x3: the unfolded receptive fields in PyTorch's K order (c, ky,
           kx); 1x1: the input channels; depthwise ones none: their weights are quantized by RTN)
           -> OUT_DIR/calib/cnn-<H>x<W>-<resize>.pt

  python -m benzene.models.romav2.calibrate {linears,cnn} [--settings 640x640-pil-m5000] [--count N]
"""

from __future__ import annotations

import argparse
import time

import torch
import torch.nn.functional as F

from ..lightglue.evaluation import calibration_files
from .paths import OUT_DIR
from .runner import Settings, load_model, load_pair, network_image

CALIBRATION_DIR = OUT_DIR / "calib"


def input_name(settings: Settings) -> str:
    return f"{settings.size[0]}x{settings.size[1]}-{settings.resize}"


def linears_path(settings: Settings):
    return CALIBRATION_DIR / f"linears-{input_name(settings)}.pt"


def load_linear_stats(settings: Settings, device: str = "cpu") -> dict:
    return torch.load(linears_path(settings), map_location=device)


@torch.inference_mode()
def calibrate_linears(settings: Settings, count: int | None, device: str) -> None:
    from .recipes import linear_modules

    net = load_model(device)
    stats: dict[str, dict] = {}

    def observe(name):
        def hook(module, inputs):
            x = inputs[0].detach().float().reshape(-1, inputs[0].shape[-1])
            s = stats.setdefault(name, {"H": torch.zeros(x.shape[1], x.shape[1], device=x.device), "n": 0,
                                        "amax": torch.zeros(x.shape[1], device=x.device)})
            s["H"].addmm_(x.T, x)
            s["n"] += x.shape[0]
            s["amax"] = torch.maximum(s["amax"], x.abs().amax(0))
        return hook

    handles = [module.register_forward_pre_hook(observe(name)) for name, module in linear_modules(net).items()]
    t0 = time.time()
    files = calibration_files(count)
    for f in files:
        rec = load_pair(f)
        images = [network_image(rec[f"rgb{i}"].numpy(), settings).to(net.device) for i in (0, 1)]
        f_A, f_B = net.features(images[0]), net.features(images[1])
        net.multiview(torch.cat(f_A, dim=-1), torch.cat(f_B, dim=-1))
    for handle in handles:
        handle.remove()
    CALIBRATION_DIR.mkdir(parents=True, exist_ok=True)
    means = {name: {"H": (s["H"] / s["n"]).cpu(), "amax": s["amax"].cpu(), "n": s["n"]} for name, s in stats.items()}
    torch.save(means, linears_path(settings))
    print(f"linears: {len(stats)}, {len(files)} pairs, {time.time() - t0:.0f}s", flush=True)


NB = 2048


def cnn_path(settings: Settings):
    return CALIBRATION_DIR / f"cnn-{input_name(settings)}.pt"


def load_cnn_stats(settings: Settings, device: str = "cpu") -> dict:
    return torch.load(cnn_path(settings), map_location=device)


def gemm_input(x: torch.Tensor, layer) -> torch.Tensor:
    """A convolution's GEMM input [K, n] from its input map [1, C, H, W] (3x3 unfolded, 1x1 as it is)."""
    kernel = layer.weight.shape[-1]
    if kernel > 1:
        return F.unfold(x, kernel, padding=kernel // 2)[0]
    return x[0].reshape(x.shape[1], -1)


def histogram(x: torch.Tensor, low: torch.Tensor, high: torch.Tensor, nb: int) -> torch.Tensor:
    """Histogram per row of x [R, L] with nb bins over [low[r], high[r]]."""
    R = x.shape[0]
    span = (high - low).clamp_min(1e-30)
    index = ((x - low[:, None]) / span[:, None] * nb).long().clamp_(0, nb - 1)
    index += torch.arange(R, device=x.device)[:, None] * nb
    return torch.zeros(R * nb, device=x.device).scatter_add_(0, index.flatten(), torch.ones_like(x).flatten()).reshape(
        R, nb)


@torch.inference_mode()
def calibrate_cnn(settings: Settings, count: int | None, device: str) -> None:
    from .network import Hooks

    net = load_model(device)
    stats: dict[str, dict] = {}
    hessians: dict[str, dict] = {}
    phase = [1]

    def activation(name: str, x: torch.Tensor) -> torch.Tensor:
        rows = x.detach().float()[0].reshape(x.shape[1], -1)
        s = stats.setdefault(name, {})
        if phase[0] == 1:
            low, high = rows.amin(1), rows.amax(1)
            s["min"] = low if "min" not in s else torch.minimum(s["min"], low)
            s["max"] = high if "max" not in s else torch.maximum(s["max"], high)
        else:
            if "hist" not in s:
                s["hist"] = torch.zeros(len(s["min"]), NB, device=x.device)
            s["hist"] += histogram(rows, s["min"], s["max"], NB)
        return x

    def convolution(name: str, x: torch.Tensor, layer):
        if phase[0] == 2 and layer.groups == 1:
            u = gemm_input(x.detach().float(), layer)
            h = hessians.setdefault(name, {"H": torch.zeros(u.shape[0], u.shape[0], device=x.device), "n": 0})
            h["H"].addmm_(u, u.T)
            h["n"] += u.shape[-1]
        return None

    net.hooks = Hooks(activation, convolution)
    records = [load_pair(f) for f in calibration_files(count)]
    t0 = time.time()
    for p in (1, 2):
        phase[0] = p
        for rec in records:
            images = [network_image(rec[f"rgb{i}"].numpy(), settings).to(net.device) for i in (0, 1)]
            net(images[0], images[1])
        print(f"pass {p}: {len(records)} pairs {time.time() - t0:.0f}s", flush=True)
    CALIBRATION_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"activations": {name: {k: v.cpu() for k, v in s.items()} for name, s in stats.items()},
                "hessians": {name: {"H": (h["H"] / h["n"]).cpu(), "n": h["n"]} for name, h in hessians.items()}},
               cnn_path(settings))
    print(f"cnn: {len(stats)} activations, {len(hessians)} convolutions, {time.time() - t0:.0f}s", flush=True)


def main() -> None:
    from .evaluate import SETTINGS, parse_settings

    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=["linears", "cnn"])
    parser.add_argument("--count", type=int, default=None)
    parser.add_argument("--settings", default=None)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    settings = parse_settings(args.settings) if args.settings else SETTINGS
    (calibrate_linears if args.what == "linears" else calibrate_cnn)(settings, args.count, args.device)


if __name__ == "__main__":
    main()
