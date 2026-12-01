"""RoMa v2 on the board (benzene romav2) against PyTorch for evaluation pairs.

Pushes the model file (export_hexmodel: the device recipe, its CNN records beside it) and a bundle per pair, runs the
device with --keep and compares its stages with PyTorch (--light: without --keep, the coarse warp, the refined warp and
the outputs only, the fine maps from the device model, which the device's equal bit for bit):
  features  DINOv3's block 11 | 17 features of A and B: relative RMS error against the recipe's W8A8 network
  matched   the matcher's outputs m_A, m_B: relative RMS error
  coarse    the coarse warp at a quarter of the resolution: mean end-point error [pixels at that scale] over the cells
            whose PyTorch overlap is at least 0.5, and the mean |overlap logit difference|
  fine      the VGG codes of A and B against the device model (device_cnn.DeviceCnn): share of equal codes, max |d|
  refined   the refiners from the device's coarse warp in the device model: the share of the device's warp and
            confidence values equal bit for bit, the final warp's mean end-point error [pixels] over the confident
            pixels and the mean |overlap logit difference|
and against the fp32 reference and the ground truth as evaluate.py scores a recipe (the device row compares with the
recipe rows of evaluate.py table; --save writes it as results/<name>.json).

  python -m benzene.models.romav2.checks.end_to_end --pairs 0 1 2 --repeat 2   # times: the second run's
  python -m benzene.models.romav2.checks.end_to_end --all --light --save device_w8a8_dev
"""

from __future__ import annotations

import argparse
import re
import tempfile
from pathlib import Path

import numpy as np
import torch

from benzene import board
from benzene.command_line import Indices

from ...lightglue.evaluation import eval_files, gt_metrics
from ..device_cnn import DeviceCnn
from ..evaluate import HEADER, SETTINGS, deviation, format_row, parse_settings, ref_dir, save_results, summarize
from ..network import SCALES, load_network
from ..paths import BOARD_DIR, WORK
from ..prepare_bundle import write_bundle
from ..recipes import load_recipe
from ..runner import load_pair, network_codes, network_image, outputs


def model_path(recipe: str) -> Path:
    return WORK / "export" / f"romav2-{recipe}.hexmodel"


def upload_model(recipe: str) -> str:
    src = model_path(recipe)
    if not src.exists():
        raise SystemExit(f"{src}: python -m benzene.models.romav2.export_hexmodel {recipe}")
    board.ssh(f"mkdir -p {BOARD_DIR}", check=True)
    board.upload([src, src.with_suffix(".tab")], f"{BOARD_DIR}/", inplace=True)
    return f"{BOARD_DIR}/{src.name}"


def read(path: Path, dtype, shape) -> torch.Tensor:
    values = np.fromfile(path, dtype).reshape(shape)
    return torch.from_numpy(values.astype(np.float32 if dtype == np.float16 else dtype))


def run_device(model: str, rec: dict, settings, td: Path, keep: bool = True, repeat: int = 1) -> tuple[dict, str]:
    """The device's outputs of a pair (keep: also its stages') and its log (repeat > 1: the last run's)."""
    write_bundle(rec, settings, td / "bundle")
    work = board.empty_directory("rv")
    board.ssh(f"mkdir -p {work}/out", check=True)
    board.upload(f"{td}/bundle/", f"{work}/bundle/")
    r = board.run_benzene(f"romav2 {model} rv/bundle rv/out{' --keep' if keep else ''} --repeat {repeat}")
    log = (r.stdout + r.stderr).strip()
    if r.returncode:
        raise SystemExit(f"board run failed ({r.returncode}): {log}")
    if repeat > 1:
        log = log[log.index(f"run {repeat - 1}\n"):]
    out = td / "out"
    board.download(f"{work}/out/", f"{out}/")
    H, W = settings.size
    o = {"coarse": read(out / "coarse.f32", np.float32, (H // 4, W // 4, 3)),
         "warp": read(out / "warp.f32", np.float32, (H, W, 2)),
         "confidence": read(out / "confidence.f32", np.float32, (H, W, 4))}
    if not keep:
        return o, log
    P = (H // 16) * (W // 16)
    o.update({f"features{i}": read(out / f"features_{c}.f16", np.float16, (P, 2048)) for i, c in enumerate("ab")})
    o["matched"] = read(out / "matched.f16", np.float16, (2, P, 1024))
    sizes = [(64, H, W), (128, H // 2, W // 2), (256, H // 4, W // 4)]
    for i, c in enumerate("ab"):
        raw = np.fromfile(out / f"maps_{c}.u8", np.uint8)
        maps, at = {}, 0
        for scale, (channels, h, w) in zip((1, 2, 4), sizes):
            maps[scale] = torch.from_numpy(raw[at : at + h * w * channels].reshape(h, w, channels).copy()).permute(
                2, 0, 1).float()
            at += h * w * channels
        o[f"fine{i}"] = maps
    return o, log


@torch.inference_mode()
def pytorch_stages(net, rec: dict, settings) -> dict:
    images = [network_image(rec[f"rgb{i}"].numpy(), settings).to(net.device) for i in (0, 1)]
    f_A, f_B = net.features(images[0]), net.features(images[1])
    warp, overlap, inner = net.matcher(f_A, f_B, settings.size)
    P = f_A[0].shape[1] * f_A[0].shape[2]
    return {"features0": torch.cat(f_A, -1).reshape(P, 2048).cpu(),
            "features1": torch.cat(f_B, -1).reshape(P, 2048).cpu(),
            "matched": torch.stack([inner["m_A"].reshape(P, -1), inner["m_B"].reshape(P, -1)]).cpu(),
            "coarse": torch.cat([warp, overlap], -1)[0].cpu()}


@torch.inference_mode()
def refined_from(cnn: DeviceCnn, fine: list[dict], coarse: torch.Tensor, settings) -> tuple[torch.Tensor, torch.Tensor]:
    """The device model's refiners from a coarse warp [H/4, W/4, 3] and fine maps -> warp, confidence (CPU)."""
    from ...loma.device_model import bilinear

    device = cnn.device
    warp, confidence = coarse[..., :2].to(device), coarse[..., 2:].to(device)
    H, W = settings.size
    for scale in SCALES:
        size = (H // scale, W // scale)
        if tuple(warp.shape[:2]) != size:
            warp = bilinear(warp.permute(2, 0, 1), size).permute(1, 2, 0)
            confidence = bilinear(confidence.permute(2, 0, 1), size).permute(1, 2, 0)
        warp, confidence = cnn.refine(scale, fine[0][scale].to(device), fine[1][scale].to(device), warp, confidence,
                                      settings.size)
    return warp.cpu(), confidence.cpu()


def bit_equal(a: torch.Tensor, b: torch.Tensor) -> float:
    """The share of equal fp32 values, bit for bit."""
    return float((a.contiguous().view(torch.int32) == b.contiguous().view(torch.int32)).float().mean())


def relative_rms(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).pow(2).mean().sqrt() / b.pow(2).mean().sqrt())


def warp_deviation(o_warp, o_logit, r_warp, r_logit) -> tuple[float, float]:
    h, w = r_warp.shape[:2]
    certain = r_logit.sigmoid() >= 0.5
    error = ((o_warp - r_warp) * torch.tensor([w / 2, h / 2])).norm(dim=-1)
    return float(error[certain].mean()) if certain.any() else float("nan"), float((o_logit - r_logit).abs().mean())


TIMES = re.compile(r"romav2 (features [AB]|match|fine [AB]|refine): ([\d.]+) ms")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", nargs="+", action=Indices, default=[0])
    parser.add_argument("--all", action="store_true", help="every evaluation pair")
    parser.add_argument("--recipe", default="w8a8_dev")
    parser.add_argument("--settings", default=None)
    parser.add_argument("--save", help="write the device's rows and summary to results/<name>.json")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--light", action="store_true",
                        help="no stage outputs from the device: the coarse warp, the refined warp, the outputs")
    parser.add_argument("--repeat", type=int, default=1, help="runs of each pair on the device (times: the last's)")
    args = parser.parse_args()
    settings = parse_settings(args.settings) if args.settings else SETTINGS
    model = upload_model(args.recipe)
    device_model = load_recipe(args.recipe, settings, args.device, verbose=False)
    records = torch.load(model_path(args.recipe).with_suffix(".records.pt"))
    cnn = DeviceCnn(records, device_model.net, args.device)
    fp32_net = load_network(args.device)
    files = eval_files()
    indices = range(len(files)) if args.all else args.pairs
    rows, keep, times = [], {}, {}
    for index in indices:
        rec = load_pair(files[index])
        with tempfile.TemporaryDirectory() as td:
            o, log = run_device(model, rec, settings, Path(td), keep=not args.light, repeat=args.repeat)
        for stage, ms in TIMES.findall(log):
            times.setdefault(stage, []).append(float(ms))
        for name, net in (("PyTorch " + args.recipe, device_model.net), ("fp32", fp32_net)):
            r = pytorch_stages(net, rec, settings)
            epe, overlap = warp_deviation(o["coarse"][..., :2], o["coarse"][..., 2], r["coarse"][..., :2],
                                          r["coarse"][..., 2])
            stages = "" if args.light else (
                f"features rel. RMS A {relative_rms(o['features0'], r['features0']):.4f} B "
                f"{relative_rms(o['features1'], r['features1']):.4f}, matched "
                f"{relative_rms(o['matched'], r['matched']):.4f}, ")
            print(f"{rec['name']}: device vs {name}: {stages}coarse warp {epe:.3f} px (1/4), overlap logit |d| "
                  f"{overlap:.3f}", flush=True)
        fine = []
        for i in (0, 1):
            expected = cnn.fine_features(network_codes(rec[f"rgb{i}"].numpy(), settings))
            if args.light:
                fine.append({s: expected[s].cpu() for s in (1, 2, 4)})
                continue
            same = [float((o[f"fine{i}"][s] == expected[s].cpu()).float().mean()) for s in (1, 2, 4)]
            largest = max(float((o[f"fine{i}"][s] - expected[s].cpu()).abs().max()) for s in (1, 2, 4))
            print(f"  fine {'AB'[i]}: equal codes {', '.join(f'{100 * v:.4f}%' for v in same)} (1, 1/2, 1/4), max |d| "
                  f"{largest:.0f}", flush=True)
            fine.append(o[f"fine{i}"])
        warp, confidence = refined_from(cnn, fine, o["coarse"], settings)
        epe, overlap = warp_deviation(o["warp"], o["confidence"][..., 0], warp, confidence[..., 0])
        same_warp, same_confidence = bit_equal(o["warp"], warp), bit_equal(o["confidence"], confidence)
        print(f"  refined (device model from the device's coarse warp): bit for bit warp {100 * same_warp:.4f}%, "
              f"confidence {100 * same_confidence:.4f}%; warp {epe:.4f} px, overlap logit |d| {overlap:.4f}",
              flush=True)
        out = outputs(rec, o["warp"], o["confidence"], settings, index)
        reference = torch.load(ref_dir(settings) / f"{rec['name']}.pt")
        rows.append({"pair": rec["name"], **deviation(out, reference, settings.size), **gt_metrics(out, rec, index)})
        keep[rec["name"]] = {key: out[key] for key in ("kpts0", "kpts1", "matches0")}
    print("device means (ms): " + ", ".join(f"{stage} {np.mean(v):.1f}" for stage, v in sorted(times.items())))
    s = save_results(args.save, rows, keep) if args.save else summarize(rows)
    print(HEADER)
    print(format_row(f"device {args.recipe}", s))


if __name__ == "__main__":
    main()
