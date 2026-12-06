"""LoMa on the board (benzene loma) against PyTorch for evaluation pairs.

Pushes the model file (export_hexmodel; its records: export_hexmodel.RECORDS) and bundles of the pairs, runs the
device in batches and per pair compares:
  PyTorch  the device model run in PyTorch (device_model.DeviceLoMa with the exported records, DINOv2 W8A8, the
           matcher in fp16 - recipe dev+w8a8+fp16): keypoints and probabilities bit for bit, the matches (precision /
           recall; DINOv2 and the matcher are not bit-exact on the device)
  fp32     the accuracy evaluation's metrics (deviation against the fp32 reference outputs, gt_metrics against the
           ground truth), so the device row compares directly with the recipe rows of evaluate.py table; --save writes
           them (evaluate rescore <name> --seeds 5 for the 5-seed AUC)

  python -m benzene.models.loma.checks.end_to_end --pairs 0 1 2
  python -m benzene.models.loma.checks.end_to_end --all --save device_dev+w8a8+fp16
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np
import torch

from benzene import board
from benzene.command_line import Indices

from ...lightglue.bundle import read_matches
from ...lightglue.device_check import identical
from ...lightglue.evaluation import HEADER, deviation, eval_files, format_row, gt_metrics, summarize
from ..device_model import DeviceLoMa
from ..dinov2_quantization import quantized_dinov2
from ..evaluate import SETTINGS, accuracy_evaluation
from ..export_hexmodel import MODEL, RECORDS
from ..paths import BOARD_DIR
from ..prepare_bundle import read_features, write_bundle
from ..runner import load_model, load_pair, run_pair

BATCH = 20  # pairs per bundle (the board's output files: ~4 MB per pair)


def upload_model() -> str:
    src = MODEL
    board.ssh(f"mkdir -p {BOARD_DIR}", check=True)
    board.upload([src, src.with_suffix(".tab")], f"{BOARD_DIR}/", inplace=True)
    return f"{BOARD_DIR}/{src.name}"


def pixel_keypoints(positions: np.ndarray, rec: dict, i: int) -> torch.Tensor:
    """DeviceLoMa.extract's keypoints of normalized positions: size * (positions + 1) / 2 - 0.5 in fp32."""
    height, width = rec[f"image{i}"].shape[:2]
    size = torch.tensor([width, height], dtype=torch.float32)
    return size * (torch.from_numpy(positions.copy()) + 1) / 2 - 0.5


def run_device(model: str, files: list[str], td: Path) -> list[dict]:
    outs = []
    for start in range(0, len(files), BATCH):
        chunk = files[start : start + BATCH]
        write_bundle(chunk, SETTINGS, td / "bundle")
        work = board.empty_directory("lm")
        board.ssh(f"mkdir -p {work}/out", check=True)
        board.upload(f"{td}/bundle/", f"{work}/bundle/")
        r = board.run_benzene(f"loma {model} lm/bundle lm/out")
        log = (r.stdout + r.stderr).strip()
        if r.returncode:
            raise SystemExit(f"board run failed ({r.returncode}): {log}")
        out = td / f"out{start}"
        board.download(f"{work}/out/", f"{out}/")
        for p, f in enumerate(chunk):
            rec = load_pair(f)
            feats = [read_features(out / f"{p}.lm{i}") for i in (0, 1)]
            matches, match_scores = read_matches(out / f"{p}.lg")
            o = {"matches0": torch.from_numpy(matches).long(), "mscores0": torch.from_numpy(match_scores)}
            for i in (0, 1):
                o[f"kpts{i}"] = pixel_keypoints(feats[i]["positions"], rec, i)
                o[f"kpts_normalized{i}"] = torch.from_numpy(feats[i]["positions"].copy())
                o[f"scores{i}"] = torch.from_numpy(feats[i]["scores"].copy())
                o[f"desc{i}"] = torch.from_numpy(feats[i]["descriptors"].copy())
            outs.append(o)
        print(f"device: {start + len(chunk)} / {len(files)} pairs", flush=True)
    return outs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", nargs="+", action=Indices, default=[0])
    parser.add_argument("--all", action="store_true", help="every evaluation pair")
    parser.add_argument("--device-only", action="store_true", help="skip the comparison with PyTorch (no GPU)")
    parser.add_argument("--save", help="write the per-pair rows and the summary to OUT_DIR/results/<name>.json")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    model = upload_model()
    files = eval_files() if args.all else [eval_files()[i] for i in args.pairs]
    with tempfile.TemporaryDirectory() as td:
        outs = run_device(model, files, Path(td))
    if not args.device_only:
        net = load_model(device=args.device)
        records = torch.load(RECORDS, map_location="cpu")
        assert records["settings"] == SETTINGS.name, (records["settings"], SETTINGS.name)
        dinov2 = quantized_dinov2(net._descriptor.encoder.frozen_dinov2.dinov2_vitl14, "w8a8", SETTINGS, args.device,
                                  False)
        pytorch_model = DeviceLoMa(records, net, SETTINGS, args.device, dinov2)
    rows, keep = [], {}
    same = {"keypoints": 0, "probabilities": 0}
    agreement = []
    for f, o in zip(files, outs):
        rec = load_pair(f)
        if not args.device_only:
            pytorch = run_pair(pytorch_model, rec, SETTINGS, args.device, None, torch.float16)
            for i in (0, 1):
                same["keypoints"] += identical(o[f"kpts_normalized{i}"], pytorch[f"kpts_normalized{i}"])
                same["probabilities"] += identical(o[f"scores{i}"], pytorch[f"scores{i}"])
            d = deviation(o, pytorch)
            agreement.append((d["mP"], d["mR"]))
            print(f"{rec['name']}: device vs PyTorch: keypoints same pixel {100 * d['kp']:.2f}%, descriptor 1 - cos "
                  f"{d['desc']:.2e}, matches precision {100 * d['mP']:.2f}% recall {100 * d['mR']:.2f}% "
                  f"({int((o['matches0'] >= 0).sum())} vs {int((pytorch['matches0'] >= 0).sum())})", flush=True)
        rows.append({"pair": rec["name"], **deviation(o, accuracy_evaluation.load_ref(rec["name"])),
                     **gt_metrics(o, rec, eval_files().index(f))})
        keep[rec["name"]] = {key: o[key] for key in ("kpts0", "kpts1", "matches0")}
    if not args.device_only:
        print(f"bit for bit of {2 * len(files)} images: keypoints {same['keypoints']}, probabilities "
              f"{same['probabilities']}; matches vs PyTorch: precision {100 * np.mean([a[0] for a in agreement]):.2f}% "
              f"recall {100 * np.mean([a[1] for a in agreement]):.2f}%")
    s = accuracy_evaluation.save_results(args.save, rows, keep) if args.save else summarize(rows)
    print(HEADER)
    print(format_row("device dev+w8a8+fp16", s))


if __name__ == "__main__":
    main()
