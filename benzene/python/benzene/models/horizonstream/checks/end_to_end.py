"""HorizonStream on the board (benzene horizonstream) against PyTorch for eval streams.

Pushes the model file (export_hexmodel.py) and each stream's bundle, runs the device and scores its depth, metric
scales, camera maps and motion-averaged trajectory (runner.trajectory of the board's camera maps) against the fp32
reference outputs of the accuracy evaluation (evaluate.py ref) with its metrics (evaluate.deviation, ground truth by
evaluate.gt_metrics), so that the device rows compare directly with the recipe rows of evaluate.py table; then the
medians of the board's times over the streams: the first chunk's frames call, a later frame's frames call, and per
frame the camera and depth heads.

  python -m benzene.models.horizonstream.checks.end_to_end w8a8_tfc --samples 0 1 2
"""

from __future__ import annotations

import argparse
import glob
import json
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from benzene import board
from benzene.command_line import Indices

from ..evaluate import REF_DIR, deviation, gt_metrics, load_ref, summarize
from ..paths import BOARD_DIR, DATA_DIR, OUT_DIR, WORK
from ..prepare_bundle import write_bundle
from ..recipes import DEVICE_RECIPE
from ..runner import WINDOW, chunk_schedule, trajectory

TIMES = {"first chunk": r"frames 0\.\.\d+: ([\d.]+) ms", "later frame": r"frames (?!0\.\.)\d+\.\.\d+: ([\d.]+) ms",
         "camera head": r"camera head ([\d.]+) ms", "depth head": r"depth head ([\d.]+) ms"}


def push_model(recipe: str) -> str:
    src = WORK / "export" / f"horizonstream-{recipe}.hexmodel"
    if not src.exists():
        sys.exit(f"{src} missing: run export_hexmodel {recipe}")
    board.ssh(f"mkdir -p {BOARD_DIR}", check=True)
    board.upload([src, src.with_suffix(".tab")], f"{BOARD_DIR}/", inplace=True)
    return f"{BOARD_DIR}/{src.name}"


def run_device(model: str, sample: str, td: Path, frames: int | None = None) -> tuple[dict, str]:
    """Device outputs of a stream (its first `frames` frames) as evaluate.run_stream's dict, plus the run's log."""
    meta = write_bundle(sample, td / "bundle", frames)
    S, H, W = meta["S"], meta["H"], meta["W"]
    work = board.empty_directory("hs")
    board.ssh(f"mkdir -p {work}/out", check=True)
    board.upload(f"{td}/bundle/", f"{work}/bundle/")
    r = board.run_benzene(f"horizonstream {model} hs/bundle hs/out")
    if r.returncode:
        sys.exit(f"board run failed ({r.returncode}): {r.stdout} {r.stderr}")
    board.download(f"{work}/out/", f"{td}/out/")
    rd = lambda n: np.frombuffer((td / "out" / n).read_bytes(), np.float32).copy()  # noqa: E731
    d = torch.from_numpy(rd("depth.f32").reshape(S, H, W, 2))
    cam = torch.from_numpy(rd("cam.f32").reshape(S, min(S, WINDOW), 9))
    out = {"depth": d[..., 0], "depth_conf": d[..., 1], "metric_scale": torch.from_numpy(rd("scale.f32")),
           "cam_map": cam, "trajectory": trajectory([cam[a:b] for a, b in chunk_schedule(S)], S)}
    return out, (r.stdout + r.stderr).strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("recipe", nargs="?", default=DEVICE_RECIPE)
    parser.add_argument("--samples", nargs="+", action=Indices, default=[0])
    parser.add_argument("--save", help="write the per-stream rows and the summary to OUT_DIR/results/<name>.json")
    parser.add_argument("--frames", type=int,
                        help="only the first N frames of each stream (fp32 reference computed here on the GPU; "
                             "ground truth of those frames)")
    args = parser.parse_args()
    model = push_model(args.recipe)
    files = sorted(glob.glob(str(DATA_DIR / "cache/eval/*.pt")))
    rows, times = [], {k: [] for k in TIMES}
    for i in args.samples:
        f = files[i]
        s = torch.load(f, map_location="cpu", weights_only=False)
        with tempfile.TemporaryDirectory() as td:
            dev, log = run_device(model, f, Path(td), args.frames)
        print(log)
        for k, pattern in TIMES.items():
            times[k] += [float(v) for v in re.findall(pattern, log)]
        if args.frames:
            from ..evaluate import run_stream
            from ..runner import load_model

            n = args.frames
            s = {**s, "images": s["images"][:n], "gt_extri": s["gt_extri"][:n], "gt_depth": s["gt_depth"][:n]}
            ref = run_stream(load_model("cuda:0"), s["images"].cuda().float() / 255.0, dict(agg=None, head=None))
            torch.cuda.empty_cache()
        else:
            ref = load_ref(REF_DIR / (Path(f).stem + ".pt"))
        row = {"sample": Path(f).stem, **deviation(dev, ref), **gt_metrics(dev, s),
               **{k + "_ref": v for k, v in gt_metrics(ref, s).items()}}
        rows.append(row)
        S, H, W = dev["depth"].shape
        print(f"{Path(f).stem} ({S} frames {H}x{W}): device vs fp32 reference: depth {100 * row['dep']:.3f}% "
              f"(all {100 * row['dep_all']:.3f}%), conf {row['conf']:.4f}, metric scale {100 * row['scale']:.3f}%, "
              f"window poses rot {row['cam_rot']:.3f} deg trans {100 * row['cam_t']:.3f}%, trajectory rot "
              f"{row['rot']:.3f} deg trans {100 * row['trans']:.3f}%; GT ATE {row['ate']:.4f} m (fp32 "
              f"{row['ate_ref']:.4f}), depth AbsRel {row['absrel']:.4f} (fp32 {row['absrel_ref']:.4f})", flush=True)
    summ = summarize(rows)
    print("mean over", len(rows), "streams:", json.dumps({k: round(v, 5) for k, v in summ.items() if k != "n"}))
    print("board medians:", ", ".join(f"{k} {np.median(v):.0f} ms" for k, v in times.items() if v))
    if args.save:
        out = OUT_DIR / "results" / f"{args.save}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"summary": {**summ, "recipe": args.save}, "rows": rows}, indent=1))
        print("wrote", out)


if __name__ == "__main__":
    main()
