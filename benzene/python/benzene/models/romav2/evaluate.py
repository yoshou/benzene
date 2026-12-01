"""Accuracy of RoMa v2 recipes on the evaluation pairs (benzene.models.lightglue.prepare_data --split eval, with their
colour images) against the fp32 reference and the ground truth.

A recipe is "<name>[:<settings>]": name a recipe of recipes.RECIPES (fp32: the reference network; bf16: RoMa's own
precision; ...), settings a runner.Settings name (<H>x<W>-<torch|pil>-m<matches>), by default SETTINGS. A recipe's
deviation columns compare with the fp32 reference of its settings (ref/<settings>/).

Deviation from the fp32 reference (per pair, then averaged):
  epe    mean end-point error of the warp [pixels of the network resolution] over the pixels whose reference overlap is
         at least 0.5
  >1px   share of those pixels with an error above one pixel [%]
  ovl    mean |overlap - reference overlap| over all pixels (x 100)
Against the ground truth (benzene.models.lightglue.evaluation.gt_metrics of the sampled matches; the pair's index seeds
the sampling and RANSAC): prec (symmetric epipolar distance < 5e-4), AUC@5/10/20 of the relative pose, nm.

  python -m benzene.models.romav2.evaluate ref [--settings 640x640-pil-m5000]
  python -m benzene.models.romav2.evaluate run fp16 w8a8 ... [--count N] [--device cuda:1]
  python -m benzene.models.romav2.evaluate rescore <name>|ref --seeds 5   (ref: the fp32 reference of the settings)
  python -m benzene.models.romav2.evaluate table
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import torch

from ..lightglue.evaluation import eval_files, gt_metrics
from ..lightglue.geometry import pose_auc
from .paths import OUT_DIR
from .runner import Settings, load_pair, run_pair

SETTINGS = Settings((640, 640), "pil", 5000)  # RoMa v2's "base" resolution, the device's uint8 input
RESULTS_DIR = OUT_DIR / "results"
OUTS_DIR = OUT_DIR / "outs"
CERTAIN = 0.5


def parse_settings(name: str) -> Settings:
    m = re.fullmatch(r"(\d+)x(\d+)-(torch|pil)-m(\d+)", name)
    if m is None:
        raise ValueError(f"settings {name!r}: <H>x<W>-<torch|pil>-m<matches>")
    return Settings((int(m.group(1)), int(m.group(2))), m.group(3), int(m.group(4)))


def parse_recipe(recipe: str) -> tuple[str, Settings]:
    name, _, settings = recipe.partition(":")
    return name, parse_settings(settings) if settings else SETTINGS


def ref_dir(settings: Settings) -> Path:
    return OUT_DIR / "ref" / settings.name


def deviation(o: dict, r: dict, size: tuple[int, int]) -> dict:
    H, W = size
    scale = torch.tensor([W / 2, H / 2])
    error = ((o["warp"] - r["warp"]) * scale).norm(dim=-1)
    certain = r["overlap"].float() >= CERTAIN
    e = error[certain]
    return {"epe": float(e.mean()) if len(e) else float("nan"),
            "out1": float((e > 1).float().mean()) if len(e) else float("nan"),
            "ovl": float((o["overlap"].float() - r["overlap"].float()).abs().mean())}


def summarize(rows: list[dict]) -> dict:
    s = {k: float(np.nanmean([r[k] for r in rows])) for k in ("epe", "out1", "ovl", "nm", "prec") if k in rows[0]}
    s.update(zip(("auc5", "auc10", "auc20"), pose_auc([r["err"] for r in rows])))
    s["n"] = len(rows)
    return s


HEADER = (f"{'recipe':40s} {'n':>4s} {'epe':>7s} {'>1px%':>6s} {'ovl':>6s} | {'nm':>6s} {'prec%':>6s} {'auc5':>6s} "
          f"{'auc10':>6s} {'auc20':>6s}")


def format_row(name: str, s: dict) -> str:
    dv = f"{s['epe']:7.3f} {100 * s['out1']:6.2f} {100 * s['ovl']:6.3f}" if "epe" in s else " " * 21
    return (f"{name:40s} {s['n']:4d} {dv} | {s['nm']:6.0f} {100 * s['prec']:6.2f} {100 * s['auc5']:6.2f} "
            f"{100 * s['auc10']:6.2f} {100 * s['auc20']:6.2f}")


def recipe_runner(recipe: str, device: str):
    """The function running one pair (rec, seed) with a recipe."""
    from .recipes import load_recipe

    name, settings = parse_recipe(recipe)
    net = load_recipe(name, settings, device)
    if callable(getattr(net, "run_pair", None)):  # a device model with its own arithmetic
        return settings, lambda rec, seed: net.run_pair(rec, settings, seed)
    return settings, lambda rec, seed: run_pair(net, rec, settings, seed)


def make_ref(settings: Settings, count: int | None, device: str) -> None:
    _, run = recipe_runner(f"fp32:{settings.name}", device)
    out_dir = ref_dir(settings)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    t0 = time.time()
    for k, f in enumerate(eval_files(count)):
        rec = load_pair(f)
        o = run(rec, k)
        torch.save({"warp": o["warp"], "overlap": o["overlap"].half(), "kpts0": o["kpts0"], "kpts1": o["kpts1"],
                    "matches0": o["matches0"]}, out_dir / f"{rec['name']}.pt")
        rows.append({"pair": rec["name"], **gt_metrics(o, rec, k)})
    s = summarize(rows)
    (out_dir / "summary.json").write_text(json.dumps({"summary": s, "rows": rows}, indent=1))
    print(HEADER)
    print(format_row(f"fp32 (reference) {settings.name}", s), f"({time.time() - t0:.0f}s)", flush=True)


def save_results(name: str, rows: list[dict], outs: dict | None) -> dict:
    s = summarize(rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / f"{name}.json").write_text(json.dumps({"summary": {**s, "recipe": name}, "rows": rows}, indent=1))
    if outs is not None:
        OUTS_DIR.mkdir(parents=True, exist_ok=True)
        torch.save(outs, OUTS_DIR / f"{name}.pt")
    return s


def evaluate_outputs(name: str, settings: Settings, produce, count: int | None) -> dict:
    """Rows of the pairs' outputs produce(rec, k) against the reference of settings and the ground truth."""
    rows, outs = [], {}
    for k, f in enumerate(eval_files(count)):
        rec = load_pair(f)
        o = produce(rec, k)
        r = torch.load(ref_dir(settings) / f"{rec['name']}.pt")
        rows.append({"pair": rec["name"], **deviation(o, r, settings.size), **gt_metrics(o, rec, k)})
        outs[rec["name"]] = {key: o[key] for key in ("kpts0", "kpts1", "matches0")}
    return save_results(name, rows, outs)


def run(recipe: str, count: int | None, device: str) -> dict:
    t0 = time.time()
    settings, produce = recipe_runner(recipe, device)
    s = evaluate_outputs(recipe, settings, produce, count)
    print(format_row(recipe, s), f"({time.time() - t0:.0f}s)", flush=True)
    return s


def rescore(names: list[str], seeds: int) -> None:
    files = {Path(f).stem: (k, f) for k, f in enumerate(eval_files())}
    for name in names:
        if name == "ref":
            directory = ref_dir(SETTINGS)
            summary = directory / "summary.json"
            rows = []
            for row in json.loads(summary.read_text())["rows"]:
                k, f = files[row["pair"]]
                o = torch.load(directory / f"{row['pair']}.pt")
                rows.append({**row, **gt_metrics(o, load_pair(f), k, seeds)})
            s = summarize(rows)
            summary.write_text(json.dumps({"summary": s, "rows": rows}, indent=1))
            print(format_row(f"fp32 (reference) {SETTINGS.name}", s), flush=True)
            continue
        outs = torch.load(OUTS_DIR / f"{name}.pt")
        res = RESULTS_DIR / f"{name}.json"
        old = {r["pair"]: r for r in json.loads(res.read_text())["rows"]} if res.exists() else {}
        rows = []
        for pair, o in outs.items():
            k, f = files[pair]
            rows.append({**old.get(pair, {"pair": pair}), **gt_metrics(o, load_pair(f), k, seeds)})
        print(format_row(name, save_results(name, rows, None)), flush=True)


def table() -> None:
    print(HEADER)
    for summary in sorted((OUT_DIR / "ref").glob("*/summary.json")):
        print(format_row(f"fp32 (reference) {summary.parent.name}", json.loads(summary.read_text())["summary"]))
    for p in sorted(RESULTS_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime):
        print(format_row(p.stem, json.loads(p.read_text())["summary"]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["ref", "run", "rescore", "table"])
    parser.add_argument("recipes", nargs="*")
    parser.add_argument("--settings", default=None)
    parser.add_argument("--count", type=int, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seeds", type=int, default=1, help="rescore: median pose error over this many RANSAC seeds")
    args = parser.parse_args()
    if args.command == "ref":
        make_ref(parse_settings(args.settings) if args.settings else SETTINGS, args.count, args.device)
    elif args.command == "run":
        print(HEADER, flush=True)
        for r in args.recipes:
            run(r, args.count, args.device)
    elif args.command == "rescore":
        rescore(args.recipes, args.seeds)
    else:
        table()


if __name__ == "__main__":
    main()
