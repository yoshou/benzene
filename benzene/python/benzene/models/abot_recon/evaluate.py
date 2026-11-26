"""Fidelity of ABot-Recon quantization recipes against the fp32 reference, plus ground-truth metrics.

  python -m benzene.models.abot_recon.evaluate ref
      # fp32 reference outputs of the eval streams (OUT_DIR/ref)
  python -m benzene.models.abot_recon.evaluate run fp16 w8a8_tfh ...
      # recipes -> OUT_DIR/results/<recipe>.json
  python -m benzene.models.abot_recon.evaluate table

Deviation from the reference (per stream, then averaged):
  dep      mean |z / z_ref - 1| of the local point maps' depth over the pixels whose reference confidence is in the
           stream's upper half
  dep_all  the same over all pixels
  conf     mean |c - c_ref| of the confidence
  rel_rot  mean rotation angle between the adjacent poses and the reference's [deg]
  rel_t    mean |t - t_ref| / mean |t_ref| of their translations
  rot      mean rotation angle between the trajectories' cameras [deg] (the composed adjacent poses)
  trans    mean |C - C_ref| of the trajectories' camera centres / the reference trajectory's length
Ground truth (the network's scale is not metric):
  ate      RMSE of the camera centres against the motion-capture ones after a similarity alignment [m]
  absrel / d1  depth against the TUM depth maps after one scale per stream (the median ratio): mean |d - g| / g,
           share of max(d / g, g / d) < 1.25
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from .paths import DATA_DIR, OUT_DIR

REF_DIR = OUT_DIR / "ref"
RES_DIR = OUT_DIR / "results"


def eval_files(count: int | None) -> list[str]:
    files = sorted(glob.glob(str(DATA_DIR / "cache/eval/*.pt")))
    return files[:count] if count else files


def rot_angle(Ra: torch.Tensor, Rb: torch.Tensor) -> torch.Tensor:
    c = ((Ra.transpose(-1, -2) @ Rb).diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2
    return torch.rad2deg(torch.arccos(c.clamp(-1, 1)))


def deviation(q: dict, r: dict) -> dict:
    z, z_ref = q["points"][..., 2], r["points"][..., 2]
    m = r["confidence"] >= r["confidence"].flatten().median()
    rel = (z / z_ref - 1).abs()
    Rq, Rr = q["relative"][:, :3, :3].double(), r["relative"][:, :3, :3].double()
    tq, tr = q["relative"][:, :3, 3].double(), r["relative"][:, :3, 3].double()
    Pq, Pr = q["poses"].double(), r["poses"].double()
    Cq, Cr = Pq[:, :3, 3], Pr[:, :3, 3]
    length = (Cr[1:] - Cr[:-1]).norm(dim=-1).sum().clamp_min(1e-9)
    return {"dep": rel[m].mean().item(), "dep_all": rel.mean().item(),
            "conf": (q["confidence"] - r["confidence"]).abs().mean().item(),
            "rel_rot": rot_angle(Rq[1:], Rr[1:]).mean().item(),
            "rel_t": ((tq[1:] - tr[1:]).norm(dim=-1).mean() / tr[1:].norm(dim=-1).mean()).item(),
            "rot": rot_angle(Pq[:, :3, :3], Pr[:, :3, :3]).mean().item(),
            "trans": ((Cq - Cr).norm(dim=-1).mean() / length).item()}


def similarity_alignment(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """s, R, t minimizing |s R src + t - dst| (Umeyama)."""
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    U, S, Vt = np.linalg.svd(b.T @ a / len(src))
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    s = float(np.trace(np.diag(S) @ D) / (a**2).sum(1).mean())
    return s, R, md - s * R @ ms


def gt_metrics(p: dict, s: dict) -> dict:
    C = p["poses"][:, :3, 3].double().numpy()
    e = s["gt_extri"].double()
    Cg = (-(e[:, :3, :3].transpose(-1, -2) @ e[:, :3, 3:])[..., 0]).numpy()
    scale, R, t = similarity_alignment(C, Cg)
    ate = float(np.sqrt((np.linalg.norm(scale * C @ R.T + t - Cg, axis=1) ** 2).mean()))
    g = s["gt_depth"].float()
    v = (g > 0.1) & (g < 10)
    d = p["points"][..., 2][v]
    d = d * (g[v] / d).median()
    return {"ate": ate, "absrel": ((d - g[v]).abs() / g[v]).mean().item(),
            "d1": (torch.maximum(d / g[v], g[v] / d) < 1.25).float().mean().item()}


def run_stream(model, x: torch.Tensor, prec: dict) -> dict:
    from .runner import predict

    p = predict(model, x, trunk=prec["trunk"], head=prec["head"])
    return {k: p[k] for k in ("points", "confidence", "poses", "relative")}


def load_ref(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=False)


def command_reference(args) -> None:
    from .runner import load_model, load_sample

    REF_DIR.mkdir(parents=True, exist_ok=True)
    model = load_model(args.device)
    files = eval_files(args.count)
    if args.shard:
        k, n = map(int, args.shard.split("/"))
        files = [f for i, f in enumerate(files) if i % n == k]
    for f in files:
        out = REF_DIR / (Path(f).stem + ".pt")
        if out.exists():
            continue
        t0 = time.time()
        p = run_stream(model, load_sample(f, args.device)["x"], dict(trunk=None, head=None))
        tmp = out.with_suffix(f".tmp{os.getpid()}")
        torch.save(p, tmp)
        os.replace(tmp, out)
        print(f"{out.name} {time.time() - t0:.0f}s", flush=True)


def command_run(args) -> None:
    from .recipes import RECIPES, apply_recipe
    from .runner import load_model, load_sample

    RES_DIR.mkdir(parents=True, exist_ok=True)
    for recipe in args.recipes:
        prec = RECIPES[recipe][0]
        model = load_model(args.device)
        info = apply_recipe(model, recipe)
        rows, t0 = [], time.time()
        for f in eval_files(args.count):
            s = load_sample(f, args.device)
            p = run_stream(model, s["x"], prec)
            r = load_ref(REF_DIR / (Path(f).stem + ".pt"))
            rows.append({"sample": Path(f).stem, **deviation(p, r), **gt_metrics(p, s),
                         **{k + "_ref": v for k, v in gt_metrics(r, s).items()}})
            print(f"[{recipe}] {time.strftime('%H:%M:%S')} {rows[-1]['sample']}", flush=True)
        summ = summarize(rows)
        summ.update(recipe=recipe, eval_seconds=time.time() - t0, **info)
        (RES_DIR / f"{recipe}.json").write_text(json.dumps({"summary": summ, "rows": rows}, indent=1))
        print(HEADER)
        print(format_row(summ), flush=True)
        del model
        torch.cuda.empty_cache()


KEYS = ["dep", "dep_all", "conf", "rel_rot", "rel_t", "rot", "trans", "ate", "ate_ref", "absrel", "absrel_ref", "d1",
        "d1_ref"]


def summarize(rows: list[dict]) -> dict:
    out = {"n": len(rows)}
    for k in KEYS:
        v = [r[k] for r in rows if k in r]
        out[k] = float(np.mean(v)) if v else float("nan")
    for k in ("dep", "rot"):
        out[k + "_p95"] = float(np.percentile([r[k] for r in rows], 95))
    return out


HEADER = (f"{'recipe':14s} {'n':>3s} {'dep%':>6s} {'p95':>6s} {'all%':>6s} {'conf':>6s} {'relrot':>6s} "
          f"{'rel_t%':>6s} {'rot':>6s} {'p95':>6s} {'trans%':>6s} | {'ate':>6s} {'(ref)':>6s} {'absrel':>6s} "
          f"{'(ref)':>6s} {'d1':>6s} {'(ref)':>6s}")


def format_row(s: dict) -> str:
    return (f"{s['recipe']:14s} {s['n']:3d} {100 * s['dep']:6.3f} {100 * s['dep_p95']:6.3f} "
            f"{100 * s['dep_all']:6.3f} {s['conf']:6.4f} {s['rel_rot']:6.3f} {100 * s['rel_t']:6.3f} {s['rot']:6.3f} "
            f"{s['rot_p95']:6.3f} {100 * s['trans']:6.3f} | {s['ate']:6.4f} {s['ate_ref']:6.4f} {s['absrel']:6.4f} "
            f"{s['absrel_ref']:6.4f} {s['d1']:6.4f} {s['d1_ref']:6.4f}")


def command_table(args) -> None:
    print(HEADER)
    for f in sorted(RES_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime):
        print(format_row(json.loads(f.read_text())["summary"]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["ref", "run", "table"])
    parser.add_argument("recipes", nargs="*")
    parser.add_argument("--count", type=int, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--shard", default=None, help="k/n: ref only for samples with index %% n == k")
    args = parser.parse_args()
    {"ref": command_reference, "run": command_run, "table": command_table}[args.command](args)
    sys.stdout.flush()
    os._exit(0)  # skip ROCm teardown (it can segfault after all work is saved)


if __name__ == "__main__":
    main()
