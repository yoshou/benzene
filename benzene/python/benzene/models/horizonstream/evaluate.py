"""Fidelity of HorizonStream quantization recipes against the fp32 reference, plus ground-truth metrics.

  python -m benzene.models.horizonstream.evaluate ref
      # fp32 reference outputs of the eval streams (OUT_DIR/ref)
  python -m benzene.models.horizonstream.evaluate run fp16 w8a8_tfc ...
      # recipes -> OUT_DIR/results/<recipe>.json
  python -m benzene.models.horizonstream.evaluate table

Deviation from the reference (per stream, then averaged):
  dep      mean |d / d_ref - 1| over the pixels whose reference depth confidence is in the stream's upper half
  dep_all  the same over all pixels
  conf     mean |log c - log c_ref| of the depth confidence
  scale    mean |s / s_ref - 1| of the chunks' metric scales
  cam_rot  mean rotation angle between the camera head's window poses and the reference's [deg] (every frame's
           WINDOW poses)
  cam_t    mean |t - t_ref| / mean |t_ref| of those poses' translations
  rot      mean rotation angle between the trajectories' cameras [deg] (online motion averaging, runner.trajectory)
  trans    mean |C - C_ref| of the trajectories' camera centres / the reference trajectory's length
Ground truth:
  ate      RMSE of the camera centres against the motion-capture ones after a rigid alignment [m] (the metric scale is
           the model's)
  absrel / d1  metric depth against the TUM depth maps (no rescaling): mean |d - g| / g, share of
           max(d / g, g / d) < 1.25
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


def extrinsics(pose_enc: torch.Tensor, hw) -> torch.Tensor:
    """World-to-camera [..., 3, 4] of absT_quaR_FoV encodings [..., 9] (the checkout's pose_encoding_to_extri_intri,
    in float64 on the CPU)."""
    from horizonstream.utils.vendor.models.components.utils.pose_enc import pose_encoding_to_extri_intri

    flat = pose_enc.reshape(1, -1, 9).double().cpu()
    return pose_encoding_to_extri_intri(flat, image_size_hw=hw)[0][0].reshape(*pose_enc.shape[:-1], 3, 4)


def rot_angle(Ra: torch.Tensor, Rb: torch.Tensor) -> torch.Tensor:
    c = ((Ra.transpose(-1, -2) @ Rb).diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2
    return torch.rad2deg(torch.arccos(c.clamp(-1, 1)))


def centres(e: torch.Tensor) -> torch.Tensor:
    return -(e[..., :3, :3].transpose(-1, -2) @ e[..., :3, 3:])[..., 0]


def deviation(q: dict, r: dict) -> dict:
    hw = r["depth"].shape[-2:]
    m = r["depth_conf"] >= r["depth_conf"].flatten().median()
    rel = (q["depth"] / r["depth"] - 1).abs()
    eq, er = extrinsics(q["cam_map"], hw), extrinsics(r["cam_map"], hw)
    tq, tr = q["cam_map"][..., :3].double(), r["cam_map"][..., :3].double()
    Tq, Tr = extrinsics(q["trajectory"], hw), extrinsics(r["trajectory"], hw)
    Cq, Cr = centres(Tq), centres(Tr)
    length = (Cr[1:] - Cr[:-1]).norm(dim=-1).sum().clamp_min(1e-9)
    return {"dep": rel[m].mean().item(), "dep_all": rel.mean().item(),
            "conf": (q["depth_conf"].log() - r["depth_conf"].log()).abs().mean().item(),
            "scale": (q["metric_scale"] / r["metric_scale"] - 1).abs().mean().item(),
            "cam_rot": rot_angle(eq[..., :3], er[..., :3]).mean().item(),
            "cam_t": ((tq - tr).norm(dim=-1).mean() / tr.norm(dim=-1).mean()).item(),
            "rot": rot_angle(Tq[..., :3], Tr[..., :3]).mean().item(),
            "trans": ((Cq - Cr).norm(dim=-1).mean() / length).item()}


def rigid_alignment(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """R, t minimizing |R src + t - dst| (Kabsch)."""
    ms, md = src.mean(0), dst.mean(0)
    U, _, Vt = np.linalg.svd((dst - md).T @ (src - ms))
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    return R, md - R @ ms


def gt_metrics(p: dict, s: dict) -> dict:
    C = centres(extrinsics(p["trajectory"], p["depth"].shape[-2:])).numpy()
    Cg = centres(s["gt_extri"].double()).numpy()
    R, t = rigid_alignment(C, Cg)
    ate = float(np.sqrt((np.linalg.norm(C @ R.T + t - Cg, axis=1) ** 2).mean()))
    g = s["gt_depth"].float()
    v = (g > 0.1) & (g < 10)
    d = p["depth"][v]
    return {"ate": ate, "absrel": ((d - g[v]).abs() / g[v]).mean().item(),
            "d1": (torch.maximum(d / g[v], g[v] / d) < 1.25).float().mean().item()}


def run_stream(model, x: torch.Tensor, prec: dict) -> dict:
    from .runner import predict, trajectory

    p = predict(model, x, agg=prec["agg"], head=prec["head"])
    out = {k: p[k] for k in ("depth", "depth_conf", "metric_scale", "cam_map")}
    out["trajectory"] = trajectory(p["chunk_cam_maps"], x.shape[0])
    return out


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
        p = run_stream(model, load_sample(f, args.device)["x"], dict(agg=None, head=None))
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


KEYS = ["dep", "dep_all", "conf", "scale", "cam_rot", "cam_t", "rot", "trans", "ate", "ate_ref", "absrel",
        "absrel_ref", "d1", "d1_ref"]


def summarize(rows: list[dict]) -> dict:
    out = {"n": len(rows)}
    for k in KEYS:
        v = [r[k] for r in rows if k in r]
        out[k] = float(np.mean(v)) if v else float("nan")
    for k in ("dep", "rot"):
        out[k + "_p95"] = float(np.percentile([r[k] for r in rows], 95))
    return out


HEADER = (f"{'recipe':12s} {'n':>3s} {'dep%':>6s} {'p95':>6s} {'all%':>6s} {'conf':>6s} {'scale%':>6s} "
          f"{'camrot':>6s} {'cam_t%':>6s} {'rot':>6s} {'p95':>6s} {'trans%':>6s} | {'ate':>6s} {'(ref)':>6s} "
          f"{'absrel':>6s} {'(ref)':>6s} {'d1':>6s} {'(ref)':>6s}")


def format_row(s: dict) -> str:
    return (f"{s['recipe']:12s} {s['n']:3d} {100 * s['dep']:6.3f} {100 * s['dep_p95']:6.3f} {100 * s['dep_all']:6.3f} "
            f"{s['conf']:6.4f} {100 * s['scale']:6.3f} {s['cam_rot']:6.3f} {100 * s['cam_t']:6.3f} {s['rot']:6.3f} "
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
