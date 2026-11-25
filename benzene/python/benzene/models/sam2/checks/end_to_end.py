"""SAM 2.1 on the board (benzene sam2) against PyTorch for DAVIS 2017 val sequences.

Pushes the model file (export_hexmodel.py) and each sequence's bundle (prepare_bundle.py), runs the device tracking from
the first frame's prompts and scores its low-res mask logits as evaluate.py scores a recipe (DAVIS J / F, the masks'
IoU and flipped pixels against the fp32 reference outputs of evaluate.py ref), so that the device rows compare directly
with the recipe rows of evaluate.py table. With --steps N also the device's calls on the first N frames against the
PyTorch components (network.py) replayed on the device's own inputs: per call its outputs' relative error.

  python -m benzene.models.sam2.checks.end_to_end --samples 0-29 --save device
  python -m benzene.models.sam2.checks.end_to_end --samples 1 --steps 4
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from benzene import board
from benzene.command_line import Indices

from .. import network
from ..evaluate import HEADER, eval_files, format_row, load_ref, score, summarize
from ..paths import BOARD_DIR, OUT_DIR, WORK
from ..prepare_bundle import write_bundle
from ..recipes import DEVICE_RECIPE
from ..runner import PROMPTS, VideoPrompt, load_predictor, load_sample


def push_model(recipe: str) -> str:
    src = WORK / "export" / f"sam2-{recipe}.hexmodel"
    if not src.exists():
        sys.exit(f"{src} missing: run export_hexmodel {recipe}")
    board.ssh(f"mkdir -p {BOARD_DIR}", check=True)
    board.upload([src, src.with_suffix(".tab")], f"{BOARD_DIR}/", inplace=True)
    return f"{BOARD_DIR}/{src.name}"


def run_device(model: str, sample: str, prompt: str | list[VideoPrompt], td: Path, steps: int) -> tuple[dict, str]:
    """The device's outputs of a sequence (benzene sam2's files as tensors) for its prompts (prepare_bundle's) and the
    run's log."""
    write_bundle(sample, td / "bundle", prompt)
    work = board.empty_directory("s2")
    board.upload(f"{td}/bundle/", f"{work}/bundle/")
    r = board.run_benzene(f"sam2 {model} {work}/bundle {work}/out" + (f" --steps {steps}" if steps else ""))
    if r.returncode:
        sys.exit(f"board run failed ({r.returncode}): {r.stdout} {r.stderr}")
    board.download(f"{work}/out/", f"{td}/out/")
    start, frames, objects = map(int, (td / "out/meta.txt").read_text().split())

    def read(name: str, dtype, shape) -> torch.Tensor:
        return torch.from_numpy(np.fromfile(td / "out" / name, dtype).reshape(shape).astype(np.float32))

    out = {"start": start, "frames": frames, "objects": objects,
           "low_res": read("low_res.f32", np.float32, (frames, objects, 256, 256)),
           "scores": read("scores.f32", np.float32, (frames, objects)),
           "pointers": read("pointers.f32", np.float32, (frames, objects, 256)),
           "ious": read("ious.f32", np.float32, (frames, objects, 4)),
           "chosen": np.fromfile(td / "out/chosen.i32", np.int32).reshape(frames, objects)}
    if steps:
        out["embedding"] = read("embedding.f32", np.float32, (-1, 4096, 256))
        out["feat_s0"] = read("feat_s0.f16", np.float16, (-1, 65536, 32))
        out["feat_s1"] = read("feat_s1.f16", np.float16, (-1, 16384, 64))
        out["conditioned"] = read("conditioned.f32", np.float32, (-1, 4096, 256))
        out["conditioned_keys"] = np.fromfile(td / "out/conditioned_keys.i32", np.int32)
        out["memories"] = read("memories.f16", np.float16, (-1, 4096, 64))
        out["memory_keys"] = np.fromfile(td / "out/memory_keys.i32", np.int32)
    return out, (r.stdout + r.stderr).strip()


def relative(a: torch.Tensor, b: torch.Tensor) -> str:
    a, b = a.float().cpu(), b.float().cpu()
    return f"rel {float((a - b).norm() / b.norm()):.2e}"


@torch.inference_mode()
def replay(predictor, sample: dict, dev: dict, steps: int) -> None:
    """The device's calls on the first `steps` frames against network.py's on the device's own inputs (the
    predictor's selection for one prompted frame 0: conditioning memory t_pos 0, tracked frames t_pos 7 - distance)."""
    g = lambda t: t.to(predictor.device)  # noqa: E731
    objects, frames = dev["objects"], dev["start"] + dev["frames"]
    memory_index = {int(key): i for i, key in enumerate(dev["memory_keys"])}
    paths = sorted(sample["frames_dir"].glob("*.jpg"))
    for f in range(min(steps, dev["embedding"].shape[0])):
        ref = network.image_encoder(predictor, network.resize_frame(paths[f]))
        print(f"  frame {f} image encoder: " + ", ".join(
            f"{k} {relative(dev[k][f], ref[k])}" for k in ("embedding", "feat_s0", "feat_s1")))
    for key, k in memory_index.items():
        f, o = divmod(key, objects)
        ref = network.memory_encoder(predictor, g(dev["embedding"][f]), g(dev["low_res"][f, o]),
                                     float(dev["scores"][f, o]), f == 0)
        print(f"  frame {f} object {o} memory encoder: {relative(dev['memories'][k], ref)}")
    for k, key in enumerate(dev["conditioned_keys"]):
        f, o = divmod(int(key), objects)
        memories = [(g(dev["memories"][memory_index[o]]), 0)]
        memories += [(g(dev["memories"][memory_index[t * objects + o]]), 7 - (f - t)) for t in range(max(1, f - 6), f)]
        pointers = [(g(dev["pointers"][0, o]), f)]
        pointers += [(g(dev["pointers"][t, o]), f - t) for t in range(f - 1, 0, -1) if f - t < 16]
        ref = network.memory_attention(predictor, g(dev["embedding"][f]), memories, pointers, frames)
        features = {name: g(dev[name][f]) for name in ("embedding", "feat_s0", "feat_s1")}
        out = network.mask_decoder(predictor, g(dev["conditioned"][k]), features, multimask=True)
        print(f"  frame {f} object {o} memory attention: {relative(dev['conditioned'][k], ref)}; mask decoder: "
              f"low-res {relative(dev['low_res'][f, o], out.low_res)}, object score {float(dev['scores'][f, o]):.3f} "
              f"(PyTorch {out.object_score:.3f}), pointer {relative(dev['pointers'][f, o], out.obj_ptr)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("recipe", nargs="?", default=DEVICE_RECIPE)
    parser.add_argument("--samples", nargs="+", action=Indices, default=[0])
    parser.add_argument("--prompts", nargs="+", choices=PROMPTS, default=list(PROMPTS))
    parser.add_argument("--steps", type=int, default=0, help="replay the device's calls on the first N frames (GPU)")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--save", help="write the rows and the summary to OUT_DIR/results/<name>.json")
    args = parser.parse_args()
    model = push_model(args.recipe)
    predictor = load_predictor(args.device)
    files = eval_files(None)
    rows, per_frame = [], []
    for prompt in args.prompts:
        for i in args.samples:
            s = load_sample(files[i])
            with tempfile.TemporaryDirectory() as td:
                dev, log = run_device(model, files[i], prompt, Path(td), args.steps)
            print(log)
            m = re.search(r"tracking .* \(([0-9.]+) ms per frame\)", log)
            if m:
                per_frame.append(float(m.group(1)))
            row = {"prompt": prompt, **score(predictor, dev["low_res"], s, load_ref(prompt, s))}
            rows.append(row)
            print(f"{prompt} {s['name']} ({dev['frames']} frames, {dev['objects']} objects): J {row['J']:.4f} "
                  f"F {row['F']:.4f}; vs fp32 masks IoU {row['iou']:.4f}, flipped {100 * row['flip']:.3f}%", flush=True)
            if args.steps:
                replay(predictor, s, dev, args.steps)
    summ = summarize(rows)
    summ["recipe"] = "device"
    if all(f"{prompt}_jf" in summ for prompt in PROMPTS):
        print(HEADER)
        print(format_row(summ))
    else:
        print("summary:", json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in summ.items()}))
    if per_frame:
        print(f"median board time per frame over {len(per_frame)} sequences: {np.median(per_frame):.0f} ms")
    if args.save:
        out = OUT_DIR / "results" / f"{args.save}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"summary": {**summ, "recipe": args.save}, "rows": rows}, indent=1))
        print("wrote", out)
    sys.stdout.flush()
    os._exit(0)  # skip ROCm teardown (it can segfault after all work is saved)


if __name__ == "__main__":
    main()
