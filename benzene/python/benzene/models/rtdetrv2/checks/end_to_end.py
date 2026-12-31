"""End-to-end VENTUNO Q (Hexagon v75 cDSP) accuracy & latency check for RT-DETRv2-R50.

Pushes the built benzene binary, libbenzene_skel.so, rtdetrv2_r50vd.hexmodel/.tab, and
COCO val2017 RGB uint8 image batches to the board, runs `./benzene rtdetrv2`, compares
outputs against PyTorch FP32 & `device_exact_mem_fp16`, and computes exact COCO AP.

Usage:
  python -m benzene.models.rtdetrv2.checks.end_to_end --limit 16 --batch 1 --compare
  python -m benzene.models.rtdetrv2.checks.end_to_end --limit 500 --batch 2
  python -m benzene.models.rtdetrv2.checks.end_to_end --limit 8 --batch 1 --repeat 5 --no-coco
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from benzene import board
from benzene.coco import evaluate_coco, load_coco_gt, select_eval_subset

from ..evaluate import preload_images
from ..network import load_rtdetrv2, postprocess
from ..paths import COCO_ANN, COCO_IMAGES, OUT_DIR, WEIGHTS
from ..recipes import build_recipe

BOARD_DIR = f"{board.HOME}/rtdetrv2"
NUM_QUERIES = 300
NUM_CLASSES = 80


def _write_inputs_bin(arrs: list[np.ndarray], path: Path) -> None:
    stacked = np.ascontiguousarray(np.stack(arrs, axis=0), dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    stacked.tofile(path)


def _read_outputs_bin(path: Path, count: int) -> tuple[np.ndarray, np.ndarray]:
    data = np.fromfile(path, dtype=np.float32)
    n_logits = count * NUM_QUERIES * NUM_CLASSES
    n_boxes = count * NUM_QUERIES * 4
    expected = n_logits + n_boxes
    if data.size != expected:
        raise ValueError(f"Output size mismatch: got {data.size} floats, expected {expected}")
    logits = data[:n_logits].reshape(count, NUM_QUERIES, NUM_CLASSES)
    boxes = data[n_logits:].reshape(count, NUM_QUERIES, 4)
    return logits, boxes


def _select_eval_images(limit: int) -> tuple[list[dict], dict[int, list[dict]], list[int]]:
    images_meta, gt_by_img, cat_ids = load_coco_gt(COCO_ANN)
    if limit > 0 and limit < len(images_meta):
        images_meta = select_eval_subset(images_meta, limit) if limit >= 100 else images_meta[:limit]
    return images_meta, gt_by_img, cat_ids


def _push_assets(model_path: Path, push_build: bool = True, push_model: bool = True) -> None:
    if push_build:
        board.push_build()
    board.ssh(f"mkdir -p {BOARD_DIR}", check=True)
    if push_model:
        tab_path = model_path.with_suffix(".tab")
        board.upload([model_path, tab_path], f"{BOARD_DIR}/", inplace=True)


def run_board_chunk(
    arrs: list[np.ndarray],
    model_name: str,
    batch_size: int,
    repeat: int = 1,
    measure: str | None = None,
    work_dir: Path = OUT_DIR / "board_check",
) -> tuple[np.ndarray, np.ndarray, str]:
    in_local = work_dir / "inputs.bin"
    out_local = work_dir / "outputs.bin"
    _write_inputs_bin(arrs, in_local)
    board.upload(in_local, f"{BOARD_DIR}/inputs.bin")

    prefix = f"--measure '{measure}' " if measure else ""
    cmd = (
        f"{prefix}rtdetrv2 {BOARD_DIR}/{model_name} {BOARD_DIR}/inputs.bin "
        f"{BOARD_DIR}/outputs.bin --batch {batch_size} --repeat {repeat}"
    )
    res = board.run_benzene(cmd)
    if res.returncode != 0:
        raise RuntimeError(f"Board run failed (rc={res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
    board.download(f"{BOARD_DIR}/outputs.bin", out_local)
    logits, boxes = _read_outputs_bin(out_local, len(arrs))
    return logits, boxes, (res.stdout + res.stderr).strip()


@torch.no_grad()
def compare_with_pytorch(
    arrs: list[np.ndarray],
    board_logits: np.ndarray,
    board_boxes: np.ndarray,
    recipe: str = "device_exact_mem_fp16",
    device: str = "cuda:0",
) -> None:
    x = torch.from_numpy(np.stack(arrs, axis=0)).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32) / 255.0
    net_fp32 = load_rtdetrv2(WEIGHTS, device=device, deploy=True, fold_bn=True)
    out_fp32 = net_fp32(x)
    fp32_logits = out_fp32["pred_logits"].float().cpu().numpy()
    fp32_boxes = out_fp32["pred_boxes"].float().cpu().numpy()

    net_q = build_recipe(recipe, device=device)
    out_q = net_q(x)
    q_logits = out_q["pred_logits"].float().cpu().numpy()
    q_boxes = out_q["pred_boxes"].float().cpu().numpy()

    def _stats(name: str, a: np.ndarray, b: np.ndarray) -> str:
        diff = np.abs(a - b)
        cos = float(np.dot(a.ravel(), b.ravel()) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
        return f"{name}: max={diff.max():.4f} mean={diff.mean():.5f} cos={cos:.6f}"

    print("Numerical comparison (Board vs PyTorch):")
    print("  vs Q-sim (" + recipe + "):")
    print("    " + _stats("logits", board_logits, q_logits))
    print("    " + _stats("boxes ", board_boxes, q_boxes))
    print("  vs FP32:")
    print("    " + _stats("logits", board_logits, fp32_logits))
    print("    " + _stats("boxes ", board_boxes, fp32_boxes))

    # Top-5 detections check on image 0
    for tag, lg, bx in [("FP32  ", fp32_logits[0], fp32_boxes[0]), ("Q-sim ", q_logits[0], q_boxes[0]), ("Board ", board_logits[0], board_boxes[0])]:
        probs = 1.0 / (1.0 + np.exp(-np.clip(lg, -40, 40)))
        flat_top = np.argsort(probs.ravel())[::-1][:5]
        items = [f"q{i // 80}:c{i % 80}={probs.ravel()[i]:.3f}" for i in flat_top]
        print(f"  img0 top5 [{tag}]: " + ", ".join(items))


def main() -> None:
    parser = argparse.ArgumentParser(description="RT-DETRv2-R50 VENTUNO Q board verification")
    parser.add_argument("--model", type=Path, default=OUT_DIR / "rtdetrv2_r50vd.hexmodel")
    parser.add_argument("--limit", type=int, default=16)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--chunk", type=int, default=50, help="Images per board transfer chunk")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--no-coco", action="store_true")
    parser.add_argument("--no-push-build", action="store_true")
    parser.add_argument("--no-push-model", action="store_true")
    parser.add_argument("--measure", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    t0 = time.time()
    _push_assets(args.model, push_build=not args.no_push_build, push_model=not args.no_push_model)
    images_meta, gt_by_img, cat_ids = _select_eval_images(args.limit)
    arrs, orig_sizes = preload_images(images_meta, COCO_IMAGES)

    all_logits: list[np.ndarray] = []
    all_boxes: list[np.ndarray] = []
    for start in range(0, len(arrs), args.chunk):
        end = min(start + args.chunk, len(arrs))
        lg, bx, out_txt = run_board_chunk(
            arrs[start:end],
            args.model.name,
            batch_size=args.batch,
            repeat=args.repeat,
            measure=args.measure,
        )
        print(f"[{start}..{end - 1}] {out_txt}")
        all_logits.append(lg)
        all_boxes.append(bx)

    board_logits = np.concatenate(all_logits, axis=0)
    board_boxes = np.concatenate(all_boxes, axis=0)

    if args.compare:
        compare_with_pytorch(arrs, board_logits, board_boxes, device=args.device)

    if not args.no_coco:
        preds: dict[int, dict[str, np.ndarray]] = {}
        sizes_t = torch.tensor([[ow, oh] for ow, oh in orig_sizes], dtype=torch.float32)
        res = postprocess(torch.from_numpy(board_logits), torch.from_numpy(board_boxes), sizes_t)
        for meta, r in zip(images_meta, res):
            preds[meta["id"]] = {
                "boxes": r["boxes"].numpy(),
                "scores": r["scores"].numpy(),
                "labels": r["labels"].numpy(),
            }
        metrics = evaluate_coco([m["id"] for m in images_meta], preds, gt_by_img, cat_ids, remap_label_to_cat=True)
        print(
            f"BOARD COCO ({len(images_meta)} imgs, batch={args.batch}): "
            f"AP {metrics['AP'] * 100:.2f} | AP50 {metrics['AP50'] * 100:.2f} | AP75 {metrics['AP75'] * 100:.2f} | "
            f"APs {metrics['APs'] * 100:.2f} | APm {metrics['APm'] * 100:.2f} | APl {metrics['APl'] * 100:.2f} "
            f"(total {time.time() - t0:.1f}s)"
        )


if __name__ == "__main__":
    main()
