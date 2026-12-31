"""End-to-end VENTUNO Q (Hexagon v75 cDSP) accuracy & latency check for RTMDet-m (coco-person).

Usage:
  python -m benzene.models.rtmdet.checks.end_to_end --limit 16 --batch 2 --compare
  python -m benzene.models.rtmdet.checks.end_to_end --limit 500 --batch 2
  python -m benzene.models.rtmdet.checks.end_to_end --limit 8 --batch 4 --repeat 5 --no-coco
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from benzene import board
from benzene.models.rtdetrv2.metrics import evaluate_coco, load_coco_gt

from ..evaluate import preload_images, select_eval_subset
from ..network import NUM_ANCHORS, decode_rtmdet, load_rtmdet
from ..paths import COCO_ANN, COCO_IMAGES, OUT_DIR, WEIGHTS
from ..recipes import build_recipe

BOARD_DIR = f"{board.HOME}/rtmdet"


def _write_inputs_bin(arrs: list[np.ndarray], path: Path) -> None:
    stacked = np.ascontiguousarray(np.stack(arrs, axis=0), dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    stacked.tofile(path)


def _read_outputs_bin(path: Path, count: int) -> tuple[np.ndarray, np.ndarray]:
    data = np.fromfile(path, dtype=np.float32)
    n_cls = count * NUM_ANCHORS
    n_reg = count * NUM_ANCHORS * 4
    expected = n_cls + n_reg
    if data.size != expected:
        raise ValueError(f"Output size mismatch: got {data.size} floats, expected {expected}")
    cls_logits = data[:n_cls].reshape(count, NUM_ANCHORS, 1)
    reg_dists = data[n_cls:].reshape(count, NUM_ANCHORS, 4)
    return cls_logits, reg_dists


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
        f"{prefix}rtmdet {BOARD_DIR}/{model_name} {BOARD_DIR}/inputs.bin "
        f"{BOARD_DIR}/outputs.bin --batch {batch_size} --repeat {repeat}"
    )
    res = board.run_benzene(cmd)
    if res.returncode != 0:
        raise RuntimeError(f"Board run failed (rc={res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
    board.download(f"{BOARD_DIR}/outputs.bin", out_local)
    cls_l, reg_d = _read_outputs_bin(out_local, len(arrs))
    return cls_l, reg_d, (res.stdout + res.stderr).strip()


@torch.no_grad()
def compare_with_pytorch(
    arrs: list[np.ndarray],
    board_cls: np.ndarray,
    board_reg: np.ndarray,
    recipe: str = "device_exact_pc_fp32_head",
    device: str = "cuda:0",
) -> None:
    x = torch.from_numpy(np.stack(arrs, axis=0)).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32)
    net_fp32 = load_rtmdet(WEIGHTS, device=device, fold_bn=True)
    out_fp32 = net_fp32(x)
    fp32_cls = out_fp32["cls_logits"].float().cpu().numpy()
    fp32_reg = out_fp32["reg_dists"].float().cpu().numpy()

    net_q = build_recipe(recipe, device=device)
    out_q = net_q(x)
    q_cls = out_q["cls_logits"].float().cpu().numpy()
    q_reg = out_q["reg_dists"].float().cpu().numpy()

    def _stats(name: str, a: np.ndarray, b: np.ndarray) -> str:
        diff = np.abs(a - b)
        cos = float(np.dot(a.ravel(), b.ravel()) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
        return f"{name}: max={diff.max():.4f} mean={diff.mean():.5f} cos={cos:.6f}"

    print("Numerical comparison (Board vs PyTorch):")
    print("  vs Q-sim (" + recipe + "):")
    print("    " + _stats("cls", board_cls, q_cls))
    print("    " + _stats("reg", board_reg, q_reg))
    print("  vs FP32:")
    print("    " + _stats("cls", board_cls, fp32_cls))
    print("    " + _stats("reg", board_reg, fp32_reg))


def main() -> None:
    parser = argparse.ArgumentParser(description="RTMDet-m (coco-person) VENTUNO Q board verification")
    parser.add_argument("--model", type=Path, default=OUT_DIR / "rtmdet_m_person.hexmodel")
    parser.add_argument("--limit", type=int, default=16)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--chunk", type=int, default=50)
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
    images_meta, gt_by_img, _ = load_coco_gt(COCO_ANN)
    if args.limit > 0 and args.limit < len(images_meta):
        images_meta = select_eval_subset(images_meta, args.limit) if args.limit >= 100 else images_meta[: args.limit]
    arrs, orig_sizes, scales = preload_images(images_meta, COCO_IMAGES)

    all_cls, all_reg = [], []
    for start in range(0, len(arrs), args.chunk):
        end = min(start + args.chunk, len(arrs))
        cl, rg, out_txt = run_board_chunk(
            arrs[start:end],
            args.model.name,
            batch_size=args.batch,
            repeat=args.repeat,
            measure=args.measure,
        )
        print(f"[{start}..{end - 1}] {out_txt}")
        all_cls.append(cl)
        all_reg.append(rg)

    board_cls = np.concatenate(all_cls, axis=0)
    board_reg = np.concatenate(all_reg, axis=0)

    if args.compare:
        compare_with_pytorch(arrs, board_cls, board_reg, device=args.device)

    if not args.no_coco:
        decoded = decode_rtmdet(board_cls, board_reg, orig_sizes, scales)
        preds = {meta["id"]: det for meta, det in zip(images_meta, decoded)}
        metrics = evaluate_coco([m["id"] for m in images_meta], preds, gt_by_img, [1], remap_label_to_cat=True)
        print(
            f"BOARD COCO-Person ({len(images_meta)} imgs, batch={args.batch}): "
            f"AP {metrics['AP'] * 100:.2f} | AP50 {metrics['AP50'] * 100:.2f} | AP75 {metrics['AP75'] * 100:.2f} | "
            f"APs {metrics['APs'] * 100:.2f} | APm {metrics['APm'] * 100:.2f} | APl {metrics['APl'] * 100:.2f} "
            f"(total {time.time() - t0:.1f}s)"
        )


if __name__ == "__main__":
    main()
