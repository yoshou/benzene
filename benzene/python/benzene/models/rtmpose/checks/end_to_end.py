"""End-to-end VENTUNO Q (Hexagon v75 cDSP) accuracy & latency check for RTMPose-l (coco-wholebody).

Usage:
  python -m benzene.models.rtmpose.checks.end_to_end --limit 16 --batch 4 --compare
  python -m benzene.models.rtmpose.checks.end_to_end --limit 500 --batch 8
  python -m benzene.models.rtmpose.checks.end_to_end --limit 16 --batch 16 --repeat 5 --no-eval
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from benzene import board

from ..evaluate import preload_crops, select_eval_instances
from ..metrics import evaluate_wholebody, load_wholebody_gt
from ..network import NUM_KEYPOINTS, SIMCC_X, SIMCC_Y, decode_simcc, load_rtmpose
from ..paths import COCO_IMAGES, COCO_WHOLEBODY_ANN, OUT_DIR, WEIGHTS
from ..recipes import build_recipe

BOARD_DIR = f"{board.HOME}/rtmpose"


def _write_inputs_bin(arrs: list[np.ndarray], path: Path) -> None:
    stacked = np.ascontiguousarray(np.stack(arrs, axis=0), dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    stacked.tofile(path)


def _read_outputs_bin(path: Path, count: int) -> tuple[np.ndarray, np.ndarray]:
    data = np.fromfile(path, dtype=np.float32)
    nx = count * NUM_KEYPOINTS * SIMCC_X
    ny = count * NUM_KEYPOINTS * SIMCC_Y
    expected = nx + ny
    if data.size != expected:
        raise ValueError(f"Output size mismatch: got {data.size} floats, expected {expected}")
    sx = data[:nx].reshape(count, NUM_KEYPOINTS, SIMCC_X)
    sy = data[nx:].reshape(count, NUM_KEYPOINTS, SIMCC_Y)
    return sx, sy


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
        f"{prefix}rtmpose {BOARD_DIR}/{model_name} {BOARD_DIR}/inputs.bin "
        f"{BOARD_DIR}/outputs.bin --batch {batch_size} --repeat {repeat}"
    )
    res = board.run_benzene(cmd)
    if res.returncode != 0:
        raise RuntimeError(f"Board run failed (rc={res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
    board.download(f"{BOARD_DIR}/outputs.bin", out_local)
    sx, sy = _read_outputs_bin(out_local, len(arrs))
    return sx, sy, (res.stdout + res.stderr).strip()


@torch.no_grad()
def compare_with_pytorch(
    arrs: list[np.ndarray],
    board_x: np.ndarray,
    board_y: np.ndarray,
    recipe: str = "device_exact_pc_w8a8",
    device: str = "cuda:0",
) -> None:
    x = torch.from_numpy(np.stack(arrs, axis=0)).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32)
    net_fp32 = load_rtmpose(WEIGHTS, device=device, fold_bn=True)
    fp32_x, fp32_y = net_fp32(x)
    fp32_x, fp32_y = fp32_x.float().cpu().numpy(), fp32_y.float().cpu().numpy()

    net_q = build_recipe(recipe, device=device)
    q_x, q_y = net_q(x)
    q_x, q_y = q_x.float().cpu().numpy(), q_y.float().cpu().numpy()

    def _stats(name: str, a: np.ndarray, b: np.ndarray) -> str:
        diff = np.abs(a - b)
        cos = float(np.dot(a.ravel(), b.ravel()) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
        return f"{name}: max={diff.max():.4f} mean={diff.mean():.5f} cos={cos:.6f}"

    print("Numerical comparison (Board vs PyTorch):")
    print("  vs Q-sim (" + recipe + "):")
    print("    " + _stats("simcc_x", board_x, q_x))
    print("    " + _stats("simcc_y", board_y, q_y))
    print("  vs FP32:")
    print("    " + _stats("simcc_x", board_x, fp32_x))
    print("    " + _stats("simcc_y", board_y, fp32_y))


def main() -> None:
    parser = argparse.ArgumentParser(description="RTMPose-l (coco-wholebody) VENTUNO Q board verification")
    parser.add_argument("--model", type=Path, default=OUT_DIR / "rtmpose_l_wholebody.hexmodel")
    parser.add_argument("--limit", type=int, default=16)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--chunk", type=int, default=100)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--no-eval", action="store_true")
    parser.add_argument("--no-push-build", action="store_true")
    parser.add_argument("--no-push-model", action="store_true")
    parser.add_argument("--measure", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    t0 = time.time()
    _push_assets(args.model, push_build=not args.no_push_build, push_model=not args.no_push_model)
    img_by_id, anns = load_wholebody_gt(COCO_WHOLEBODY_ANN)
    samples = select_eval_instances(anns, limit=args.limit)
    arrs, centers, scales = preload_crops(samples, img_by_id, COCO_IMAGES)

    all_x, all_y = [], []
    for start in range(0, len(arrs), args.chunk):
        end = min(start + args.chunk, len(arrs))
        sx, sy, out_txt = run_board_chunk(
            arrs[start:end],
            args.model.name,
            batch_size=args.batch,
            repeat=args.repeat,
            measure=args.measure,
        )
        print(f"[{start}..{end - 1}] {out_txt}")
        all_x.append(sx)
        all_y.append(sy)

    board_x = np.concatenate(all_x, axis=0)
    board_y = np.concatenate(all_y, axis=0)

    if args.compare:
        compare_with_pytorch(arrs, board_x, board_y, device=args.device)

    if not args.no_eval:
        kpts, scores = decode_simcc(board_x, board_y, centers, scales)
        preds = [{"keypoints": kpts[i], "scores": scores[i], "bbox_score": 1.0} for i in range(len(samples))]
        res = evaluate_wholebody(samples, preds)
        print(
            f"BOARD COCO-WholeBody ({len(samples)} crops, batch={args.batch}): "
            f"Whole {res['whole'] * 100:.2f} | Body {res['body'] * 100:.2f} | Foot {res['foot'] * 100:.2f} | "
            f"Face {res['face'] * 100:.2f} | Hand {res['hand'] * 100:.2f} "
            f"(total {time.time() - t0:.1f}s)"
        )


if __name__ == "__main__":
    main()
