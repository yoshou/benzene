"""End-to-end VENTUNO Q (Hexagon v75 cDSP) accuracy, batch-invariance & latency check for YOLO11-m-seg.

Usage:
  python -m benzene.models.yolo11m_seg.checks.end_to_end --limit 8 --batch 1 --compare
  python -m benzene.models.yolo11m_seg.checks.end_to_end --limit 8 --check-batch-invariance
  python -m benzene.models.yolo11m_seg.checks.end_to_end --limit 500 --batch 2
  python -m benzene.models.yolo11m_seg.checks.end_to_end --limit 4 --batch 1 --repeat 20 --no-coco
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import torch

from benzene import board
from benzene.coco import evaluate_coco, load_coco_gt, select_eval_subset
from benzene.kernels.planar_int8 import unpack_planar_u8

from ..evaluate import preload_images
from ..export_hexmodel import DEFAULT_RECIPE
from ..metrics import evaluate_coco_masks
from ..network import NUM_ANCHORS, NUM_CLASSES, NUM_MASKS, PROTO_SIZE, decode_yolo11_seg, load_yolo11m_seg
from ..paths import COCO_ANN, COCO_IMAGES, OUT_DIR, WEIGHTS
from ..recipes import build_recipe

BOARD_DIR = f"{board.HOME}/yolo11m_seg"
PROTO_BYTES = NUM_MASKS * PROTO_SIZE * PROTO_SIZE  # 819200


def _write_inputs_bin(arrs: list[np.ndarray], path: Path) -> None:
    stacked = np.ascontiguousarray(np.stack(arrs, axis=0), dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    stacked.tofile(path)


def _read_outputs_bin(path: Path, count: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    raw = np.fromfile(path, dtype=np.uint8)
    reg_b = count * NUM_ANCHORS * 4 * 4
    cls_b = count * NUM_ANCHORS * NUM_CLASSES * 2
    mc_b = count * NUM_ANCHORS * NUM_MASKS * 2
    proto_b = count * PROTO_BYTES
    pq_b = 2 * NUM_MASKS * 4
    expected = reg_b + cls_b + mc_b + proto_b + pq_b
    if raw.size != expected:
        raise ValueError(f"Output size mismatch: got {raw.size} B, expected {expected} B")

    off = 0
    reg = np.frombuffer(raw[off : off + reg_b], dtype=np.float32).reshape(count, NUM_ANCHORS, 4).copy()
    off += reg_b
    cls = np.frombuffer(raw[off : off + cls_b], dtype=np.float16).astype(np.float32).reshape(count, NUM_ANCHORS, NUM_CLASSES)
    off += cls_b
    mc = np.frombuffer(raw[off : off + mc_b], dtype=np.float16).astype(np.float32).reshape(count, NUM_ANCHORS, NUM_MASKS)
    off += mc_b
    proto_u8_raw = raw[off : off + proto_b].reshape(count, PROTO_BYTES)
    off += proto_b
    pq = np.frombuffer(raw[off : off + pq_b], dtype=np.float32).reshape(2, NUM_MASKS)
    s_p, z_p = pq[0], pq[1]

    protos = np.empty((count, NUM_MASKS, PROTO_SIZE, PROTO_SIZE), dtype=np.float32)
    for bi in range(count):
        p_u8 = unpack_planar_u8(proto_u8_raw[bi], 1, NUM_MASKS, PROTO_SIZE, PROTO_SIZE)[0]
        protos[bi] = (p_u8.astype(np.float32) - z_p[:, None, None]) * s_p[:, None, None]
    return reg, cls, mc, protos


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
    events: str | None = None,
    names: bool = False,
    work_dir: Path = OUT_DIR / "board_check",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
    in_local = work_dir / "inputs.bin"
    out_local = work_dir / "outputs.bin"
    _write_inputs_bin(arrs, in_local)
    board.upload(in_local, f"{BOARD_DIR}/inputs.bin")

    prefix = ""
    if names:
        prefix += "--names "
    if measure:
        prefix += f"--measure '{measure}' "
    if events:
        prefix += f"--events '{events}' "
    cmd = (
        f"{prefix}yolo11m_seg {BOARD_DIR}/{model_name} {BOARD_DIR}/inputs.bin "
        f"{BOARD_DIR}/outputs.bin --batch {batch_size} --repeat {repeat}"
    )
    res = board.run_benzene(cmd)
    if res.returncode != 0:
        raise RuntimeError(f"Board run failed (rc={res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
    board.download(f"{BOARD_DIR}/outputs.bin", out_local)
    reg, cls, mc, protos = _read_outputs_bin(out_local, len(arrs))
    return reg, cls, mc, protos, (res.stdout + res.stderr).strip()


@torch.no_grad()
def compare_with_pytorch(
    arrs: list[np.ndarray],
    board_out: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    recipe: str = DEFAULT_RECIPE,
    device: str = "cuda:0",
) -> None:
    x = torch.from_numpy(np.stack(arrs, axis=0)).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32)
    net_fp32 = load_yolo11m_seg(WEIGHTS, device=device, fold_bn=True)
    out_fp32 = net_fp32(x)
    net_q = build_recipe(recipe, device=device)
    out_q = net_q(x)

    keys = ("reg_dists", "cls_logits", "mask_coeffs", "protos")

    def _stats(name: str, a: np.ndarray, b: np.ndarray) -> str:
        diff = np.abs(a - b)
        cos = float(np.dot(a.ravel(), b.ravel()) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
        return f"{name:11s}: max={diff.max():.4f} mean={diff.mean():.5f} cos={cos:.6f}"

    print("Numerical comparison (Board vs PyTorch):")
    print(f"  vs Q-sim ({recipe}):")
    for k, b_arr in zip(keys, board_out):
        print("    " + _stats(k, b_arr, out_q[k].float().cpu().numpy()))
    print("  vs FP32:")
    for k, b_arr in zip(keys, board_out):
        print("    " + _stats(k, b_arr, out_fp32[k].float().cpu().numpy()))


def main() -> None:
    parser = argparse.ArgumentParser(description="YOLO11-m-seg VENTUNO Q board verification")
    parser.add_argument("--model", type=Path, default=OUT_DIR / "yolo11m_seg.hexmodel")
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--chunk", type=int, default=50)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--check-batch-invariance", action="store_true")
    parser.add_argument("--no-coco", action="store_true")
    parser.add_argument("--no-push-build", action="store_true")
    parser.add_argument("--no-push-model", action="store_true")
    parser.add_argument("--measure", type=str, default=None)
    parser.add_argument("--events", type=str, default=None)
    parser.add_argument("--names", action="store_true")
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    t0 = time.time()
    _push_assets(args.model, push_build=not args.no_push_build, push_model=not args.no_push_model)
    images_meta, gt_by_img, cat_ids = load_coco_gt(COCO_ANN)
    if args.limit > 0 and args.limit < len(images_meta):
        images_meta = select_eval_subset(images_meta, args.limit) if args.limit >= 100 else images_meta[: args.limit]
    arrs, orig_sizes, scales, pads = preload_images(images_meta, COCO_IMAGES)

    if args.check_batch_invariance:
        ref = run_board_chunk(arrs[:4], args.model.name, batch_size=1, repeat=1)
        for b in (2, 4):
            got = run_board_chunk(arrs[:4], args.model.name, batch_size=b, repeat=1)
            diffs = [float(np.abs(got[i] - ref[i]).max()) for i in range(4)]
            print(f"Batch invariance B={b} vs B=1 max abs diff (reg/cls/mc/proto): {diffs}")
            assert max(diffs) == 0.0, f"Batch invariance violated for B={b}: {diffs}"
        print("Batch invariance PASSED (exact bit-for-bit parity for B=2, 4 vs B=1)!")
        return

    all_reg, all_cls, all_mc, all_pr = [], [], [], []
    for start in range(0, len(arrs), args.chunk):
        end = min(start + args.chunk, len(arrs))
        rg, cl, mc, pr, out_txt = run_board_chunk(
            arrs[start:end],
            args.model.name,
            batch_size=args.batch,
            repeat=args.repeat,
            measure=args.measure,
            events=args.events,
            names=args.names,
        )
        print(f"[{start}..{end - 1}] {out_txt}")
        all_reg.append(rg)
        all_cls.append(cl)
        all_mc.append(mc)
        all_pr.append(pr)

    b_reg = np.concatenate(all_reg, axis=0)
    b_cls = np.concatenate(all_cls, axis=0)
    b_mc = np.concatenate(all_mc, axis=0)
    b_pr = np.concatenate(all_pr, axis=0)

    if args.compare:
        compare_with_pytorch(arrs, (b_reg, b_cls, b_mc, b_pr), device=args.device)

    if not args.no_coco:
        decoded = decode_yolo11_seg(b_reg, b_cls, b_mc, b_pr, orig_sizes, scales, pads, decode_masks=False)
        preds = {meta["id"]: det for meta, det in zip(images_meta, decoded)}
        bm = evaluate_coco([m["id"] for m in images_meta], preds, gt_by_img, cat_ids, remap_label_to_cat=True)
        mm = evaluate_coco_masks(images_meta, preds, gt_by_img, cat_ids, remap_label_to_cat=True, device=args.device)
        print(
            f"BOARD COCO ({len(images_meta)} imgs, batch={args.batch}): "
            f"BoxAP {bm['AP']*100:.2f} (B50 {bm['AP50']*100:.2f}, B75 {bm['AP75']*100:.2f}) | "
            f"MskAP {mm['AP']*100:.2f} (M50 {mm['AP50']*100:.2f}, M75 {mm['AP75']*100:.2f}) "
            f"(total {time.time() - t0:.1f}s)"
        )


if __name__ == "__main__":
    main()
