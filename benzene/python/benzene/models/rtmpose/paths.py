"""Paths for RTMPose-l (coco-wholebody, 384x288) artifacts and COCO-WholeBody data."""

from __future__ import annotations

from benzene import workspace

WORK = workspace.WORK / "rtmpose"
WEIGHTS = WORK / "weights" / "rtmpose-l_simcc-coco-wholebody_pt-aic-coco_270e-384x288-eaeb96c8_20230125.pth"
OUT_DIR = WORK / "out"
COCO_DIR = workspace.COCO
COCO_IMAGES = COCO_DIR / "val2017"
COCO_WHOLEBODY_ANN = COCO_DIR / "annotations" / "coco_wholebody_val_v1.0.json"

__getattr__ = workspace.board_directory("rtmpose")
