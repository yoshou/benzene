"""Paths for RT-DETRv2-R50 artifacts and COCO val2017 data."""

from __future__ import annotations

from benzene import workspace

WORK = workspace.WORK / "rtdetrv2"
WEIGHTS = WORK / "weights" / "rtdetrv2_r50vd_6x_coco_ema.pth"
OUT_DIR = WORK / "out"
COCO_DIR = workspace.COCO
COCO_IMAGES = COCO_DIR / "val2017"
COCO_ANN = COCO_DIR / "annotations" / "instances_val2017.json"

__getattr__ = workspace.board_directory("rtdetrv2")
