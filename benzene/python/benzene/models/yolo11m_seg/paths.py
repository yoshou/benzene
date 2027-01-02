"""Paths for YOLO11-m-seg artifacts and COCO val2017 data."""

from __future__ import annotations

from benzene import workspace

WORK = workspace.WORK / "yolo11m_seg"
WEIGHTS = WORK / "weights" / "yolo11m-seg.pt"
OUT_DIR = WORK / "out"
COCO_DIR = workspace.COCO
COCO_IMAGES = COCO_DIR / "val2017"
COCO_ANN = COCO_DIR / "annotations" / "instances_val2017.json"

__getattr__ = workspace.board_directory("yolo11m_seg")
