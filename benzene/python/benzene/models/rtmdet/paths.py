"""Paths for RTMDet-m (coco-person) artifacts and COCO val2017 data."""

from __future__ import annotations

from benzene import workspace

WORK = workspace.WORK / "rtmdet"
WEIGHTS = WORK / "weights" / "rtmdet_m_8xb32-100e_coco-obj365-person-235e8209.pth"
OUT_DIR = WORK / "out"
COCO_DIR = workspace.COCO
COCO_IMAGES = COCO_DIR / "val2017"
COCO_ANN = COCO_DIR / "annotations" / "instances_val2017.json"

__getattr__ = workspace.board_directory("rtmdet")
