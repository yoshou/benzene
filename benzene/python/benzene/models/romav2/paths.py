"""Paths of the RoMa v2 port: its work directory (the Parskatt/RoMaV2 and facebookresearch/dinov3 checkouts, the
weights, evaluation outputs) and its directory on the board (the evaluation pairs are shared:
benzene.models.lightglue.paths)."""

from __future__ import annotations

import os
from pathlib import Path

from benzene import workspace

WORK = Path(os.environ.get("ROMAV2_WORK", workspace.WORK / "romav2"))
SRC_DIR = WORK / "src"  # the Parskatt/RoMaV2 checkout (commit 95c9968, romav2 2.0.1): what network.py follows
DINOV3_DIR = WORK / "dinov3"  # the facebookresearch/dinov3 checkout (commit adc2544, RoMa v2's pinned hub revision)
WEIGHTS = WORK / "weights" / "romav2.0.1.pt"  # RoMa v2's release weights, its DINOv3 ViT-L/16 included (bf16)
OUT_DIR = WORK / "out"
__getattr__ = workspace.board_directory("romav2")  # BOARD_DIR: model files on the board
