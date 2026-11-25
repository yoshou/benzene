"""Paths of the SAM 2.1 port (facebook/sam2.1-hiera-small): its work directory and its directory on the board.

The model code is the facebookresearch/sam2 checkout in WORK/src, put on sys.path here (nothing is installed into the
venv), so `import sam2` finds it and its hydra configs (sam2/configs/sam2.1).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from benzene import workspace

WORK = Path(os.environ.get("SAM2_WORK", workspace.WORK / "sam2"))
MODEL_DIR = Path(os.environ.get("SAM2_MODEL", WORK / "hf/sam2.1-hiera-small"))
CHECKPOINT = MODEL_DIR / "sam2.1_hiera_small.pt"
CONFIG = "configs/sam2.1/sam2.1_hiera_s.yaml"  # in the checkout's sam2 package
SRC_DIR = WORK / "src"
DATA_DIR = WORK / "data"
OUT_DIR = WORK / "out"
__getattr__ = workspace.board_directory("sam2")  # BOARD_DIR: model files on the board

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
