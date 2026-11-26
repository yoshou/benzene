"""Paths of the ABot-Recon port (acvlab/ABot-Recon): its work directory and its directory on the board.

The model code is the amap-cvlab/ABot-Recon checkout in WORK/src, put on sys.path here (nothing is installed into the
venv), so `import abot_recon` finds it. Its RoPE2D runs as the checkout's PyTorch version (the CUDA extension is not
built).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from benzene import workspace

WORK = Path(os.environ.get("ABOT_RECON_WORK", workspace.WORK / "abot_recon"))
MODEL_DIR = Path(os.environ.get("ABOT_RECON_MODEL", WORK / "hf/ABot-Recon"))
CHECKPOINT = MODEL_DIR / "abot_recon.safetensors"
SRC_DIR = WORK / "src"
DATA_DIR = WORK / "data"
OUT_DIR = WORK / "out"
__getattr__ = workspace.board_directory("abot_recon")  # BOARD_DIR: model files on the board

os.environ.setdefault("ABOT_RECON_ROPE2D_BACKEND", "torch")
os.environ.setdefault("ABOT_RECON_NO_TQDM", "1")
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
