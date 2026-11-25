"""Paths of the HorizonStream port (NicolasCC/HorizonStream): its work directory and its directory on the board.

The model code is the 3DAgentWorld/HorizonStream checkout in WORK/src, put on sys.path here (nothing is installed into
the venv), so `import horizonstream` finds it. Its GLA blocks import fla's KimiDeltaAttention (flash-linear-attention,
Triton kernels); benzene.models.horizonstream.kda, the same layer in PyTorch, is registered here as fla.layers.kda.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from benzene import workspace

from . import kda

WORK = Path(os.environ.get("HORIZONSTREAM_WORK", workspace.WORK / "horizonstream"))
MODEL_DIR = Path(os.environ.get("HORIZONSTREAM_MODEL", WORK / "hf/HorizonStream"))
CHECKPOINT = MODEL_DIR / "HorizonStream.pt"
SRC_DIR = WORK / "src"
CONFIG = SRC_DIR / "configs/horizonstream_infer.yaml"
DATA_DIR = WORK / "data"
OUT_DIR = WORK / "out"
__getattr__ = workspace.board_directory("horizonstream")  # BOARD_DIR: model files on the board

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
kda.register_as_fla()
