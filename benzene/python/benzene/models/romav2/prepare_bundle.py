"""Device input bundles of evaluation pairs for the benzene RoMa v2 runtime (benzene romav2 model.hexmodel bundle_dir
out_dir): meta.txt "2 H W" and images.u8 [2][3][H][W], the pair's images A and B at the network's resolution (the
uint8 codes of a "pil" setting: exactly the PyTorch network's input times 255).

  python -m benzene.models.romav2.prepare_bundle --pair 0 --out work/romav2/bundle/000
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ..lightglue.evaluation import eval_files
from .runner import Settings, load_pair, network_codes


def write_bundle(rec: dict, settings: Settings, out: Path) -> dict:
    images = np.stack([network_codes(rec[f"rgb{i}"].numpy(), settings).numpy() for i in (0, 1)])
    out.mkdir(parents=True, exist_ok=True)
    H, W = settings.size
    (out / "meta.txt").write_text(f"2 {H} {W}\n")
    (out / "images.u8").write_bytes(np.ascontiguousarray(images, np.uint8).tobytes())
    return {"pair": rec["name"], "H": H, "W": W}


def main() -> None:
    from .evaluate import SETTINGS, parse_settings

    parser = argparse.ArgumentParser()
    parser.add_argument("--pair", type=int, default=0)
    parser.add_argument("--settings", default=None)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    settings = parse_settings(args.settings) if args.settings else SETTINGS
    print(write_bundle(load_pair(eval_files()[args.pair]), settings, Path(args.out)))


if __name__ == "__main__":
    main()
