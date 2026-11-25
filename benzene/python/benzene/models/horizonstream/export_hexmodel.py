"""Export a W8A8 recipe of HorizonStream to the on-device (Hexagon) model file (.hexmodel + .tab,
benzene.model_file.Writer).

Contents (tensor names), in the order the host maps them (benzene/host/horizonstream_commands.cpp):
  horizonstream.pos_embed        DINOv2 position embedding [1370][1024] fp32 (cls, 37 x 37 grid; the host resamples it)
  horizonstream.cls_token        [1024], horizonstream.register_tokens [4][1024] (DINOv2), fp32
  horizonstream.blocks.<l>       72 blocks in runtime order (protocol.h horizonstream::block_part): DINOv2 blocks
                                 0..23, then frame block i at 24 + 2 i and global block i at 25 + 2 i
  horizonstream.kda.<k>          the KDA blocks before global blocks 4, 11, 17, 23 (horizonstream::kda_part)
  horizonstream.tail             DINOv2 final norm, metric readout token, pose tokens, DINOv2 patch embedding
                                 (horizonstream::tail_part)
  horizonstream.cam.blocks.<i>   the camera head's 4 trunk blocks (vision_transformer::block_part, 2048 / 8192 dims)
  horizonstream.cam.head         the rest of the camera head (camera_head::camera_part)
  horizonstream.dpt.<i>          the DPT head's convolution i in dpt_head::convolution order as the fp16 HMX GEMM's
                                 weight stream (dpt_head::convolution_part)
  horizonstream.dpt.misc         norm, output_conv2.2 (dpt_head::prediction_part)
  horizonstream.metric           the metric readout head (horizonstream::metric_part)

  python -m benzene.models.horizonstream.export_hexmodel w8a8_tfc
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from benzene.model_file import Writer

from ..vggt.device_layout import DPT_CONVS
from .device_layout import HORIZONSTREAM, ckpt
from .paths import WORK
from .recipes import DEVICE_RECIPE
from .runner import model_config

KDA_LAYERS = (4, 11, 17, 23)


def block_names() -> list[tuple[str, bool]]:
    """(prefix, aggregator block) of the runtime's blocks in order: 24 DINOv2 blocks, then frame / global pairs."""
    out = [(f"agg_regator.patch_embed.blocks.{i}.", False) for i in range(24)]
    for i in range(24):
        out += [(f"agg_regator.frame_blocks.{i}.", True), (f"agg_regator.global_blocks.{i}.", True)]
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("recipe", nargs="?", default=DEVICE_RECIPE)
    parser.add_argument("--out", default=str(WORK / "export"))
    parser.add_argument("--device", default="cuda:0", help="where the layers not quantized yet are quantized")
    args = parser.parse_args()
    from .recipes import apply_recipe
    from .runner import load_model

    apply_recipe(load_model(args.device), args.recipe)  # quantizes (and caches) the layers that are not cached yet
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    w = Writer(out / f"horizonstream-{args.recipe}.hexmodel")
    pe = "agg_regator.patch_embed."
    w.f32("horizonstream.pos_embed", ckpt(pe + "pos_embed")[0])
    w.f32("horizonstream.cls_token", ckpt(pe + "cls_token").reshape(1024))
    w.f32("horizonstream.register_tokens", ckpt(pe + "register_tokens").reshape(4, 1024))
    for l, (pre, aggregator) in enumerate(block_names()):
        w.blob(f"horizonstream.blocks.{l}", HORIZONSTREAM.blob_block(args.recipe, pre, aggregator))
    for k, layer in enumerate(KDA_LAYERS):
        w.blob(f"horizonstream.kda.{k}", HORIZONSTREAM.blob_kda(args.recipe, f"agg_regator.global_gla_blocks.{layer}."))
    w.blob("horizonstream.tail", HORIZONSTREAM.blob_tail())
    print("aggregator", flush=True)
    for i in range(4):
        w.blob(f"horizonstream.cam.blocks.{i}", HORIZONSTREAM.blob_trunk_block(args.recipe, f"cam_decoder.trunk.{i}."))
    w.blob("horizonstream.cam.head", HORIZONSTREAM.blob_cam_head(args.recipe, "cam_decoder"))
    for i, conv in enumerate(DPT_CONVS):
        w.blob(f"horizonstream.dpt.{i}", HORIZONSTREAM.blob_dpt_conv("dpt_decoder", conv))
    w.blob("horizonstream.dpt.misc", HORIZONSTREAM.blob_dpt_misc("dpt_decoder"))
    w.blob("horizonstream.metric", HORIZONSTREAM.blob_metric())
    print("camera, depth and metric heads", flush=True)
    size = w.finish({"model": "HorizonStream", "recipe": args.recipe, "config": model_config()})
    print(f"wrote {w.path} ({size / 2**30:.2f} GiB)")


if __name__ == "__main__":
    main()
