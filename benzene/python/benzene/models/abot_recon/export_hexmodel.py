"""Export a W8A8 recipe of ABot-Recon to the on-device (Hexagon) model file (.hexmodel + .tab,
benzene.model_file.Writer).

Contents (tensor names), in the order the host maps them (benzene/host/abot_recon_commands.cpp):
  abot_recon.pos_embed        DINOv2 position embedding [1370][1024] fp32 (cls, 37 x 37 grid; the host resamples it)
  abot_recon.cls_token        [1024], abot_recon.register_tokens [4][1024] (DINOv2), fp32
  abot_recon.blocks.<l>       60 blocks in runtime order (protocol.h vision_transformer::block_part): DINOv2 blocks
                              0..23, then decoder block i at 24 + i (frame blocks even, global blocks odd)
  abot_recon.tail             DINOv2 final norm, the decoder's register tokens, the DINOv2 patch embedding
                              (abot_recon::tail_part)
  abot_recon.<head>.blocks.<i>, abot_recon.<head>
                              the point, confidence and camera decoders' 5 blocks and their projections
                              (abot_recon::head_part), <head> point, confidence, camera
  abot_recon.pose, abot_recon.refiner, abot_recon.temporal
                              the adjacent pose head (abot_recon::camera_part, refiner_part, temporal_part)

  python -m benzene.models.abot_recon.export_hexmodel w8a8_th
"""

from __future__ import annotations

import argparse
from pathlib import Path

from benzene.model_file import Writer

from .device_layout import ABOT_RECON, ckpt
from .paths import WORK
from .recipes import DEVICE_RECIPE
from .runner import HEIGHT, RELATIVE_CAMERA_HEAD, WIDTH, WINDOW

HEADS = (("point", "point_decoder", "point_head"), ("confidence", "conf_decoder", "conf_head"),
         ("camera", "camera_decoder", None))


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
    w = Writer(out / f"abot_recon-{args.recipe}.hexmodel")
    w.f32("abot_recon.pos_embed", ckpt("encoder.pos_embed")[0])
    w.f32("abot_recon.cls_token", ckpt("encoder.cls_token").reshape(1024))
    w.f32("abot_recon.register_tokens", ckpt("encoder.register_tokens").reshape(4, 1024))
    for i in range(24):
        w.blob(f"abot_recon.blocks.{i}", ABOT_RECON.blob_block(args.recipe, f"encoder.blocks.{i}.", False))
    for i in range(36):
        w.blob(f"abot_recon.blocks.{24 + i}", ABOT_RECON.blob_decoder_block(args.recipe, f"decoder.{i}.", i % 2 == 1))
    w.blob("abot_recon.tail", ABOT_RECON.blob_tail())
    print("encoder and decoder", flush=True)
    for name, decoder, head in HEADS:
        for i in range(5):
            w.blob(f"abot_recon.{name}.blocks.{i}", ABOT_RECON.blob_head_block(args.recipe, f"{decoder}.blocks.{i}."))
        w.blob(f"abot_recon.{name}", ABOT_RECON.blob_head(args.recipe, decoder, head))
    w.blob("abot_recon.pose", ABOT_RECON.blob_pose())
    w.blob("abot_recon.refiner", ABOT_RECON.blob_refiner())
    w.blob("abot_recon.temporal", ABOT_RECON.blob_temporal())
    print("heads", flush=True)
    size = w.finish({"model": "ABot-Recon", "recipe": args.recipe, "height": HEIGHT, "width": WIDTH,
                     "window": WINDOW, "camera_head": RELATIVE_CAMERA_HEAD})
    print(f"wrote {w.path} ({size / 2**30:.2f} GiB)")


if __name__ == "__main__":
    main()
