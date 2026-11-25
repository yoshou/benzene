"""Export SAM 2.1 to the on-device (Hexagon) model file (.hexmodel + .tab, benzene.model_file.Writer).

Contents (tensor names; layouts in device_layout):
  sam2.hiera.<b>             the 16 Hiera blocks (benzene protocol.h sam2::hiera_block_part)
  sam2.image_encoder         the patch embedding, Hiera's position table and the FPN neck (sam2::image_encoder_part)
  sam2.memory.<l>            the 4 memory attention layers (sam2::memory_layer_part)
  sam2.memory_attention      its final norm and tables (sam2::memory_attention_part)
  sam2.decoder.<l>           the mask decoder's 2 two-way layers (sam2::decoder_layer_part)
  sam2.mask_decoder          its final attention and upscaling, the prompt encoder (sam2::mask_decoder_part)
  sam2.mask_heads            the hypernetworks, IoU and object score heads, obj_ptr_proj (sam2::mask_head_part)
  sam2.memory_encoder        the memory encoder (sam2::memory_encoder_part)

  python -m benzene.models.sam2.export_hexmodel
"""

from __future__ import annotations

import argparse
from pathlib import Path

from benzene.model_file import Writer

from . import device_layout as layout
from .paths import CONFIG, WORK
from .recipes import DEVICE_RECIPE


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("recipe", nargs="?", default=DEVICE_RECIPE, choices=[DEVICE_RECIPE])
    parser.add_argument("--out", default=str(WORK / "export"))
    args = parser.parse_args()
    from .runner import load_predictor

    model = load_predictor("cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    w = Writer(out / f"sam2-{args.recipe}.hexmodel")
    for b, block in enumerate(model.image_encoder.trunk.blocks):
        w.blob(f"sam2.hiera.{b}", layout.blob_hiera_block(block))
    w.blob("sam2.image_encoder", layout.blob_image_encoder(model))
    for l, layer in enumerate(model.memory_attention.layers):
        w.blob(f"sam2.memory.{l}", layout.blob_memory_layer(layer))
    w.blob("sam2.memory_attention", layout.blob_memory_attention(model))
    for l, layer in enumerate(model.sam_mask_decoder.transformer.layers):
        w.blob(f"sam2.decoder.{l}", layout.blob_decoder_layer(layer))
    w.blob("sam2.mask_decoder", layout.blob_mask_decoder(model))
    w.blob("sam2.mask_heads", layout.blob_mask_heads(model))
    w.blob("sam2.memory_encoder", layout.blob_memory_encoder(model))
    size = w.finish({"model": "SAM 2.1 Hiera-S", "recipe": args.recipe, "config": CONFIG})
    print(f"wrote {w.path} ({size / 2**20:.0f} MiB)")


if __name__ == "__main__":
    main()
