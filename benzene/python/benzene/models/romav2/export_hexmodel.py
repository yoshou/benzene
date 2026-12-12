"""Export RoMa v2 to the on-device (Hexagon) model file (.hexmodel + .tab, benzene.model_file.Writer), its transformers
W8A8 as a recipe of the settings quantized them (recipes.py; the records are cached by an evaluation run or the export's
own load_recipe).

Contents (tensor names):
  romav2.dinov3.blocks.<i>   DINOv3's blocks 0 .. 17 (benzene protocol.h vision_transformer::block_part)
  romav2.dinov3.tail         its final norm, cls and storage tokens, patch embedding (romav2::dinov3_tail_part)
  romav2.dinov3.periods      its RoPE periods [16] (the checkpoint's bf16 values), fp32
  romav2.matcher             the ViT-B's projector, final norm, output_projector, the temperature (romav2::matcher_part)
  romav2.matcher.blocks.<i>  its 12 blocks
  romav2.matcher.periods     its RoPE periods [16], fp32
  romav2.matcher.fourier     scale * omega [512][2], fp32: the Fourier embedding's phases are the grid times it
  romav2.dpt.<i>             the DPT head's convolution i in dpt_head::convolution order (fp16 HMX GEMM streams)
  romav2.dpt.misc            its norm [1024], output_conv2.2 [3][32] and bias (dpt_head::prediction_part)
  romav2.fine.<k>            VGG19-BN's convolution k as an int8 HMX convolution (kernels::convolution_int8 stream: K
                             tap-major k = tap * C + c, the input zero points' -sum(w z) in its store biases, uint8
                             outputs (m, b)); the first reads kImageChannels channels (the image's 3, zero weights
                             after). The second part contains the native CNN sat.ub output blocks.
  romav2.fine.image          the image's padding codes: its zero points round(255 mean_c) in a vector's first lanes
  romav2.ref<s>.proj         refiner s's proj (int8, fp32 rows S, B; N padded to 32)
  romav2.ref<s>.block<j>.dw  block j's 5x5 depthwise layer (depthwise_int8::PackedFilter)
  romav2.ref<s>.block<j>.pw  block j's 1x1 convolution with inline sat.ub stores
  romav2.ref<s>.head         the warp and confidence heads (int8, fp32 rows; 6 of 32 columns)
  romav2.ref<s>.own          displacement [x, y, bias][128], correlation scale and the blocks' input quantizer (R =
                             f32(1 / s), Zq = f32(z + 0.5) [hidden]) (romav2::refiner_part)
The CNN records the model file was made from (device_cnn.cnn_records) go to <model>.records.pt (the checks' device
model).

  python -m benzene.models.romav2.export_hexmodel w8a8_dev [--settings 640x640-pil-m5000]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from benzene.kernels.convolution_int8 import native_output_blocks, saturated_stream
from benzene.model_file import Writer, pack_parts

from ..loma.export_hexmodel import convolution_tensor, depthwise_tensor, numpy

from . import device_layout as layout
from .device_cnn import IMAGE_CHANNELS
from .paths import WORK


def image_record(record: dict) -> dict:
    """The first convolution's record with its input as the device reads it: kImageChannels channels (zero weights
    and padding codes after the image's three)."""
    codes = record["codes"]
    extra = IMAGE_CHANNELS - codes.shape[1]
    return {**record, "kind": "3x3", "codes": F.pad(codes, (0, 0, 0, 0, 0, extra)),
            "padding": F.pad(record["padding"], (0, extra))}


def saturated_convolution(record: dict, *, native: bool = False) -> tuple[bytes, np.ndarray]:
    """The pipeline stores sat.ub directly. Native CNN also needs contiguous output blocks."""
    stream = convolution_tensor(record)
    codes = record["codes"]
    K, N = codes[0].numel(), codes.shape[0]
    output = native_output_blocks(stream, K, N)
    packed = saturated_stream(stream, K, N, output)
    return pack_parts([packed, output] if native else [packed])


def cnn_tensors(w: Writer, model) -> dict:
    """The CNN tensors of a device recipe's model (device_cnn.DeviceRomaV2) into w; returns its records (CPU)."""
    cnn = model.cnn
    layers = {name: {k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in r.items()}
              for name, r in cnn.layers.items()}
    activations = {name: {k: v.cpu() for k, v in a.items()} for name, a in cnn.activations.items()}
    for k in range(len(cnn.fine_pooled)):
        record = layers[f"fine.{k}"]
        record = image_record(record) if record["kind"] == "image" else record
        w.blob(f"romav2.fine.{k}", saturated_convolution(record, native=True))
    padding = np.zeros(128, np.uint8)
    padding[:3] = numpy(layers["fine.0"]["padding"])
    w.blob("romav2.fine.image", pack_parts([padding.tobytes()]))
    for scale, blocks in cnn.refiner_blocks.items():
        p = f"ref{scale}"
        w.blob(f"romav2.{p}.proj", (convolution_tensor(layers[f"{p}.proj"]), np.array([0], np.int32)))
        for j in range(blocks):
            w.blob(f"romav2.{p}.block{j}.dw", depthwise_tensor(layers[f"{p}.block{j}.dw"]))
            w.blob(f"romav2.{p}.block{j}.pw", saturated_convolution(layers[f"{p}.block{j}.pw"]))
        w.blob(f"romav2.{p}.head", (convolution_tensor(layers[f"{p}.head"]), np.array([0], np.int32)))
        displacement = cnn.displacement[scale]
        R = (1.0 / activations[f"{p}.input"]["scale"].double()).float().numpy()
        Zq = (activations[f"{p}.input"]["zero"].double() + 0.5).float().numpy()
        weights = numpy(displacement.weight).reshape(-1, 2)
        table = np.zeros((3, 128), np.float32)
        table[:2, :len(weights)] = weights.T
        table[2, :len(weights)] = numpy(displacement.bias)
        projections = layers[f"{p}.proj"]["codes"].shape[0]
        inverse = np.float32(1) / np.sqrt(np.float32(projections))
        w.blob(f"romav2.{p}.own", pack_parts([table, inverse, R, Zq]))
    return {"layers": layers, "activations": activations}


def write_model(model, settings, recipe: str, out: Path) -> None:
    """Pack a quantized DeviceRomaV2, including models built from saved CNN records."""
    out.mkdir(parents=True, exist_ok=True)
    w = Writer(out / f"romav2-{recipe}.hexmodel")
    for i in range(layout.DINOV3_BLOCKS):
        w.blob(f"romav2.dinov3.blocks.{i}", layout.blob_dinov3_block(settings, i))
    w.blob("romav2.dinov3.tail", layout.blob_dinov3_tail())
    w.f32("romav2.dinov3.periods", layout.tensor("f.rope_embed.periods"))
    print("dinov3", flush=True)
    w.blob("romav2.matcher", layout.blob_matcher(settings))
    for i in range(layout.MATCHER_BLOCKS):
        w.blob(f"romav2.matcher.blocks.{i}", layout.blob_matcher_block(settings, i))
    w.f32("romav2.matcher.periods", layout.tensor("matcher.mv_vit.rope_embed.periods"))
    w.f32("romav2.matcher.fourier", layout.fourier_weights())
    print("matcher", flush=True)
    for i, conv in enumerate(layout.DPT_CONVS):
        w.blob(f"romav2.dpt.{i}", layout.DPT.blob_dpt_conv(layout.DPT_MODULE, conv))
    w.blob("romav2.dpt.misc", layout.DPT.blob_dpt_misc(layout.DPT_MODULE))
    print("dpt", flush=True)
    records = cnn_tensors(w, model)
    torch.save(records, w.path.with_suffix(".records.pt"))
    print("cnn", flush=True)
    size = w.finish({"model": "RoMa v2", "recipe": recipe, "settings": settings.name,
                     "weights": "romav2.0.1.pt"})
    print(f"wrote {w.path} ({size / 2**30:.2f} GiB)")


def main() -> None:
    from .evaluate import SETTINGS, parse_settings
    from .recipes import RECIPES, load_recipe

    parser = argparse.ArgumentParser()
    parser.add_argument("recipe", nargs="?", default="w8a8_dev")
    parser.add_argument("--settings", default=None)
    parser.add_argument("--out", default=str(WORK / "export"))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    settings = parse_settings(args.settings) if args.settings else SETTINGS
    recipe = RECIPES[args.recipe]
    assert set(recipe.w8a8) == {"dinov3", "matcher"}, f"{args.recipe}: the device runs both transformers W8A8"
    model = load_recipe(args.recipe, settings, args.device)  # quantizes (and caches) the layers not cached yet
    assert recipe.device, f"{args.recipe}: the device runs the CNNs in its arithmetic (a recipe with device=True)"
    write_model(model, settings, args.recipe, Path(args.out))


if __name__ == "__main__":
    main()
