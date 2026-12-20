"""Device model file for XFeat + LightGlue (benzene xfeat_lightglue):
WORK/export/xfeat_lightglue-<recipe>.hexmodel (+ .tab).

  python -m benzene.models.xfeat_lightglue.export_hexmodel dev+fp16

XFeat, the device recipe (recipes.quantize_dev, device_model.DeviceXFeat), tensors in protocol::xfeat::tensor order:
  xfeat.block1.0           fused stride-2 + border HMX stream (K = 32, N = 32), then fp32 k [32], beta [32], and 3
                           row-class int32 tap-sum vectors [3][32] for per-image InstanceNorm folding
  xfeat.block1.1 .. 3      narrow 3-row HMX streams (K = 96, N = 32) plus static sat.ub .output blocks
  xfeat.block2.0 ..        HMX convolution_int8 streams plus static .output blocks (sat.ub or fp32); keypoint.0 appends
                           fp32 k [64], beta [64], int32 tap sums [64] for per-image InstanceNorm folding
  xfeat.block1.skip        fp32 [4][32]: block1.3 skip_weight16, skip_weight, skip_bias, inverse_scale
  xfeat.fusion_scales      fp32 [4][64]: fusion k3, k4, k5, then heatmap head inverse input scale
LightGlue (XFeat's LighterGlue), fp16: benzene.models.lightglue.export (96 dimensions, 1 head, 6 layers, input
projection 64 -> 96).
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from benzene.kernels.convolution_int8 import cnn_output_blocks, convolution_int8_stream

from ..lightglue.export import write_model_file
from .device_model import SIGNED_INPUTS
from .paths import WORK
from .recipes import DEVICE_RECIPE, XFEAT_RECIPES, apply_recipe, split
from .runner import DETECTION_THRESHOLD, MAX_KPTS, load_models

BLOCK1_NARROW_LAYERS = ("block1.1", "block1.2", "block1.3")
HMX_LAYERS = ("block2.0", "block2.1", "block3.0", "block3.1", "block3.2", "block4.0", "block4.1", "block4.2",
              "block5.0", "block5.1", "block5.2", "block5.3", "fusion.0", "fusion.1", "fusion.2", "heatmap.0",
              "heatmap.1", "heatmap.2", "keypoint.0", "keypoint.1", "keypoint.2", "keypoint.3")
F32_OUTPUT_LAYERS = ("fusion.2", "heatmap.2", "keypoint.3")


def lanes(values, dtype=np.float32) -> np.ndarray:
    """A 32-lane vector (128 bytes) of up to 32 values, zero beyond."""
    v = np.zeros(32, dtype)
    a = np.asarray(values, dtype)
    v[: len(a)] = a
    return v


def block1_layer0_tensor(r: dict) -> bytes:
    """Fused stride-2 + border HMX stream for block1.0 (K = 32, N = 32) plus per-image normalization tail."""
    codes = r["codes"].numpy().astype(np.int8)  # [4, 1, 3, 3]
    dc = np.zeros((32, 32), np.int8)
    for ry in range(3):
        dc[0:4, 4 * ry : 4 * ry + 3] = codes[:, 0, ry, :]
        dc[4:8, 4 * ry + 1 : 4 * ry + 4] = codes[:, 0, ry, :]
        dc[8:12, 4 * ry + 1 : 4 * ry + 4] = codes[:, 0, ry, :]
        dc[16:20, 4 * ry + 2 : 4 * ry + 4] = codes[:, 0, ry, 0:2]
        dc[16:20, 12 + ry] = codes[:, 0, ry, 2]
        dc[20:24, 4 * ry + 2 : 4 * ry + 4] = codes[:, 0, ry, 0:2]
        dc[20:24, 12 + ry] = codes[:, 0, ry, 2]
    placeholder = np.zeros(32, np.float32)
    stream = convolution_int8_stream(dc, u8=(placeholder, placeholder), zero_point=0)
    k = np.zeros(32, np.float32)
    beta = np.zeros(32, np.float32)
    rk = np.asarray(r["k"], np.float32)
    rb = np.asarray(r["beta"], np.float32)
    for sl in (slice(0, 4), slice(4, 8), slice(8, 12), slice(16, 20), slice(20, 24)):
        k[sl] = rk
        beta[sl] = rb
    tap_sums = np.asarray(r["tap_sums"], np.int32)  # [4, 9]
    ts = np.zeros((3, 32), np.int32)
    for rc in range(3):
        ts[rc, 0:4] = tap_sums[:, 3 * rc + 1]
        ts[rc, 4:8] = tap_sums[:, 3 * rc + 0]
        ts[rc, 8:12] = tap_sums[:, 3 * rc + 1]
        ts[rc, 16:20] = tap_sums[:, 3 * rc + 1]
        ts[rc, 20:24] = tap_sums[:, 3 * rc + 2]
    return stream + k.tobytes() + beta.tobytes() + ts.tobytes()


def block1_narrow_tensors(name: str, r: dict) -> tuple[bytes, bytes]:
    """Narrow 3-row HMX stream (K = 96, N = 32) and static sat.ub .output block for block1.1 .. 3."""
    codes = r["codes"].numpy().astype(np.int8)  # [N, C, 3, 3]
    N, C = codes.shape[:2]
    dc = np.zeros((32, 96), np.int8)
    for ty in range(3):
        for tx in range(3):
            dc[:N, 32 * ty + 8 * tx : 32 * ty + 8 * tx + C] = codes[:, :, ty, tx]
    m = np.zeros(32, np.float32)
    b = np.full(32, 0.5, np.float32)
    if name == "block1.3" and "scale" in r:
        inv_s = np.asarray(r["inverse_scale"], np.float32)
        m[:N] = np.asarray(r["scale"], np.float32) * inv_s
        b[:N] = np.asarray(r["bias"], np.float32) * inv_s + np.float32(0.5)
    else:
        m[:N] = r["m"]
        b[:N] = r["b"]
    stream = convolution_int8_stream(dc, u8=(m, b), zero_point=0)
    output = cnn_output_blocks(stream, 96, 32, fp32=False)
    return stream, output


def device_codes(codes: np.ndarray, channels: int, columns: int) -> np.ndarray:
    """codes [N, C, kh, kw] -> [columns, K] in the device's tap-major K order with C padded to `channels`."""
    N, C, kh, kw = codes.shape
    c = np.zeros((columns, channels, kh, kw), np.int8)
    c[:N, :C] = codes
    return c.transpose(0, 2, 3, 1).reshape(columns, -1)


def hmx_tensors(name: str, r: dict) -> tuple[bytes, bytes | None]:
    """An HMX layer's convolution_int8 stream and optional static .output block (None for keypoint.0)."""
    codes = r["codes"].numpy().astype(np.int8)
    N, C, kh, kw = codes.shape
    channels = 32 if C == 24 else C
    columns = -(-N // 32) * 32
    K = kh * kw * channels
    dc = device_codes(codes, channels, columns)
    zero_point = 128 if name in SIGNED_INPUTS else 0
    if "m" in r:
        m, b = np.zeros(columns, np.float32), np.full(columns, 0.5, np.float32)
        m[:N], b[:N] = r["m"], r["b"]
        stream = convolution_int8_stream(dc, u8=(m, b), zero_point=zero_point)
        return stream, cnn_output_blocks(stream, K, columns, fp32=False)
    if "scale" in r:
        sc, bi = np.zeros(columns, np.float32), np.zeros(columns, np.float32)
        sc[:N], bi[:N] = r["scale"], r["bias"]
        stream = convolution_int8_stream(dc, f32=(sc, bi), zero_point=zero_point)
        return stream, cnn_output_blocks(stream, K, columns, fp32=True)
    placeholder = np.zeros(columns, np.float32)
    stream = convolution_int8_stream(dc, u8=(placeholder, placeholder), zero_point=zero_point)
    tail = (np.asarray(r["k"], np.float32).tobytes() + np.asarray(r["beta"], np.float32).tobytes() +
            np.asarray(r["tap_sums"][:, 0], np.int32).tobytes())
    return stream + tail, None


def xfeat_tensors(records: dict) -> dict[str, bytes]:
    out = {"xfeat.block1.0": block1_layer0_tensor(records["block1.0"])}
    for name in BLOCK1_NARROW_LAYERS:
        stream, output = block1_narrow_tensors(name, records[name])
        out[f"xfeat.{name}"] = stream
        out[f"xfeat.{name}.output"] = output
    for name in HMX_LAYERS:
        stream, output = hmx_tensors(name, records[name])
        out[f"xfeat.{name}"] = stream
        if output is not None:
            out[f"xfeat.{name}.output"] = output
    rb = records["block1.3"]
    out["xfeat.block1.skip"] = b"".join(
        lanes(rb[key]).tobytes() for key in ("skip_weight16", "skip_weight", "skip_bias", "inverse_scale"))
    f = records["fusion"]
    out["xfeat.fusion_scales"] = np.concatenate(
        [f["k3"], f["k4"], f["k5"], records["fusion.2"]["inverse_scale"]]).astype(np.float32).tobytes()
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("recipe", nargs="?", default=DEVICE_RECIPE,
                        help="<xfeat>+<lg>: XFeat with a 'dev' recipe, LightGlue fp16")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    xfeat_name, lg_name = split(args.recipe)
    if not isinstance(XFEAT_RECIPES[xfeat_name], dict) or lg_name != "fp16":
        raise SystemExit(f"{args.recipe}: the device runs XFeat with a 'dev' recipe and LightGlue in fp16")
    t0 = time.time()
    net, lg = load_models(args.device)
    _, records = apply_recipe(net, lg, args.recipe, args.device, verbose=False)
    write_model_file(WORK / "export" / f"xfeat_lightglue-{args.recipe}.hexmodel",
                     {"model": "xfeat_lightglue", "recipe": args.recipe, "max_kpts": MAX_KPTS,
                      "detection_threshold": DETECTION_THRESHOLD}, xfeat_tensors(records), lg, t0)


if __name__ == "__main__":
    main()
