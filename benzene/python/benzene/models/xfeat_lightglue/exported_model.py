"""The exported XFeat in PyTorch: the device records (device_model.DeviceXFeat) read back from the device model file -
the codes and constants the device runs, the reference of the device checks (checks/end_to_end.py), which so do not
depend on quantizing again (GPTQ on a GPU)."""

from __future__ import annotations

import numpy as np
import torch

from benzene.kernels.convolution_int8 import convolution_int8_stream_bytes, read_convolution_int8_stream
from benzene.model_file import load_export

from .device_model import SIGNED_INPUTS
from .export_hexmodel import BLOCK1_NARROW_LAYERS, F32_OUTPUT_LAYERS, HMX_LAYERS
from .recipes import folded


def records(net, path) -> dict:
    """The device records of the model file at path (the fp32 net gives the layers' shapes)."""
    ex = load_export(path)
    out = {}

    data, _ = ex["xfeat.block1.0"]
    N = folded(net, "block1.0")[0].shape[0]
    dc, _, _ = read_convolution_int8_stream(data, 32, 32, True)
    codes = np.zeros((N, 1, 3, 3), np.int8)
    for ry in range(3):
        codes[:, 0, ry, :] = dc[:N, 4 * ry : 4 * ry + 3]
    tail = convolution_int8_stream_bytes(32, 32)
    k = np.frombuffer(data[tail : tail + 4 * N], np.float32).copy()
    beta = np.frombuffer(data[tail + 128 : tail + 128 + 4 * N], np.float32).copy()
    ts = np.frombuffer(data[tail + 256 : tail + 256 + 3 * 128], np.int32).reshape(3, 32)
    sums = np.zeros((N, 9), np.int32)
    for rc in range(3):
        sums[:, 3 * rc + 0] = ts[rc, 4 : 4 + N]
        sums[:, 3 * rc + 1] = ts[rc, 8 : 8 + N]
        sums[:, 3 * rc + 2] = ts[rc, 20 : 20 + N]
    out["block1.0"] = {"codes": torch.from_numpy(codes), "zero_point": 0, "k": k, "beta": beta, "tap_sums": sums}

    skip = np.frombuffer(ex["xfeat.block1.skip"][0], np.float32).reshape(4, 32)
    for name in BLOCK1_NARROW_LAYERS:
        data, _ = ex[f"xfeat.{name}"]
        N, C = folded(net, name)[0].shape[:2]
        dc, p, q = read_convolution_int8_stream(data, 96, 32, True)
        codes = np.zeros((N, C, 3, 3), np.int8)
        for ty in range(3):
            for tx in range(3):
                codes[:, :, ty, tx] = dc[:N, 32 * ty + 8 * tx : 32 * ty + 8 * tx + C]
        if name == "block1.3":
            inv_s = skip[3, :N].copy()
            out[name] = {
                "codes": torch.from_numpy(codes),
                "zero_point": 0,
                "m": p[:N].copy(),
                "b": q[:N].copy(),
                "skip_weight16": skip[0, :N].copy(),
                "skip_weight": skip[1, :N].copy(),
                "skip_bias": skip[2, :N].copy(),
                "inverse_scale": inv_s,
            }
        else:
            out[name] = {"codes": torch.from_numpy(codes), "zero_point": 0, "m": p[:N].copy(), "b": q[:N].copy()}

    for name in HMX_LAYERS:
        data, _ = ex[f"xfeat.{name}"]
        N, C, kh, kw = folded(net, name)[0].shape
        channels = 32 if C == 24 else C
        columns = -(-N // 32) * 32
        K = kh * kw * channels
        f32_output = name in F32_OUTPUT_LAYERS
        codes, p, q = read_convolution_int8_stream(data, K, columns, not f32_output)
        codes = codes.reshape(columns, kh, kw, channels).transpose(0, 3, 1, 2)[:N, :C]
        record = {"codes": torch.from_numpy(np.ascontiguousarray(codes)),
                  "zero_point": 128 if name in SIGNED_INPUTS else 0}
        if name == "keypoint.0":
            tail = convolution_int8_stream_bytes(K, columns)
            record.update(k=np.frombuffer(data[tail : tail + 4 * N], np.float32).copy(),
                          beta=np.frombuffer(data[tail + 256 : tail + 256 + 4 * N], np.float32).copy(),
                          tap_sums=np.frombuffer(data[tail + 512 : tail + 512 + 4 * N], np.int32).copy()[:, None])
        elif f32_output:
            record.update(scale=p[:N].copy(), bias=q[:N].copy())
        else:
            record.update(m=p[:N].copy(), b=q[:N].copy())
        out[name] = record

    scales = np.frombuffer(ex["xfeat.fusion_scales"][0], np.float32).reshape(4, 64)
    out["fusion"] = {"k3": scales[0].copy(), "k4": scales[1].copy(), "k5": scales[2].copy()}
    out["fusion.2"]["inverse_scale"] = scales[3].copy()
    return out


__all__ = ["records"]
