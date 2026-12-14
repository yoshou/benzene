"""The int8 HMX convolution (benzene/dsp/kernels/convolution_int8.h): its weight stream.

Weight stream, per 32-output-channel block:
  KT = ceil(K / 32) weight tiles of 2 KB: 1 KB int8, byte (k/4)*128 + c*4 + k%4, then 1 KB of zeros (weight.b:deep)
  a 2 KB block (every HMX operand on a 2 KB boundary): the 4 accumulator slice store blocks of 256 B (32 scale words
  0x6000, 0x4000, 0x2000, 0x0400 + 32 bias2 words: -zero_point * column sum, which makes the stored sum that of
  (code - zero point)), then
     uint8 output: 4 multiplier + 4 bias vectors (fp32) in the word order of a reassembled tile line (lane i of vector
                   k: column 8k + i/4): q = trunc(clamp(fp32(sum) * m + b, 0, 255.5)), m = s_acc / s_y, b = bias / s_y + 0.5
     fp32 output:  32 column scales + 32 biases: y = fp32(sum) * scale + bias
K is tap-major (k = tap * C + channel; C = 1: k = tap, padded to 32).

A convolution whose uint8 output the device stores with one HMX sat.ub store (the native CNN schedules, the pipelines of
saturated_stream) has per channel the two words of saturated_words instead of (m, b), and other codes than the formula
above in a few percent of the values (off by one): the store takes the scale in fp16 and the sum in steps of 1/16 to
1/8 of a code (saturated_uint8).
"""

from __future__ import annotations

import numpy as np
import torch

from benzene.kernels.gemm_w8a8 import SLICE_SCALE

TILE_BYTES = 2048
STORE_BYTES = 256


def convolution_int8_stream_bytes(K: int, N: int) -> int:
    return (N // 32) * (-(-K // 32) + 1) * TILE_BYTES


def convolution_int8_stream(codes: np.ndarray, u8: tuple | None = None, f32: tuple | None = None,
                 zero_point: int | np.ndarray = 0) -> bytes:
    """codes int8 [N, K] (device K order); u8 = (m [N], b [N]) or f32 = (scale [N], bias [N]), fp32; zero_point of the
    input codes: 0, 128 for signed inputs, or one per k [K] (ALIKED's per-channel zero points). A uint8 output requires
    |sum * m + b| < 2^30 for every input (the device converts it to int32 without a clamp; its packs saturate to
    [0, 255])."""
    assert (u8 is None) != (f32 is None)
    N, K = codes.shape
    KT = -(-K // 32)
    zero_points = np.broadcast_to(np.asarray(zero_point, np.int64), (K,))
    assert N % 32 == 0 and np.abs(codes.astype(np.int32)).max() <= 127
    assert np.isscalar(zero_point) and zero_point in (0, 128) or (zero_points.min() >= 0 and zero_points.max() <= 255)
    if u8 is not None:
        c = codes.astype(np.int64)
        largest_input = int(np.maximum(zero_points, 255 - zero_points).max())  # |code - zero point|
        amax = np.maximum(np.clip(c, 0, None).sum(1), -np.clip(c, None, 0).sum(1)) * largest_input
        bound = amax * np.abs(np.asarray(u8[0], np.float64)) + np.abs(np.asarray(u8[1], np.float64))
        if bound.max() >= 2.0**30:
            raise ValueError(f"requantization out of the int32 range: max |sum m + b| {bound.max():.3g}")
    cp = np.zeros((N, KT * 32), np.int8)
    cp[:, :K] = codes
    lane_col = np.arange(4)[:, None] * 8 + np.arange(32)[None] // 4  # [k][i] -> column within the block
    out = []
    for cb in range(N // 32):
        sl = slice(cb * 32, (cb + 1) * 32)
        tiles = cp[sl].reshape(32, KT, 8, 4).transpose(1, 2, 0, 3).reshape(KT, 1024)
        deep = np.zeros((KT, 2048), np.int8)
        deep[:, :1024] = tiles
        out.append(deep.tobytes())
        blocks = np.zeros((4, 64), np.uint32)
        bias2 = ((-(cp[sl, :K].astype(np.int64) * zero_points[None]).sum(1)) & 0xFFFFFFFF).astype(np.uint32)
        for i, sc in enumerate(SLICE_SCALE):
            blocks[i, :32] = sc
            blocks[i, 32:] = bias2
        out.append(blocks.tobytes())
        if u8 is not None:
            m, b = (np.asarray(v, np.float32)[sl] for v in u8)
            tail = np.concatenate([m[lane_col].ravel(), b[lane_col].ravel()]).astype(np.float32)  # 8 x 32 floats
        else:
            tail = np.zeros(256, np.float32)
            tail[:32], tail[32:64] = np.asarray(f32[0], np.float32)[sl], np.asarray(f32[1], np.float32)[sl]
        out.append(tail.tobytes())
    data = b"".join(out)
    assert len(data) == convolution_int8_stream_bytes(K, N)
    return data


def _saturated_scales(codes: np.ndarray, multipliers: np.ndarray, biases: np.ndarray) -> np.ndarray:
    """The fp16 scales 512 m of sat.ub outputs; codes [N, ...]: a channel of zero weights and no positive bias (a
    constant zero output) takes scale 0, another scale beyond fp16 is an error."""
    scaled = np.asarray(multipliers, np.float32) * np.float32(512)
    # Zero weights and non-positive bias give a constant zero output with no zero-point correction.
    overflow = scaled > np.finfo(np.float16).max
    dead = overflow & (biases <= 0) & ~codes.reshape(len(codes), -1).any(axis=1)
    invalid = np.flatnonzero(~np.isfinite(scaled) | (scaled < 0) | (overflow & ~dead))
    if invalid.size:
        i = invalid[0]
        raise ValueError(f"HMX sat.ub scale out of range at output channel {i}: {scaled[i]}")
    scaled[dead] = 0
    return scaled.astype(np.float16)


def _native_bias_block(base: np.ndarray, scale: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Encode the HMX sat.ub scale and rounded bias of channels: uint32 [2, len(b)]."""
    zero = np.clip(b, 0, 255).astype(np.uint32)
    bits = scale.view(np.uint16).astype(np.uint32)
    effective = scale.astype(np.float32) / 512
    delta = np.divide(b - zero.astype(np.float32), effective, out=np.zeros_like(b), where=effective > 0)
    delta = np.clip(delta, -2e9, 2e9)
    rounded = (delta + np.copysign(np.float32(0.5), delta)).astype(np.int64)
    # Add the HMX half-step correction for representable small scales.
    exponent = (bits >> 10) & 31
    small = (exponent > 0) & (exponent < 20)
    rounded[small] += 1 << (19 - exponent[small])
    bias = np.clip(base.view(np.int32).astype(np.int64) + rounded, -(1 << 31), (1 << 31) - 1)
    block = np.empty((2, len(b)), dtype="<u4")
    block[0] = (zero << 23) | bits
    block[1] = bias.astype(np.uint32)
    return block


def saturated_words(codes: np.ndarray, multipliers: np.ndarray, biases: np.ndarray,
                    base: np.ndarray | None = None) -> np.ndarray:
    """The sat.ub words of a uint8 output with (m, b) [N] of weight codes [N, ...], int32 [2, N]: the zero point
    Z = trunc(clip(b, 0, 255)) << 23 | the fp16 bits of 512 m; and the bias the store adds to the sum, base [N] (the
    input zero points' -sum(w z); None: 0, for sums that hold it) + round((b - Z) / m16) with m16 the fp16 scale / 512
    + half a step of the store's shift (saturated_uint8). native_output_blocks writes these words."""
    multipliers, biases = (np.ascontiguousarray(v, np.float32) for v in (multipliers, biases))
    base = np.zeros(len(biases), np.uint32) if base is None else np.ascontiguousarray(base).view(np.uint32)
    return _native_bias_block(base, _saturated_scales(np.asarray(codes), multipliers, biases), biases).view(np.int32)


def saturated_uint8(sums: torch.Tensor, words: torch.Tensor, channel_dim: int = 1) -> torch.Tensor:
    """The codes an HMX sat.ub store writes (mxmem:after:sat.ub = acc), int64: sums are the convolution's exact integer
    sums (int64, channels along channel_dim) without what the words' bias holds, words int64 [2, N] (saturated_words).
    With e and f the exponent and fraction fields of the fp16 scale and M = 1024 + f (f for e = 0):
      t = floor((sum + bias) / 2^(20 - e))    the sum in steps of 2^(20 - e): M / 2^14 of a code, 1/16 to 1/8
      q = clamp(Z + floor(t M / 2^14), 0, 255)
    The device's SuperPoint outputs and RoMa v2 fine maps equal this bit for bit (exponents 4 to 18 and 28 there)."""
    shape = [1] * sums.dim()
    shape[channel_dim] = -1
    scale, bias = (w.to(sums.device).reshape(shape) for w in words)
    exponent, fraction, zero = (scale >> 10) & 31, scale & 1023, scale >> 23
    mantissa = torch.where(exponent > 0, 1024 + fraction, fraction)
    shift = 20 - exponent
    total = sums + bias
    steps = torch.where(shift >= 0, total >> shift.clamp(min=0), total << (-shift).clamp(min=0))
    return (zero + ((steps * mantissa) >> 14)).clamp(0, 255)


def native_output_blocks(stream: bytes, K: int, N: int, *, fp32: bool = False) -> bytes:
    """Native CNN output tensor in column order, 256 bytes per 32 channels.

    A sat.ub block holds 32 scale/zero-point words followed by 32 adjusted int32 biases (saturated_words).
    An fp32 block holds 32 scales and 32 biases.
    """
    if K <= 0 or N <= 0 or N % 32 or len(stream) < convolution_int8_stream_bytes(K, N):
        raise ValueError("invalid convolution stream dimensions")
    codes, scales, biases = read_convolution_int8_stream(stream, K, N, u8=not fp32)
    if fp32:
        return np.stack((scales.reshape(-1, 32), biases.reshape(-1, 32)), axis=1).tobytes()
    column_bytes = convolution_int8_stream_bytes(K, 32)
    # Every accumulator slice carries the same correction. Slot zero may contain a sat.ub store.
    base = np.concatenate([np.frombuffer(stream, "<u4", count=32,
                                         offset=(cb + 1) * column_bytes - TILE_BYTES + STORE_BYTES + 128)
                           for cb in range(N // 32)])
    words = saturated_words(codes, scales, biases, base)
    return words.reshape(2, N // 32, 32).transpose(1, 0, 2).astype("<i4").tobytes()


def saturated_stream(stream: bytes, K: int, N: int, output: bytes) -> bytes:
    """Place sat.ub blocks in the first store slot of each column for the HMX pipeline.

    These columns only store uint8. The native schedule reads the same blocks contiguously
    from its own tensor. Keep the FP32 tail for the exported model reader.
    """
    stride = convolution_int8_stream_bytes(K, 32)
    if K <= 0 or N <= 0 or N % 32 or len(stream) < stride * (N // 32) or len(output) != STORE_BYTES * (N // 32):
        raise ValueError("invalid saturated convolution dimensions")
    packed = bytearray(stream)
    for cb in range(N // 32):
        offset = (cb + 1) * stride - TILE_BYTES
        packed[offset:offset + STORE_BYTES] = output[cb * STORE_BYTES:(cb + 1) * STORE_BYTES]
    return bytes(packed)


def read_convolution_int8_stream(stream: bytes, K: int, N: int, u8: bool):
    """Codes [N, K] (device K order) and (m, b) / (scale, bias) of a convolution_int8 weight stream (inverse of
    convolution_int8_stream)."""
    KT = -(-K // 32)
    cb_bytes = (KT + 1) * TILE_BYTES
    codes = np.zeros((N, KT * 32), np.int8)
    p, q = np.zeros(N, np.float32), np.zeros(N, np.float32)
    for cb in range(N // 32):
        o = cb * cb_bytes
        blk = np.frombuffer(stream[o : o + KT * TILE_BYTES], np.int8).reshape(KT, TILE_BYTES)[:, :1024]
        codes[cb * 32 : (cb + 1) * 32] = blk.reshape(KT, 8, 32, 4).transpose(2, 0, 1, 3).reshape(32, KT * 32)
        tail = np.frombuffer(stream[o + KT * TILE_BYTES + 1024 : o + (KT + 1) * TILE_BYTES], np.float32)
        if u8:  # expanded: lane i of vector k = column 8k + i/4
            p[cb * 32 : (cb + 1) * 32] = tail[:128].reshape(4, 32)[:, ::4].reshape(-1)
            q[cb * 32 : (cb + 1) * 32] = tail[128:].reshape(4, 32)[:, ::4].reshape(-1)
        else:
            p[cb * 32 : (cb + 1) * 32], q[cb * 32 : (cb + 1) * 32] = tail[:32], tail[32:64]
    return codes[:, :K], p, q
