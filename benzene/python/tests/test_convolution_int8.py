import unittest

import numpy as np
import torch

from benzene.kernels.convolution_int8 import (convolution_int8_stream, native_output_blocks, saturated_stream,
                                              saturated_uint8, saturated_words)


class NativeOutputBlocksTest(unittest.TestCase):
    def test_saturated_bias(self):
        # Two output blocks, two K tiles and a per-channel input zero point.
        codes = np.zeros((64, 33), np.int8)
        codes[0, 32] = 2
        codes[32, 32] = -3
        zero_points = np.zeros(33, np.int64)
        zero_points[32] = 5
        m = np.ones(64, np.float32)
        b = np.zeros(64, np.float32)
        b[0], b[32] = 7.5, -0.5
        m[1], b[1] = 1 / 512, 2
        m[2], m[3] = 128, 65504 / 512
        codes[3, 0] = 1
        stream = convolution_int8_stream(codes, u8=(m, b), zero_point=zero_points)
        result = native_output_blocks(stream, 33, 64)
        words = np.frombuffer(result, "<u4").reshape(2, 2, 32)
        bias = words[:, 1].view("<i4")
        self.assertEqual(words[0, 0, 0], (7 << 23) | 0x6000)
        self.assertEqual(bias[0, 0], -10 + 1)
        self.assertEqual(bias[1, 0], 15 - 1)
        self.assertEqual(bias[0, 1], 16)
        # Only a dead zero-weight channel can discard an overflowing scale.
        self.assertEqual(words[0, 0, 2], 0)
        self.assertEqual(words[0, 0, 3], 0x7BFF)

    def test_saturated_words(self):
        # The words of a channel are those of its output block, the base apart.
        rng = np.random.default_rng(0)
        codes = rng.integers(-127, 128, (64, 40)).astype(np.int8)
        m = (2.0 ** rng.uniform(-20, -4, 64)).astype(np.float32)
        b = rng.uniform(-40, 300, 64).astype(np.float32)
        stream = convolution_int8_stream(codes, u8=(m, b))
        blocks = np.frombuffer(native_output_blocks(stream, 40, 64), "<i4").reshape(2, 2, 32)
        words = saturated_words(codes, m, b)
        self.assertEqual(words.dtype, np.int32)
        self.assertTrue((words.reshape(2, 2, 32).transpose(1, 0, 2) == blocks).all())

    def test_saturated_codes(self):
        # m = 1 / 512: the fp16 scale 1.0 (exponent 15), sums in steps of 32 rounded to the nearest by the half step
        # in the bias, 16 steps a code: q = 2 + floor((sum + 16) / 512).
        codes = np.ones((32, 1), np.int8)
        words = saturated_words(codes, np.full(32, 1 / 512, np.float32), np.full(32, 2, np.float32))
        self.assertEqual(words[0, 0], (2 << 23) | 0x3C00)
        self.assertEqual(words[1, 0], 16)
        sums = torch.tensor([0, 495, 496, 511, 512, -16, -17, 1 << 20, -(1 << 20)])
        q = saturated_uint8(sums[None, None].expand(1, 32, -1), torch.from_numpy(words.astype(np.int64)))
        self.assertEqual(q[0, 5].tolist(), [2, 2, 3, 3, 3, 2, 1, 255, 0])
        # A scale of 0 (a dead channel) writes the zero point.
        words = saturated_words(np.zeros((32, 1), np.int8), np.zeros(32, np.float32), np.full(32, 9.5, np.float32))
        q = saturated_uint8(sums[:, None], torch.from_numpy(words.astype(np.int64)))
        self.assertTrue((q == 9).all())

    def test_saturated_scale_overflow(self):
        codes = np.zeros((64, 35), np.int8)
        m = np.ones(64, np.float32)
        b = np.zeros_like(m)
        m[33] = 128
        for weight, bias in ((1, 0), (0, 1)):
            with self.subTest(weight=weight, bias=bias):
                codes[33, 34], b[33] = weight, bias
                stream = convolution_int8_stream(codes, u8=(m, b))
                with self.assertRaisesRegex(ValueError, r"HMX sat.ub scale out of range at output channel 33"):
                    native_output_blocks(stream, 35, 64)

    def test_inline_saturated_output(self):
        codes = np.ones((64, 33), np.int8)
        stream = convolution_int8_stream(codes, u8=(np.ones(64), np.arange(64)), zero_point=128)
        blocks = native_output_blocks(stream, 33, 64)
        packed = saturated_stream(stream, 33, 64, blocks)
        self.assertEqual(native_output_blocks(packed, 33, 64), blocks)
        for cb in range(2):
            start = cb * 3 * 2048
            store = start + 2 * 2048
            self.assertEqual(packed[start:store], stream[start:store])
            self.assertEqual(packed[store:store + 256], blocks[cb * 256:(cb + 1) * 256])
            self.assertEqual(packed[store + 256:store + 2048], stream[store + 256:store + 2048])
        with self.assertRaises(ValueError):
            saturated_stream(stream, 33, 64, blocks[:-1])

    def test_fp32_column_order(self):
        scales = np.arange(96, dtype=np.float32)
        biases = -scales
        stream = convolution_int8_stream(np.zeros((96, 32), np.int8), f32=(scales, biases))
        result = native_output_blocks(stream, 32, 96, fp32=True)
        expected = b"".join(scales[i:i + 32].tobytes() + biases[i:i + 32].tobytes() for i in range(0, 96, 32))
        self.assertEqual(result, expected)
