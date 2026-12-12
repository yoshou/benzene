import unittest

import numpy as np

from benzene.kernels.convolution_int8 import (convolution_int8_stream, native_output_blocks,
                                               saturated_fallback_mask, saturated_stream)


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
        m[2:4] = 128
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

    def test_fp32_fallback_mask(self):
        codes = np.zeros((1024, 35), np.int8)
        m = np.full(1024, 65504 / 512, np.float32)
        b = np.zeros_like(m)
        codes[0, 34] = 1
        self.assertEqual(saturated_fallback_mask(codes, m, b), 0)
        m[[0, 32, 65, 1023]] = 128
        b[32] = -1  # all-zero weights and non-positive bias
        b[65] = 1
        codes[1023, 0] = -1
        self.assertEqual(saturated_fallback_mask(codes, m, b), (1 << 31) | (1 << 2) | 1)
        with self.assertRaises(ValueError):
            saturated_fallback_mask(codes[:33], m[:33], b[:33])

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
