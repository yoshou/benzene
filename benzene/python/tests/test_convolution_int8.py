import unittest

import numpy as np

from benzene.kernels.convolution_int8 import convolution_int8_stream, native_output_blocks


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

    def test_fp32_column_order(self):
        scales = np.arange(96, dtype=np.float32)
        biases = -scales
        stream = convolution_int8_stream(np.zeros((96, 32), np.int8), f32=(scales, biases))
        result = native_output_blocks(stream, 32, 96, fp32=True)
        expected = b"".join(scales[i:i + 32].tobytes() + biases[i:i + 32].tobytes() for i in range(0, 96, 32))
        self.assertEqual(result, expected)
