import unittest
from types import SimpleNamespace

import numpy as np
import torch

from benzene.kernels.gemm_w8a8 import fp16_scales
from benzene.models.loma.export_hexmodel import depthwise_tensor
from benzene.models.sam2.device_layout import convolution_stream, fuser_depthwise, mask_antialias_taps


class ExportTablesTest(unittest.TestCase):
    def test_fp16_scales(self):
        scales = np.linspace(0.01, 1.0, 128, dtype=np.float32)
        plain = np.frombuffer(fp16_scales(scales), np.float16)
        np.testing.assert_array_equal(plain, scales.astype(np.float16))
        # The Cosmos vision MLP ends with a single 32-channel block.
        paired = np.frombuffer(fp16_scales(scales[:96], paired=True), np.float16).reshape(3, 32, 2)
        for lane in (0, 1):
            np.testing.assert_array_equal(paired[:, :, lane].ravel(), plain[:96])
        with self.assertRaises(ValueError):
            fp16_scales(scales[:96])
        with self.assertRaises(ValueError):
            fp16_scales(scales[:31], paired=True)

    def test_depthwise_filter(self):
        for channels in (32, 64, 128, 512, 768):
            with self.subTest(channels=channels):
                taps = np.arange(channels * 25).astype(np.int8).reshape(channels, 5, 5)
                pad = np.arange(channels).astype(np.uint8)
                initial = np.arange(channels, dtype=np.int32) - 32
                m = np.arange(channels, dtype=np.float32)
                b = -m
                data, offsets = depthwise_tensor(dict(codes=taps, bias2=initial, m=m, b=b, padding=pad))
                self.assertEqual(offsets.tolist(), [0])
                words = np.frombuffer(data, np.int8, channels * 160).reshape(-1, 4, 2, 5, 32, 4)
                for phase in range(4):
                    for row in range(8):
                        dy = row - phase
                        expected = taps[:, dy].T if 0 <= dy < 5 else 0
                        actual = words[:, phase, row // 4, :, :, row % 4].transpose(1, 0, 2).reshape(5, -1)
                        np.testing.assert_array_equal(actual, expected)
                parts = (initial, m, b, np.repeat(pad, 4), np.resize(pad, max(channels, 128)))
                tail = b"".join(a.tobytes() for a in parts)
                self.assertEqual(data[words.nbytes:words.nbytes + len(tail)], tail)

    def test_third_downsampler(self):
        weight = torch.arange(64 * 16 * 9, dtype=torch.float32).reshape(64, 16, 3, 3) % 1021
        bias = torch.arange(64, dtype=torch.float32) - 32
        stream = convolution_stream(SimpleNamespace(weight=weight, bias=bias))
        # Each 32-column block holds five weight tiles followed by one scale/bias tile.
        blocks = np.frombuffer(stream, np.float16).reshape(2, 6, 16, 32, 2)
        for cb, block in enumerate(blocks):
            channels = slice(32 * cb, 32 * (cb + 1))
            rows = block[:5].transpose(2, 0, 1, 3).reshape(32, 160)
            expected = weight[channels].permute(0, 2, 3, 1).reshape(32, 144)
            np.testing.assert_array_equal(rows[:, :144], expected.numpy())
            np.testing.assert_array_equal(rows[:, 144:], 0)
            np.testing.assert_array_equal(block[5, 0, :, 0], 1)
            np.testing.assert_array_equal(block[5, 0, :, 1], bias[channels].numpy())
            np.testing.assert_array_equal(block[5, 1:], 0)

    def test_fuser_depthwise(self):
        channels = torch.arange(256, dtype=torch.float32)
        taps = torch.arange(49, dtype=torch.float32)[:, None] + channels
        conv = SimpleNamespace(weight=taps.T.reshape(256, 1, 7, 7), bias=channels)
        norm = SimpleNamespace(weight=channels + 256, bias=channels + 512)
        weights, params = fuser_depthwise(SimpleNamespace(dwconv=conv, norm=norm))
        self.assertEqual(weights, taps.numpy().astype(np.float16).tobytes())
        for i, source in enumerate((conv.bias, norm.weight, norm.bias)):
            groups = source.numpy().reshape(4, 64)
            np.testing.assert_array_equal(params[i, :, 0], groups[:, ::2])
            np.testing.assert_array_equal(params[i, :, 1], groups[:, 1::2])

    def test_mask_antialias_taps(self):
        data = mask_antialias_taps()
        first, count = np.frombuffer(data, np.int32, 512).reshape(2, 256)
        weights = np.frombuffer(data, np.float32, offset=2048).reshape(256, 8)
        self.assertEqual(first[[0, 1, -1]].tolist(), [0, 2, 1018])
        self.assertEqual(count[[0, 1, -1]].tolist(), [6, 8, 6])
        np.testing.assert_allclose(weights.sum(axis=1), 1)
        np.testing.assert_array_equal(weights[0, :6], weights[-1, 5::-1])
        np.testing.assert_array_equal(weights[1], np.array([1, 3, 5, 7, 7, 5, 3, 1]) / 32)
