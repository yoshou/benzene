import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from benzene.kernels.convolution_int8 import saturated_uint8
from benzene.kernels.planar_int8 import (
    UNARY_ACTIVATIONS,
    conv_transpose_2x2_s2_to_conv1x1,
    conv_transpose_4x4_s2_to_conv3x3,
    pack_dw5x5_silu,
    pack_dw7x7_toeplitz_hmx,
    pack_dw_hmx_weights,
    pack_dw_weights_and_params,
    pack_fast_add_params,
    pack_fast_add_two_zp_params,
    pack_grouped_sat_conv,
    pack_planar_u8,
    pack_sat_conv_silu,
    pack_silu_vlut,
    pack_u8_mul_params,
    pack_unary_vlut,
    silu_vlut_pre_post,
    unary_vlut_pre_post,
    unpack_planar_u8,
)


def _depth_to_space_2x(x: torch.Tensor, co_pad: int) -> torch.Tensor:
    b, c4, h, w = x.shape
    assert c4 == 4 * co_pad
    phases = x.reshape(b, 2, 2, co_pad, h, w)
    return phases.permute(0, 3, 4, 1, 5, 2).reshape(b, co_pad, 2 * h, 2 * w)


def _make_hist_stat(x: torch.Tensor, bins: int = 256) -> dict:
    c = x.shape[1]
    lo = x.amin(dim=0)
    hi = x.amax(dim=0)
    hist = torch.zeros((c, bins), dtype=torch.float64)
    for ch in range(c):
        a = float(lo[ch].item())
        b = float(hi[ch].item())
        if b <= a:
            b = a + 1e-6
        hist[ch] = torch.histc(x[:, ch].float(), bins=bins, min=a, max=b).double()
    return {"min": lo, "max": hi, "hist": hist}


class PlanarInt8PackersTest(unittest.TestCase):
    def test_pack_unpack_planar_u8_roundtrip(self):
        rng = np.random.default_rng(123)
        for shape in ((1, 32, 8, 8), (2, 48, 7, 13), (3, 64, 5, 1), (1, 17, 11, 6)):
            x = rng.integers(0, 256, size=shape, dtype=np.uint8)
            packed = pack_planar_u8(x)
            b, c, h, w = shape
            cb = (c + 31) // 32
            rq = (w + 3) // 4
            t_img = (h * rq + 15) // 16
            self.assertEqual(packed.shape, (cb, b, t_img, 16, 32, 4))
            np.testing.assert_array_equal(unpack_planar_u8(packed, b, c, h, w), x)
            np.testing.assert_array_equal(unpack_planar_u8(packed.tobytes(), b, c, h, w), x)

    def test_unary_vlut_activations(self):
        torch.manual_seed(7)
        x = torch.randn(4096, 64) * 2.5
        stat = _make_hist_stat(x)
        active = torch.ones(64, dtype=torch.bool)
        active[60:] = False

        s1 = silu_vlut_pre_post(stat, group_size=32, qmax=255)
        s2 = unary_vlut_pre_post(stat, act="silu", group_size=32, qmax=255)
        for a, b in zip(s1, s2):
            torch.testing.assert_close(a, b)
        self.assertEqual(pack_silu_vlut(*s1, "g32_u8", active), pack_unary_vlut(*s2, "g32_u8", active, act="silu"))

        for act_name, fn in UNARY_ACTIVATIONS.items():
            for mode, gs, qmax in (("g32_u8", 32, 255), ("g16_u7", 16, 127), ("g32_u7", 32, 127)):
                with self.subTest(act=act_name, mode=mode):
                    sp, zp, so, zo = unary_vlut_pre_post(stat, act=act_name, group_size=gs, qmax=qmax)
                    lut_bytes = pack_unary_vlut(sp, zp, so, zo, mode, active, act=act_name)
                    n_entries = 256 if mode == "g32_u8" else 128
                    self.assertEqual(len(lut_bytes), (64 // gs) * n_entries)
                    luts = np.frombuffer(lut_bytes, dtype=np.uint8).reshape(64 // gs, n_entries)
                    x_np = x[:256, :60].numpy()
                    q_in = np.clip(np.round(x_np / sp[:60].numpy() + zp[:60].numpy()), 0, qmax).astype(np.int64)
                    y_hat = np.empty_like(x_np, dtype=np.float64)
                    for ch in range(60):
                        q_out = luts[ch // gs][q_in[:, ch]]
                        y_hat[:, ch] = (q_out - float(zo[ch])) * float(so[ch])
                    y_ref = fn(x_np)
                    rmse = float(np.sqrt(np.mean((y_hat - y_ref) ** 2)))
                    span = max(float(np.ptp(y_ref)), 1.0)
                    self.assertLess(rmse / span, 0.02)

    def test_pack_u8_mul_params_accuracy(self):
        rng = np.random.default_rng(42)
        c = 64
        s_a = torch.from_numpy(rng.uniform(0.005, 0.08, c).astype(np.float32))
        z_a = torch.from_numpy(rng.integers(0, 180, c).astype(np.float32))
        s_b = torch.from_numpy(rng.uniform(0.003, 0.05, c).astype(np.float32))
        z_b = torch.from_numpy(rng.integers(0, 180, c).astype(np.float32))
        s_out = torch.from_numpy(rng.uniform(0.01, 0.15, c).astype(np.float32))
        z_out = torch.from_numpy(rng.integers(20, 200, c).astype(np.float32))

        raw = pack_u8_mul_params(s_a, z_a, s_b, z_b, s_out, z_out)
        self.assertEqual(len(raw), (c // 32) * 1024)
        qa = rng.integers(0, 256, (16, c), dtype=np.uint8)
        qb = rng.integers(0, 256, (16, c), dtype=np.uint8)
        max_err = 0
        for cb in range(c // 32):
            off = cb * 1024
            vecs = np.frombuffer(raw, dtype="<f2", count=512, offset=off).reshape(4, 2, 16, 4)
            alpha = vecs[0, :, :, 0].reshape(32)
            ba = vecs[1, :, :, 0].reshape(32)
            bb = vecs[2, :, :, 0].reshape(32)
            zo = vecs[3, :, :, 0].reshape(32)
            sl = slice(cb * 32, (cb + 1) * 32)
            ua = qa[:, sl].astype(np.float16) * alpha + ba
            ub = qb[:, sl].astype(np.float16) * alpha + bb
            got = np.clip(np.rint((ua * ub + zo).astype(np.float64)), 0, 255).astype(np.int32)
            ref_real = ((qa[:, sl] - z_a[sl].numpy()) * s_a[sl].numpy()) * (
                (qb[:, sl] - z_b[sl].numpy()) * s_b[sl].numpy()
            )
            ref = np.clip(np.rint(ref_real / s_out[sl].numpy() + z_out[sl].numpy()), 0, 255).astype(np.int32)
            max_err = max(max_err, int(np.abs(got - ref).max()))
        self.assertLessEqual(max_err, 2)

    def test_pack_dw_weights_and_params_layouts(self):
        rng = np.random.default_rng(9)
        c = 64
        for k, expected_w_cb in ((3, 384), (5, 1280), (7, 1792)):
            codes = rng.integers(-127, 128, (c, k, k), dtype=np.int8)
            s_w = rng.uniform(0.001, 0.02, c).astype(np.float32)
            bias = rng.uniform(-0.5, 0.5, c).astype(np.float32)
            z_in = rng.integers(0, 200, c).astype(np.float32)
            s_out = rng.uniform(0.01, 0.05, c).astype(np.float32)
            z_out = rng.integers(10, 150, c).astype(np.float32)
            s_pre = np.repeat(rng.uniform(0.01, 0.05, c // 32), 32)
            z_pre = np.repeat(rng.integers(50, 130, c // 32), 32)

            for act_mode, expected_p_cb in (
                ("none", 256),
                ("pc", 640),
                ("g32_u8", 512),
                ("g16_u7", 512),
                ("g32_u7", 384),
            ):
                with self.subTest(k=k, act_mode=act_mode):
                    sp = s_pre if act_mode != "g16_u7" else np.repeat(rng.uniform(0.02, 0.05, c // 16), 16)
                    zp = (
                        np.repeat(rng.integers(20, 60, c // 32), 32)
                        if act_mode == "g32_u7"
                        else (z_pre if act_mode != "g16_u7" else np.repeat(rng.integers(20, 60, c // 16), 16))
                    )
                    gs_m = 16 if act_mode == "g16_u7" else 32
                    so = s_out if act_mode in ("none", "pc") else np.repeat(s_out[::gs_m], gs_m)
                    zo = z_out if act_mode in ("none", "pc") else np.repeat(z_out[::gs_m], gs_m)
                    w_b, p_b, pad_b = pack_dw_weights_and_params(
                        codes,
                        s_w,
                        bias,
                        z_in,
                        so,
                        zo,
                        kernel_size=k,
                        act_mode=act_mode,
                        s_pre=sp if act_mode in ("g32_u8", "g16_u7", "g32_u7") else None,
                        z_pre=zp if act_mode in ("g32_u8", "g16_u7", "g32_u7") else None,
                        act="gelu",
                    )
                    self.assertEqual(len(w_b), (c // 32) * expected_w_cb)
                    self.assertEqual(len(p_b), (c // 32) * expected_p_cb)
                    self.assertEqual(len(pad_b), (c // 32) * 128)
                    if k == 3:
                        wv = np.frombuffer(w_b, dtype=np.int8, count=384).reshape(3, 32, 4)
                        np.testing.assert_array_equal(wv[:, :, :3].transpose(1, 0, 2), codes[:32])
                        self.assertTrue((wv[:, :, 3] == 0).all())
                    elif k == 7:
                        wv = np.frombuffer(w_b, dtype=np.int8, count=1792).reshape(7, 2, 32, 4)
                        np.testing.assert_array_equal(wv[:, 0, :, :].transpose(1, 0, 2), codes[:32, :, :4])
                        np.testing.assert_array_equal(wv[:, 1, :, :3].transpose(1, 0, 2), codes[:32, :, 4:7])
                        self.assertTrue((wv[:, 1, :, 3] == 0).all())

        torch.manual_seed(3)
        mod = nn.Conv2d(64, 64, 5, padding=2, groups=64, bias=True)
        s_in = torch.full((64,), 0.02)
        z_in = torch.full((64,), 100.0)
        s_post = torch.full((64,), 0.03)
        z_post = torch.full((64,), 110.0)
        s_pre = torch.full((64,), 0.025)
        z_pre = torch.full((64,), 120.0)
        for mode, p_len in (("pc", 2 * 640), ("g32_u8", 2 * 512), ("g16_u7", 2 * 512), ("g32_u7", 2 * 384)):
            zp_use = torch.full((64,), 60.0) if mode == "g32_u7" else z_pre
            w_b, p_b, pad_b = pack_dw5x5_silu(
                "dw", mod, {}, s_in, z_in, s_post, z_post, Path("."), silu_mode=mode, s_pre=s_pre, z_pre=zp_use
            )
            self.assertEqual(len(w_b), 2 * 1280)
            self.assertEqual(len(p_b), p_len)
            self.assertEqual(len(pad_b), 2 * 128)

    def test_pack_grouped_sat_conv_matches_pytorch(self):
        rng = np.random.default_rng(11)
        for groups, kh, kw in ((1, 1, 1), (2, 1, 1), (2, 3, 3), (4, 3, 3)):
            with self.subTest(groups=groups, kh=kh, kw=kw):
                ci = 32 * groups
                co = 64 * groups
                ci_g = ci // groups
                co_g = co // groups
                codes = rng.integers(-60, 61, (co, ci_g, kh, kw), dtype=np.int8)
                s_in = np.full(ci, 0.02, dtype=np.float64)
                z_in = rng.integers(80, 160, ci).astype(np.int64)
                s_w = rng.uniform(0.001, 0.004, co).astype(np.float64)
                bias = rng.uniform(-0.5, 0.5, co).astype(np.float64)
                s_out = np.full(co, 0.05, dtype=np.float64)
                z_out = np.full(co, 128.0, dtype=np.float64)

                w_b, b_b, pad_b = pack_grouped_sat_conv(codes, s_w, bias, z_in, s_out, z_out, groups=groups)
                kt = kh * kw * (ci_g // 32)
                col_dst = ((kt * 1024 + 2047) // 2048) * 2048
                self.assertEqual(len(w_b), (co // 32) * col_dst)
                self.assertEqual(len(b_b), (co // 32) * 256)
                self.assertEqual(len(pad_b), (ci // 32) * 128)

                q_in = rng.integers(0, 256, (1, ci, 6, 6), dtype=np.uint8)
                x_real = torch.from_numpy(
                    ((q_in.astype(np.float64) - z_in[None, :, None, None]) * s_in[None, :, None, None]).astype(
                        np.float32
                    )
                )
                w_real = torch.from_numpy(
                    (codes.astype(np.float64) * (s_w[:, None, None, None] / s_in[0])).astype(np.float32)
                )
                conv = nn.Conv2d(ci, co, (kh, kw), padding=kh // 2, groups=groups, bias=True)
                with torch.no_grad():
                    conv.weight.copy_(w_real)
                    conv.bias.copy_(torch.from_numpy(bias.astype(np.float32)))
                    y_ref = conv(x_real).numpy()
                q_ref = np.clip(
                    np.floor(y_ref / s_out[None, :, None, None] + z_out[None, :, None, None] + 0.5), 0, 255
                ).astype(np.uint8)

                blocks = np.frombuffer(b_b, dtype="<i4").reshape(co // 32, 2, 32)
                x_pad = np.pad(q_in, ((0, 0), (0, 0), (kh // 2, kh // 2), (kw // 2, kw // 2)), mode="constant")
                for c_idx in range(ci):
                    if kh > 1:
                        x_pad[0, c_idx, 0, :] = z_in[c_idx]
                        x_pad[0, c_idx, -1, :] = z_in[c_idx]
                        x_pad[0, c_idx, :, 0] = z_in[c_idx]
                        x_pad[0, c_idx, :, -1] = z_in[c_idx]
                q_got = np.zeros_like(q_ref)
                for g in range(groups):
                    i0, i1 = g * ci_g, (g + 1) * ci_g
                    o0, o1 = g * co_g, (g + 1) * co_g
                    patches = []
                    for y in range(6):
                        for x in range(6):
                            p = x_pad[0, i0:i1, y : y + kh, x : x + kw].transpose(1, 2, 0).reshape(-1)
                            patches.append(p)
                    im2col = np.stack(patches, axis=0).astype(np.int64)
                    wg = codes[o0:o1].reshape(co_g, ci_g, kh * kw).transpose(0, 2, 1).reshape(co_g, -1).astype(np.int64)
                    sums = im2col @ wg.T
                    for cb_local in range(co_g // 32):
                        cb = (o0 // 32) + cb_local
                        words = torch.from_numpy(blocks[cb].astype(np.int64))
                        s_t = torch.from_numpy(sums[:, cb_local * 32 : (cb_local + 1) * 32].T[None])
                        q_cb = saturated_uint8(s_t, words).numpy()[0].reshape(32, 6, 6)
                        q_got[0, cb * 32 : (cb + 1) * 32] = q_cb
                max_diff = int(np.abs(q_got.astype(np.int32) - q_ref.astype(np.int32)).max())
                self.assertLessEqual(max_diff, 1)

    def test_conv_transpose_2x2_and_4x4_equivalence(self):
        torch.manual_seed(99)
        for ci, co, h, w in ((32, 32, 8, 8), (64, 48, 7, 9)):
            x = torch.randn(2, ci, h, w)
            ct2 = nn.ConvTranspose2d(ci, co, kernel_size=2, stride=2, padding=0, bias=True)
            c1 = conv_transpose_2x2_s2_to_conv1x1(ct2.weight, ct2.bias)
            co_pad = ((co + 31) // 32) * 32
            y_ref2 = ct2(x)
            y_got2 = _depth_to_space_2x(c1(x), co_pad)[:, :co]
            torch.testing.assert_close(y_got2, y_ref2, atol=1e-5, rtol=1e-5)

            ct4 = nn.ConvTranspose2d(ci, co, kernel_size=4, stride=2, padding=1, bias=True)
            c3 = conv_transpose_4x4_s2_to_conv3x3(ct4.weight, ct4.bias)
            y_ref4 = ct4(x)
            y_got4 = _depth_to_space_2x(c3(x), co_pad)[:, :co]
            torch.testing.assert_close(y_got4, y_ref4, atol=1e-5, rtol=1e-5)

    def test_pack_dw_hmx_weights_matches_pytorch(self):
        rng = np.random.default_rng(17)
        c = 64
        for k in (3, 5):
            with self.subTest(k=k):
                codes = rng.integers(-60, 61, (c, 1, k, k), dtype=np.int8)
                s_in = np.full(c, 0.02, dtype=np.float64)
                z_in = rng.integers(80, 160, c).astype(np.int64)
                s_w = rng.uniform(0.001, 0.004, c).astype(np.float64)
                bias = rng.uniform(-0.5, 0.5, c).astype(np.float64)
                s_out = np.full(c, 0.05, dtype=np.float64)
                z_out = np.full(c, 128.0, dtype=np.float64)

                w_b, b_b, pad_b = pack_dw_hmx_weights(codes, s_w, bias, z_in, s_out, z_out)
                kt = k * k
                col_dst = ((kt * 1024 + 2047) // 2048) * 2048
                self.assertEqual(len(w_b), (c // 32) * col_dst)
                self.assertEqual(len(b_b), (c // 32) * 256)
                self.assertEqual(len(pad_b), (c // 32) * 128)

                h, w = 8, 8
                q_in = rng.integers(0, 256, (1, c, h, w), dtype=np.uint8)
                x_real = torch.from_numpy(
                    ((q_in.astype(np.float64) - z_in[None, :, None, None]) * s_in[None, :, None, None]).astype(
                        np.float32
                    )
                )
                w_real = torch.from_numpy((codes.astype(np.float64) * (s_w[:, None, None, None] / s_in[0])).astype(np.float32))
                conv = nn.Conv2d(c, c, k, padding=k // 2, groups=c, bias=True)
                with torch.no_grad():
                    conv.weight.copy_(w_real)
                    conv.bias.copy_(torch.from_numpy(bias.astype(np.float32)))
                    y_ref = conv(x_real).numpy()
                q_ref = np.clip(
                    np.floor(y_ref / s_out[None, :, None, None] + z_out[None, :, None, None] + 0.5), 0, 255
                ).astype(np.uint8)

                pad = k // 2
                x_pad = np.empty((c, h + 2 * pad, w + 2 * pad), dtype=np.int64)
                for ch in range(c):
                    x_pad[ch] = z_in[ch]
                    x_pad[ch, pad : pad + h, pad : pad + w] = q_in[0, ch]
                sums = np.zeros((c, h * w), dtype=np.int64)
                for dy in range(k):
                    for dx in range(k):
                        sums += (
                            x_pad[:, dy : dy + h, dx : dx + w].reshape(c, h * w)
                            * codes[:, 0, dy, dx].astype(np.int64)[:, None]
                        )
                blocks = np.frombuffer(b_b, dtype="<i4").reshape(c // 32, 2, 32)
                q_got = np.zeros_like(q_ref)
                for cb in range(c // 32):
                    words = torch.from_numpy(blocks[cb].astype(np.int64))
                    s_t = torch.from_numpy(sums[cb * 32 : (cb + 1) * 32][None])
                    q_got[0, cb * 32 : (cb + 1) * 32] = saturated_uint8(s_t, words).numpy()[0].reshape(32, h, w)
                max_diff = int(np.abs(q_got.astype(np.int32) - q_ref.astype(np.int32)).max())
                self.assertLessEqual(max_diff, 1)

    def test_pack_dw7x7_toeplitz_hmx_matches_pytorch(self):
        rng = np.random.default_rng(23)
        c = 64
        codes = rng.integers(-60, 61, (c, 1, 7, 7), dtype=np.int8)
        s_in = np.full(c, 0.02, dtype=np.float64)
        z_in = rng.integers(60, 190, c).astype(np.int64)
        s_w = rng.uniform(0.001, 0.004, c).astype(np.float64)
        bias = rng.uniform(-0.5, 0.5, c).astype(np.float64)
        s_out = rng.uniform(0.03, 0.08, c).astype(np.float64)
        z_out = rng.integers(80, 170, c).astype(np.float64)

        tpl_b, b_b, pad_b = pack_dw7x7_toeplitz_hmx(codes, s_w, bias, z_in, s_out, z_out)
        self.assertEqual(len(tpl_b), c * 7 * 64)
        self.assertEqual(len(b_b), c * 256)
        self.assertEqual(len(pad_b), (c // 32) * 128)

        q_in = rng.integers(0, 256, (1, c, 32, 32), dtype=np.uint8)
        x_real = torch.from_numpy(
            ((q_in.astype(np.float64) - z_in[None, :, None, None]) * s_in[None, :, None, None]).astype(np.float32)
        )
        w_real = torch.from_numpy((codes.astype(np.float64) * (s_w[:, None, None, None] / s_in[0])).astype(np.float32))
        conv = nn.Conv2d(c, c, 7, padding=3, groups=c, bias=True)
        with torch.no_grad():
            conv.weight.copy_(w_real)
            conv.bias.copy_(torch.from_numpy(bias.astype(np.float32)))
            y_ref = conv(x_real).numpy()
        q_ref = np.clip(
            np.floor(y_ref / s_out[None, :, None, None] + z_out[None, :, None, None] + 0.5), 0, 255
        ).astype(np.uint8)

        templates = np.frombuffer(tpl_b, dtype=np.int8).reshape(c, 7, 64)
        blocks = np.frombuffer(b_b, dtype="<i4").reshape(c, 2, 32)
        q_got = np.zeros_like(q_ref)
        for ch in range(c):
            x_vpad = np.full((38, 32), int(z_in[ch]), dtype=np.int64)
            x_vpad[3:35, :] = q_in[0, ch]
            sums = np.zeros((32, 32), dtype=np.int64)
            for dy in range(7):
                t = np.zeros(128, dtype=np.int8)
                t[:64] = templates[ch, dy]
                w_mat = np.zeros((32, 32), dtype=np.int64)
                for r in range(8):
                    vec = np.zeros(128, dtype=np.int8)
                    if r == 0:
                        vec[: 128 - 12] = t[12:]
                    else:
                        sh = 16 * r - 12
                        vec[sh:] = t[: 128 - sh]
                    w_mat[4 * r : 4 * r + 4, :] = vec.reshape(32, 4).T
                sums += x_vpad[dy : dy + 32, :] @ w_mat
            words = torch.from_numpy(blocks[ch].astype(np.int64))
            q_got[0, ch] = saturated_uint8(torch.from_numpy(sums.T[None]), words).numpy()[0].T

        max_diff = int(np.abs(q_got.astype(np.int32) - q_ref.astype(np.int32)).max())
        self.assertLessEqual(max_diff, 1)
        for cy, cx in ((0, 0), (0, 31), (31, 0), (31, 31)):
            corner_diff = int(np.abs(q_got[0, :, cy, cx].astype(np.int32) - q_ref[0, :, cy, cx].astype(np.int32)).max())
            self.assertLessEqual(corner_diff, 1)

    def test_pack_fast_add_params_bit_exact(self):
        rng = np.random.default_rng(31)
        c = 64
        z_a = rng.integers(0, 256, c, dtype=np.uint8)
        z_r = rng.integers(0, 256, c, dtype=np.uint8)

        raw_1zp = pack_fast_add_params(z_a)
        self.assertEqual(len(raw_1zp), (c // 32) * 128)
        za_unpacked = np.frombuffer(raw_1zp, dtype=np.uint8).reshape(c, 4)
        self.assertTrue((za_unpacked == z_a[:, None]).all())

        raw_2zp = pack_fast_add_two_zp_params(z_a, z_r)
        self.assertEqual(len(raw_2zp), (c // 32) * 256)
        pairs = np.frombuffer(raw_2zp, dtype=np.uint8).reshape(c // 32, 2, 32, 4)
        self.assertTrue((pairs[:, 0].reshape(c, 4) == z_a[:, None]).all())
        self.assertTrue((pairs[:, 1].reshape(c, 4) == z_r[:, None]).all())

        def sub_sat(u: np.ndarray, v: np.ndarray) -> np.ndarray:
            return np.maximum(u.astype(np.int32) - v.astype(np.int32), 0).astype(np.uint8)

        def add_sat(u: np.ndarray, v: np.ndarray) -> np.ndarray:
            return np.minimum(u.astype(np.int32) + v.astype(np.int32), 255).astype(np.uint8)

        qa = rng.integers(0, 256, (1000, c), dtype=np.uint8)
        qr = rng.integers(0, 256, (1000, c), dtype=np.uint8)

        got_1zp = sub_sat(add_sat(qr, sub_sat(qa, z_a)), sub_sat(z_a, qa))
        ref_1zp = np.clip(qr.astype(np.int32) + qa.astype(np.int32) - z_a.astype(np.int32), 0, 255).astype(np.uint8)
        np.testing.assert_array_equal(got_1zp, ref_1zp)

        got_2zp = sub_sat(sub_sat(add_sat(sub_sat(qa, z_a), sub_sat(qr, z_r)), sub_sat(z_a, qa)), sub_sat(z_r, qr))
        ref_2zp = np.clip(
            (qa.astype(np.int32) - z_a.astype(np.int32)) + (qr.astype(np.int32) - z_r.astype(np.int32)), 0, 255
        ).astype(np.uint8)
        np.testing.assert_array_equal(got_2zp, ref_2zp)

    def test_pack_sat_conv_silu_g32_u7(self):
        import tempfile

        torch.manual_seed(55)
        mod = nn.Conv2d(32, 64, 1, bias=True)
        H = torch.eye(32, dtype=torch.float32)
        s_in = torch.full((32,), 0.02)
        z_in = torch.full((32,), 100.0)
        s_pre = torch.cat([torch.full((32,), 0.04), torch.full((32,), 0.06)])
        z_pre = torch.cat([torch.full((32,), 50.0), torch.full((32,), 40.0)])
        s_post = torch.cat([torch.full((32,), 0.02), torch.full((32,), 0.03)])
        z_post = torch.cat([torch.full((32,), 14.0), torch.full((32,), 10.0)])

        with tempfile.TemporaryDirectory() as td:
            w_b, ob_b, aux_b, pad_b = pack_sat_conv_silu(
                "test_g32_u7",
                mod,
                {"H": H},
                s_in,
                z_in,
                s_pre,
                z_pre,
                s_post,
                z_post,
                device="cpu",
                out_dir=Path(td),
                silu_mode="g32_u7",
            )
            self.assertEqual(len(ob_b), 2 * 256)
            self.assertEqual(len(aux_b), 2 * 128)
            self.assertEqual(len(pad_b), 128)
            expected_lut = pack_unary_vlut(
                s_pre, z_pre, s_post, z_post, "g32_u7", torch.ones(64, dtype=torch.bool), act="silu"
            )
            self.assertEqual(aux_b, expected_lut)


if __name__ == "__main__":
    unittest.main()
