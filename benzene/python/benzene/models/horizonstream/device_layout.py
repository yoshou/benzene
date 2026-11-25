"""Device (Hexagon) layouts of HorizonStream's weights for the benzene runtime (dsp/models/horizonstream).

The VGGT port's blobs (benzene.models.vggt.device_layout.Layout) for what HorizonStream shares with VGGT's
architecture, made of HorizonStream's checkpoint and quantized weights (module names without "horizonstream."): the
DINOv2 blocks, the camera head (cam_decoder), the DPT head (dpt_decoder). HorizonStream's own blobs:

  aggregator block  VGGT's block blob (protocol.h vision_transformer::block_part) with every head's q / k dims (rows of
                    qkv, its bias, the q / k norms) in ROPE_PAIRS order, then the headwise gate: gate_proj.weight times
                    the qkv smoothing vector (the device averages norm1's smoothed output), its bias
                    (horizonstream::block_part); the DINOv2 blocks carry a zero gate
  KDA block         horizonstream::kda_part
  tail              DINOv2's final norm, the metric readout token, the pose tokens, the patch embedding
  metric head       the metric readout head's Linear weights and biases (fp32)

ROPE_PAIRS: the device's 3D RoPE rotates lanes i and i + 16 of each 32-lane half of a head together, by one position
axis each (dsp/models/horizonstream/aggregator.cpp kLanePairs); the checkout rotates the halves of each part of a head's
21 / 21 / 22 dims (time, row, column: pairs (d, d + 10), (21 + d, 31 + d), (42 + d, 53 + d), dims 20 and 41 unrotated).
q and k permuted alike keep every score; v is not permuted.
"""

from __future__ import annotations

import numpy as np
import torch

from benzene.kernels.gemm_fp16 import gemm_fp16_stream
from benzene.kernels.gemm_w8a8 import gemm_w8a8_stream, int8_codes
from benzene.model_file import pack_parts

from ..vggt.device_layout import Layout
from .paths import CHECKPOINT

HEADS = 16
HEAD_DIMS = 64
GATE_PARTS = 2  # horizonstream::block_part beyond vision_transformer's
LOW_RANK = 64
LOW_RANK_COLUMNS = 160  # protocol.h kKdaLowRankColumns: f_proj.0 | g_proj.0 | b_proj, zeros


def _rope_pairs() -> np.ndarray:
    """perm [64]: device lane L of a head holds the checkout's dim perm[L]."""
    pairs = ([(d, d + 10) for d in range(10)] + [(21 + d, 31 + d) for d in range(10)] +
             [(42 + d, 53 + d) for d in range(11)] + [(20, 41)])  # t, y, x, the unrotated dims
    perm = np.zeros(HEAD_DIMS, np.int64)
    for slot, (first, second) in enumerate(pairs):
        lane = 32 * (slot // 16) + slot % 16
        perm[lane], perm[lane + 16] = first, second
    assert sorted(perm.tolist()) == list(range(HEAD_DIMS))
    return perm


ROPE_PAIRS = _rope_pairs()


def qk_rows() -> np.ndarray:
    """The qkv rows in device order: q and k per head in ROPE_PAIRS order, v as is."""
    head = (np.arange(HEADS)[:, None] * HEAD_DIMS + ROPE_PAIRS[None, :]).reshape(-1)
    return np.concatenate([head, 1024 + head, 2048 + np.arange(1024)])


class HorizonStreamLayout(Layout):
    """Layout with HorizonStream's own blobs."""

    def blob_block(self, recipe: str, pre: str, agg: bool) -> tuple[bytes, np.ndarray]:
        """A DINOv2 block (agg False; zero gate) or an aggregator block (agg True: RoPE pairs, gate)."""
        if not agg:
            data, offsets = super().blob_block(recipe, pre, False)
            return pack_parts([*self._unpacked(data, offsets),
                               np.zeros((HEADS, 1024), np.float32), np.zeros(HEADS, np.float32)])
        t = self.tensor
        rows = qk_rows()
        ls1, ls2 = t(pre + "ls1.gamma"), t(pre + "ls2.gamma")
        codes, scales = int8_codes(self.record(recipe, pre + "attn.qkv"))
        qkv = gemm_w8a8_stream(codes[rows])
        qkv_s = scales[rows].astype(np.float32)
        o, o_s = self.w8a8_linear(recipe, pre + "attn.proj", ls1)
        fc1, fc1_s = self.w8a8_linear(recipe, pre + "mlp.fc1")
        fc2, fc2_s = self.w8a8_linear(recipe, pre + "mlp.fc2", ls2)
        i_qkv, i_fc1 = self.inv_smooth(recipe, pre + "attn.qkv"), self.inv_smooth(recipe, pre + "mlp.fc1")
        qk = np.concatenate([t(pre + f"attn.{n}_norm.{p}")[ROPE_PAIRS] for n in "qk" for p in ("weight", "bias")])
        gate = t(pre + "attn.gate_proj.weight") / i_qkv[None, :]  # times the smoothing vector
        return pack_parts([qkv, qkv_s, t(pre + "attn.qkv.bias")[rows],
                           o, o_s, t(pre + "attn.proj.bias") * ls1,
                           fc1, fc1_s, t(pre + "mlp.fc1.bias"),
                           fc2, fc2_s, t(pre + "mlp.fc2.bias") * ls2,
                           t(pre + "norm1.weight") * i_qkv, t(pre + "norm1.bias") * i_qkv,
                           self.inv_smooth(recipe, pre + "attn.proj"),
                           t(pre + "norm2.weight") * i_fc1, t(pre + "norm2.bias") * i_fc1,
                           self.inv_smooth(recipe, pre + "mlp.fc2"), qk,
                           gate.astype(np.float32), t(pre + "attn.gate_proj.bias")])

    @staticmethod
    def _unpacked(data: bytes, offsets: np.ndarray) -> list:
        """A packed blob's parts as bytes again (to extend it)."""
        ends = list(offsets[1:]) + [len(data)]
        return [data[int(a):int(b)] for a, b in zip(offsets, ends)]

    def blob_trunk_block(self, recipe: str, pre: str) -> tuple[bytes, np.ndarray]:
        """A camera head trunk block: VGGT's block blob (vision_transformer::block_part, no gate)."""
        return super().blob_block(recipe, pre, False)

    def blob_kda(self, recipe: str, pre: str) -> tuple[bytes, np.ndarray]:
        """A KDA block (protocol.h horizonstream::kda_part); pre e.g. 'agg_regator.global_gla_blocks.4.'."""
        t = self.tensor
        g = pre + "attn.gla."
        ls1, ls2 = t(pre + "ls1.gamma"), t(pre + "ls2.gamma")
        records = [self.record(recipe, g + f"{n}_proj") for n in "qkv"]
        inverse_smooth = self.inv_smooth(recipe, g + "q_proj")
        assert all(np.array_equal(self.inv_smooth(recipe, g + f"{n}_proj"), inverse_smooth) for n in "kv"), \
            f"{g}: q / k / v must share their SmoothQuant vector (one fused GEMM; recipes.smoothing_group)"
        codes = np.concatenate([int8_codes(r)[0] for r in records])
        scales = np.concatenate([int8_codes(r)[1] for r in records]).astype(np.float32)
        o, o_s = self.w8a8_linear(recipe, g + "o_proj", ls1)
        fc1, fc1_s = self.w8a8_linear(recipe, pre + "mlp.fc1")
        fc2, fc2_s = self.w8a8_linear(recipe, pre + "mlp.fc2", ls2)
        i_fc1 = self.inv_smooth(recipe, pre + "mlp.fc1")
        low_rank = np.zeros((LOW_RANK_COLUMNS, 1024), np.float32)
        low_rank[:LOW_RANK] = t(g + "f_proj.0.weight")
        low_rank[LOW_RANK : 2 * LOW_RANK] = t(g + "g_proj.0.weight")
        low_rank[2 * LOW_RANK : 2 * LOW_RANK + HEADS] = t(g + "b_proj.weight")
        convolutions = np.stack([t(g + f"{n}_conv1d.weight")[:, 0, :].T for n in "qkv"])  # [3][4][1024]
        return pack_parts([t(pre + "norm1.weight"), t(pre + "norm1.bias"),
                           gemm_w8a8_stream(codes), scales, inverse_smooth,
                           gemm_fp16_stream(low_rank, np.zeros(LOW_RANK_COLUMNS, np.float32)),
                           gemm_fp16_stream(t(g + "f_proj.1.weight"), np.zeros(1024, np.float32)),
                           gemm_fp16_stream(t(g + "g_proj.1.weight"), t(g + "g_proj.1.bias")),
                           np.ascontiguousarray(convolutions, np.float32),
                           np.exp(t(g + "A_log")).astype(np.float32), t(g + "dt_bias"), t(g + "o_norm.weight"),
                           o, o_s, self.inv_smooth(recipe, g + "o_proj"),
                           t(pre + "norm2.weight") * i_fc1, t(pre + "norm2.bias") * i_fc1,
                           fc1, fc1_s, t(pre + "mlp.fc1.bias"),
                           fc2, fc2_s, t(pre + "mlp.fc2.bias") * ls2,
                           self.inv_smooth(recipe, pre + "mlp.fc2")])

    def blob_tail(self) -> tuple[bytes, np.ndarray]:
        """DINOv2 final norm, the metric readout token, the pose tokens [2][32][1024], the DINOv2 patch embedding as the
        fp16 GEMM stream (K = 3 x 14 x 14 = 588 inputs zero-padded to 640; protocol.h horizonstream::tail_part)."""
        t = self.tensor
        pe = "agg_regator.patch_embed."
        pw = t(pe + "patch_embed.proj.weight").reshape(1024, 588)
        return pack_parts([t(pe + "norm.weight"), t(pe + "norm.bias"),
                           t("agg_regator.metric_readout_token").reshape(1024),
                           t("agg_regator.pose_token").reshape(2, 32, 1024),
                           gemm_fp16_stream(np.pad(pw, ((0, 0), (0, 640 - 588))), t(pe + "patch_embed.proj.bias"))])

    def blob_metric(self) -> tuple[bytes, np.ndarray]:
        """The metric readout head (protocol.h horizonstream::metric_part)."""
        t = self.tensor
        return pack_parts([t(f"metric_readout_head.{i}.{p}") for i in (0, 2, 4) for p in ("weight", "bias")])


_CKPT = None


def ckpt(name: str) -> np.ndarray:
    """A tensor of HorizonStream's checkpoint by its module name in runner.load_model's model, as fp32 numpy."""
    global _CKPT
    if _CKPT is None:
        _CKPT = torch.load(CHECKPOINT, map_location="cpu", weights_only=True, mmap=True)["model"]
    return _CKPT["horizonstream." + name].float().numpy()


def _rec(recipe: str, name: str) -> dict:
    from .recipes import RECIPES, cache_path, spec_of

    spec = spec_of(RECIPES[recipe][1], name)
    assert spec is not None and spec.get("a8"), f"{name}: not a W8A8 layer of {recipe}"
    return torch.load(cache_path(name, spec)[0])


HORIZONSTREAM = HorizonStreamLayout(ckpt, _rec)
