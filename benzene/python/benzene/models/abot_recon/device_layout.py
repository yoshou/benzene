"""Device (Hexagon) layouts of ABot-Recon's weights for the benzene runtime (dsp/models/abot_recon).

The VGGT port's blobs (benzene.models.vggt.device_layout.Layout) for what ABot-Recon shares with VGGT's architecture,
made of ABot-Recon's checkpoint and quantized weights: the DINOv2 blocks. ABot-Recon's own blobs (protocol.h
abot_recon):

  decoder block  VGGT's block blob (vision_transformer::block_part) whose qkv stream holds the attention output gate's
                 gate_proj as a fourth group (q, k, v, gate; the gate's bias 0): one GEMM on norm1's output, the two
                 layers' shared SmoothQuant vector (recipes.smoothing_group); a global block's q / k dims (rows of
                 qkv, its bias, the q / k norms) in ROPE3D_LANES order
  head block     a head decoder's block as VGGT's block blob (no LayerScale: ones; no QK norm: zeros)
  head           abot_recon::head_part: projects (W8A8), linear_out and the point / confidence head's projection (fp16
                 GEMM streams; the projection's columns zero-padded to whole 32-column blocks)
  pose           abot_recon::camera_part, refiner_part, temporal_part (fp32): the adjacent pose head, the rotation
                 refiner's attention with its frame projection folded into its keys and values (in float64)
  tail           DINOv2's final norm, the decoder's register tokens, the DINOv2 patch embedding

ROPE3D_LANES: the device's 3D RoPE rotates lanes i and i + 16 of each 32-lane half of a head together (gemm_w8a8
Output::rope_axes, dsp/models/abot_recon/decoder.cpp); the checkout rotates the dim pairs (2p, 2p + 1)
(abot_recon.modeling.streaming.rope3d.apply_rotary_emb): pair p goes to lanes (p % 16, p % 16 + 16) of half p / 16. q
and k permuted alike keep every score; v is not permuted.
"""

from __future__ import annotations

import numpy as np
import torch

from benzene.kernels.gemm_fp16 import gemm_fp16_stream
from benzene.kernels.gemm_w8a8 import fp16_scales, gemm_w8a8_stream, int8_codes
from benzene.model_file import pack_parts

from ..vggt.device_layout import Layout
from .paths import CHECKPOINT

HEADS = 16
HEAD_DIMS = 64
PIXELS = 14 * 14


def _rope3d_lanes() -> np.ndarray:
    """perm [64]: device lane L of a head holds the checkout's dim perm[L]."""
    perm = np.zeros(HEAD_DIMS, np.int64)
    for pair in range(HEAD_DIMS // 2):
        lane = 32 * (pair // 16) + pair % 16
        perm[lane], perm[lane + 16] = 2 * pair, 2 * pair + 1
    assert sorted(perm.tolist()) == list(range(HEAD_DIMS))
    return perm


ROPE3D_LANES = _rope3d_lanes()


def qk_rows(rope3d: bool) -> np.ndarray:
    """The qkv rows in device order: q and k per head in ROPE3D_LANES order (rope3d), v as is."""
    lanes = ROPE3D_LANES if rope3d else np.arange(HEAD_DIMS)
    head = (np.arange(HEADS)[:, None] * HEAD_DIMS + lanes[None, :]).reshape(-1)
    return np.concatenate([head, 1024 + head, 2048 + np.arange(1024)])


def padded(rows: np.ndarray) -> np.ndarray:
    """rows [N, ...] zero-padded to a multiple of 32 rows."""
    pad = (-rows.shape[0]) % 32
    return np.pad(rows, [(0, pad)] + [(0, 0)] * (rows.ndim - 1))


class AbotReconLayout(Layout):
    """Layout with ABot-Recon's own blobs."""

    def blob_decoder_block(self, recipe: str, pre: str, rope3d: bool) -> tuple[bytes, np.ndarray]:
        """A decoder block (pre e.g. 'decoder.7.'; rope3d: a global block)."""
        t = self.tensor
        rows = qk_rows(rope3d)
        ls1, ls2 = t(pre + "ls1.gamma"), t(pre + "ls2.gamma")
        i_qkv = self.inv_smooth(recipe, pre + "attn.qkv")
        assert np.array_equal(self.inv_smooth(recipe, pre + "attn.gate_proj"), i_qkv), \
            f"{pre}: qkv and gate_proj must share their SmoothQuant vector (one fused GEMM; recipes.smoothing_group)"
        qkv_codes, qkv_scales = int8_codes(self.record(recipe, pre + "attn.qkv"))
        gate_codes, gate_scales = int8_codes(self.record(recipe, pre + "attn.gate_proj"))
        codes = np.concatenate([qkv_codes[rows], gate_codes])
        scales = np.concatenate([qkv_scales[rows], gate_scales]).astype(np.float32)
        bias = np.concatenate([t(pre + "attn.qkv.bias")[rows], np.zeros(1024, np.float32)])
        o, o_s = self.w8a8_linear(recipe, pre + "attn.proj", ls1)
        fc1, fc1_s = self.w8a8_linear(recipe, pre + "mlp.fc1")
        fc2, fc2_s = self.w8a8_linear(recipe, pre + "mlp.fc2", ls2)
        i_fc1 = self.inv_smooth(recipe, pre + "mlp.fc1")
        lanes = ROPE3D_LANES if rope3d else np.arange(HEAD_DIMS)
        qk = np.concatenate([t(pre + f"attn.{n}_norm.{p}")[lanes] for n in "qk" for p in ("weight", "bias")])
        return pack_parts([gemm_w8a8_stream(codes), scales, bias,
                           o, o_s, t(pre + "attn.proj.bias") * ls1,
                           fc1, fc1_s, t(pre + "mlp.fc1.bias"),
                           fc2, fc2_s, t(pre + "mlp.fc2.bias") * ls2,
                           t(pre + "norm1.weight") * i_qkv, t(pre + "norm1.bias") * i_qkv,
                           fp16_scales(self.inv_smooth(recipe, pre + "attn.proj")),
                           t(pre + "norm2.weight") * i_fc1, t(pre + "norm2.bias") * i_fc1,
                           fp16_scales(self.inv_smooth(recipe, pre + "mlp.fc2"), paired=True), qk])

    def blob_head_block(self, recipe: str, pre: str) -> tuple[bytes, np.ndarray]:
        """A head decoder's block (pre e.g. 'point_decoder.blocks.2.'): no LayerScale, no QK norm."""
        t = self.tensor
        qkv, qkv_s = self.w8a8_linear(recipe, pre + "attn.qkv")
        o, o_s = self.w8a8_linear(recipe, pre + "attn.proj")
        fc1, fc1_s = self.w8a8_linear(recipe, pre + "mlp.fc1")
        fc2, fc2_s = self.w8a8_linear(recipe, pre + "mlp.fc2")
        i_qkv, i_fc1 = self.inv_smooth(recipe, pre + "attn.qkv"), self.inv_smooth(recipe, pre + "mlp.fc1")
        return pack_parts([qkv, qkv_s, t(pre + "attn.qkv.bias"),
                           o, o_s, t(pre + "attn.proj.bias"),
                           fc1, fc1_s, t(pre + "mlp.fc1.bias"),
                           fc2, fc2_s, t(pre + "mlp.fc2.bias"),
                           t(pre + "norm1.weight") * i_qkv, t(pre + "norm1.bias") * i_qkv,
                           fp16_scales(self.inv_smooth(recipe, pre + "attn.proj")),
                           t(pre + "norm2.weight") * i_fc1, t(pre + "norm2.bias") * i_fc1,
                           fp16_scales(self.inv_smooth(recipe, pre + "mlp.fc2"), paired=True),
                           np.zeros(256, np.float32)])

    def blob_head(self, recipe: str, decoder: str, head: str | None) -> tuple[bytes, np.ndarray]:
        """A head decoder's projections (decoder e.g. 'point_decoder', head 'point_head' or None for the camera)."""
        t = self.tensor
        projects, projects_s = self.w8a8_linear(recipe, decoder + ".projects")
        out = gemm_fp16_stream(t(decoder + ".linear_out.weight"), t(decoder + ".linear_out.bias"))
        prediction = b""
        if head is not None:
            prediction = gemm_fp16_stream(padded(t(head + ".proj.weight")), padded(t(head + ".proj.bias")))
        return pack_parts([projects, projects_s, t(decoder + ".projects.bias"),
                           fp16_scales(self.inv_smooth(recipe, decoder + ".projects")), out, prediction])

    @staticmethod
    def _mlp(t, m: str) -> list:
        """Sequential m (LayerNorm, Linear, ReLU, Linear, ReLU): the norm's weight and bias, the Linears' weights and
        biases."""
        return [t(m + "0.weight"), t(m + "0.bias"), t(m + "1.weight"), t(m + "1.bias"), t(m + "3.weight"),
                t(m + "3.bias")]

    def blob_pose(self) -> tuple[bytes, np.ndarray]:
        """The adjacent pose head's own MLPs (protocol.h abot_recon::camera_part)."""
        t, p = self.tensor, "camera_head."
        return pack_parts([*self._mlp(t, p + "frame_descriptor."),
                           t(p + "pair_mlp.0.weight"), t(p + "pair_mlp.0.bias"),
                           t(p + "pair_mlp.2.weight"), t(p + "pair_mlp.2.bias"),
                           t(p + "delta_t_head.weight"), t(p + "delta_t_head.bias"),
                           t(p + "delta_q_head.weight"), t(p + "delta_q_head.bias")])

    def blob_refiner(self) -> tuple[bytes, np.ndarray]:
        """The rotation refiner's descriptor and query MLPs and attention (abot_recon::refiner_part), the frame
        projection folded into the attention's keys and values."""
        t, r = self.tensor, "camera_head.rot_correction."
        in_w = t(r + "frame_attn.in_proj_weight").astype(np.float64)
        in_b = t(r + "frame_attn.in_proj_bias").astype(np.float64)
        w_q, w_k, w_v = in_w[:512], in_w[512:1024], in_w[1024:]
        b_q, b_k, b_v = in_b[:512], in_b[512:1024], in_b[1024:]
        w_frame = t(r + "frame_proj.weight").astype(np.float64)
        memory_bias = t(r + "frame_proj.bias").astype(np.float64)[None, :] + t(r + "frame_role_embed")  # [2][512]
        return pack_parts([*self._mlp(t, r + "desc_proj."), *self._mlp(t, r + "frame_query_proj."),
                           w_q, b_q, w_k @ w_frame, memory_bias @ w_k.T + b_k, w_v @ w_frame, memory_bias @ w_v.T + b_v,
                           t(r + "frame_attn.out_proj.weight"), t(r + "frame_attn.out_proj.bias"),
                           t(r + "frame_norm.weight"), t(r + "frame_norm.bias")])

    def blob_temporal(self) -> tuple[bytes, np.ndarray]:
        """The rotation refiner's fusion MLP and gated temporal convolution (abot_recon::temporal_part)."""
        t, r = self.tensor, "camera_head.rot_correction."
        return pack_parts([*self._mlp(t, r + "fuse_proj."), t(r + "age_embed.weight"),
                           t(r + "conv.weight")[:, 0, :], t(r + "conv.bias"),
                           t(r + "gate.weight")[:, 0, :], t(r + "gate.bias"),
                           t(r + "out.weight"), t(r + "out.bias")])

    def blob_tail(self) -> tuple[bytes, np.ndarray]:
        """DINOv2's final norm, the decoder's register tokens [5][1024], the DINOv2 patch embedding as the fp16 GEMM
        stream (K = 3 x 14 x 14 = 588 inputs zero-padded to 640; protocol.h abot_recon::tail_part)."""
        t = self.tensor
        pw = t("encoder.patch_embed.proj.weight").reshape(1024, 588)
        return pack_parts([t("encoder.norm.weight"), t("encoder.norm.bias"), t("register_token").reshape(5, 1024),
                           gemm_fp16_stream(np.pad(pw, ((0, 0), (0, 640 - 588))), t("encoder.patch_embed.proj.bias"))])


_CKPT = None


def ckpt(name: str) -> np.ndarray:
    """A tensor of ABot-Recon's checkpoint by its module name in runner.load_model's model, as fp32 numpy."""
    global _CKPT
    if _CKPT is None:
        from safetensors import safe_open

        _CKPT = safe_open(str(CHECKPOINT), "pt")
    return _CKPT.get_tensor(name).float().numpy()


def _rec(recipe: str, name: str) -> dict:
    from .recipes import RECIPES, cache_path, spec_of

    spec = spec_of(RECIPES[recipe][1], name)
    assert spec is not None and spec.get("a8"), f"{name}: not a W8A8 layer of {recipe}"
    return torch.load(cache_path(name, spec)[0])


ABOT_RECON = AbotReconLayout(ckpt, _rec)
