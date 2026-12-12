"""Device (Hexagon) layouts of the RoMa v2 weights for the benzene runtime (dsp/models/romav2).

The weight streams are the kernels' (benzene.kernels), the part packing the model file's (benzene.model_file). The
tensors come from the checkpoint (paths.WEIGHTS) by RoMa v2's module names, the W8A8 layers from the recipe's cached
records (recipes.weight_record).

Transformer blocks (benzene protocol.h vision_transformer::block_part), DINOv3's and the matcher's ViT-B's: the fused
qkv stream with each head's q and k dimensions in the device's RoPE order (ROPE_ORDER: DINOv3's rotate-half pairs
(d, d + 32) as the kernel's pairs 16 lanes apart within a half, the first half the rows' angles), the key bias zeroed
where the checkpoint masks it (DINOv3's LinearKMaskedBias); proj and fc2 with LayerScale (DINOv3) in their column scales
and biases; the norms times the smoothing inverses of the GEMMs they feed; no QK norm (zeros).
"""

from __future__ import annotations

from functools import cache

import numpy as np
import torch

from benzene.kernels.gemm_fp16 import gemm_fp16_stream
from benzene.kernels.gemm_w8a8 import fp16_scales, gemm_w8a8_stream, int8_codes
from benzene.model_file import pack_parts

from ..vggt.device_layout import DPT_CONVS, Layout
from .calibrate import input_name
from .paths import OUT_DIR, WEIGHTS

HEAD = 64
ROPE_ORDER = np.concatenate([np.arange(0, 16), np.arange(32, 48), np.arange(16, 32), np.arange(48, 64)])
DINOV3_BLOCKS = 18
MATCHER_BLOCKS = 12


@cache
def checkpoint() -> dict:
    return torch.load(WEIGHTS, map_location="cpu", weights_only=True)


def tensor(name: str) -> np.ndarray:
    """A checkpoint tensor as fp32 numpy."""
    return checkpoint()[name].float().numpy()


def record(settings, name: str) -> dict:
    """The cached W8A8 record of Linear `name` (recipes.linear_modules' names) for the settings' input."""
    path = OUT_DIR / "qweights" / input_name(settings) / f"{name}.pt"
    if not path.exists():
        raise FileNotFoundError(f"{path}: run a W8A8 recipe of these settings first (it quantizes and caches)")
    return torch.load(path, map_location="cpu")


def qk_rows(width: int) -> np.ndarray:
    """The fused qkv's output rows in the device's order: per head of q and k its dimensions in ROPE_ORDER."""
    heads = width // HEAD
    per_head = (np.arange(heads)[:, None] * HEAD + ROPE_ORDER[None]).reshape(-1)
    return np.concatenate([per_head, width + per_head, 2 * width + np.arange(width)])


def w8a8(settings, name: str, col_mul: np.ndarray | None = None, rows: np.ndarray | None = None):
    """W8A8 stream of one Linear (output rows reordered by `rows`) and its fp32 column scales (times col_mul)."""
    codes, scales = int8_codes(record(settings, name))
    if rows is not None:
        codes, scales = codes[rows], scales[rows]
    scales = scales.astype(np.float32)
    if col_mul is not None:
        scales = (scales * col_mul).astype(np.float32)
    return gemm_w8a8_stream(np.ascontiguousarray(codes)), scales


def inverse_smoothing(settings, name: str) -> np.ndarray:
    return (1.0 / record(settings, name)["smooth"].float()).numpy().astype(np.float32)


def blob_block(settings, record_prefix: str, module_prefix: str, width: int, layer_scale: bool,
               masked_key_bias: bool):
    """One transformer block: record_prefix the W8A8 records' (e.g. "dinov3.blocks.3."), module_prefix the checkpoint's
    (e.g. "f.blocks.3.")."""
    t = tensor
    ls1 = t(module_prefix + "ls1.gamma") if layer_scale else np.ones(width, np.float32)
    ls2 = t(module_prefix + "ls2.gamma") if layer_scale else np.ones(width, np.float32)
    rows = qk_rows(width)
    qkv, qkv_s = w8a8(settings, record_prefix + "attn.qkv", rows=rows)
    qkv_bias = t(module_prefix + "attn.qkv.bias")
    if masked_key_bias:
        qkv_bias = qkv_bias * t(module_prefix + "attn.qkv.bias_mask")
    o, o_s = w8a8(settings, record_prefix + "attn.proj", ls1)
    fc1, fc1_s = w8a8(settings, record_prefix + "mlp.fc1")
    fc2, fc2_s = w8a8(settings, record_prefix + "mlp.fc2", ls2)
    i_qkv = inverse_smoothing(settings, record_prefix + "attn.qkv")
    i_fc1 = inverse_smoothing(settings, record_prefix + "mlp.fc1")
    return pack_parts([qkv, qkv_s, qkv_bias[rows],
                       o, o_s, t(module_prefix + "attn.proj.bias") * ls1,
                       fc1, fc1_s, t(module_prefix + "mlp.fc1.bias"),
                       fc2, fc2_s, t(module_prefix + "mlp.fc2.bias") * ls2,
                       t(module_prefix + "norm1.weight") * i_qkv, t(module_prefix + "norm1.bias") * i_qkv,
                       fp16_scales(inverse_smoothing(settings, record_prefix + "attn.proj")),
                       t(module_prefix + "norm2.weight") * i_fc1, t(module_prefix + "norm2.bias") * i_fc1,
                       fp16_scales(inverse_smoothing(settings, record_prefix + "mlp.fc2"), paired=True),
                       np.zeros(256, np.float32)])


def blob_dinov3_block(settings, i: int):
    return blob_block(settings, f"dinov3.blocks.{i}.", f"f.blocks.{i}.", 1024, True, True)


def blob_matcher_block(settings, i: int):
    return blob_block(settings, f"matcher.blocks.{i}.", f"matcher.mv_vit.blocks.{i}.", 768, False, False)


def blob_dinov3_tail():
    """DINOv3's final norm, the cls and storage tokens, the patch embedding as the fp16 GEMM (K = 3 x 16 x 16 in
    (channel, row, column) order; protocol.h romav2::dinov3_tail_part)."""
    t = tensor
    cls = t("f.cls_token").reshape(1, 1024) + 0 * t("f.mask_token").reshape(1, 1024)
    special = np.concatenate([cls, t("f.storage_tokens").reshape(4, 1024)])
    patch = t("f.patch_embed.proj.weight").reshape(1024, 768)
    return pack_parts([t("f.norm.weight"), t("f.norm.bias"), special,
                       gemm_fp16_stream(patch, t("f.patch_embed.proj.bias"))])


def blob_matcher(settings):
    """The matcher besides its blocks (protocol.h romav2::matcher_part)."""
    t = tensor
    projector, projector_s = w8a8(settings, "matcher.projector")
    output, output_s = w8a8(settings, "matcher.output_projector")
    return pack_parts([projector, projector_s, t("matcher.mv_vit.projector.bias"),
                       fp16_scales(inverse_smoothing(settings, "matcher.projector")),
                       t("matcher.mv_vit.norm.weight"), t("matcher.mv_vit.norm.bias"),
                       output, output_s, t("matcher.mv_vit.output_projector.bias"),
                       fp16_scales(inverse_smoothing(settings, "matcher.output_projector")),
                       t("matcher.temp").reshape(1)])


DPT = Layout(tensor, lambda recipe, name: None)  # the DPT head's fp16 convolutions (no W8A8 records)
DPT_MODULE = "matcher.head"


def fourier_weights() -> np.ndarray:
    """scale * omega [512][2]: the Fourier embedding's phases are the patch grid times their transpose."""
    return (tensor("matcher.omega") * float(checkpoint()["matcher.scale"])).astype(np.float32)


__all__ = ["DPT", "DPT_CONVS", "DPT_MODULE", "DINOV3_BLOCKS", "MATCHER_BLOCKS", "blob_dinov3_block",
           "blob_dinov3_tail", "blob_matcher", "blob_matcher_block", "fourier_weights", "tensor"]
