"""Device (Hexagon) layouts of the SAM 2.1 weights for the benzene runtime (dsp/models/sam2), from the predictor's
modules (runner.load_predictor). The weight streams are the fp16 HMX GEMM's (benzene.kernels.gemm_fp16), the part
packing the model file's (benzene.model_file); fp32 vectors and tables as they are. Layers on the mask decoder's few
output tokens (HVX on the device) are fp32 matrices [inputs][outputs] (outputs zero-padded to a multiple of 32)
followed by their biases.

Hiera block blob (protocol.h sam2::hiera_block_part): norm1, attn.qkv (q | k | v, each [heads][96]), a pooling
block's shortcut proj (empty in the other blocks), attn.proj, norm2, mlp.layers.0 / .1.
Image encoder blob (sam2::image_encoder_part): the normalized value of every byte per channel (fp16, as
load_video_frames computes it), the patch embedding as a GEMM with a tap per window row (K = 7 strips of 32: the 7 x 3
values of a window row in (column, channel) order, zero-padded), Hiera's position table (the bicubic pos_embed + tiled
window embedding of the 256 x 256 grid, _get_pos_embed), the neck's lateral convolutions of levels 3 and 2, and
conv_s1 / conv_s0 folded into the lateral convolutions of levels 1 / 0 (nothing else reads those levels).
Memory attention (sam2::memory_layer_part, memory_attention_part): per layer the norms and streams (self-attention
q | k | v fused); the final norm, the axial RoPE as cos / sin per position and group of 32 dimension pairs, the
image embedding's and a memory's position encodings, maskmem_tpos_enc, no_mem_embed, obj_ptr_tpos_proj (fp32).
Mask decoder (sam2::decoder_layer_part, mask_decoder_part, mask_head_part): the two-way layers (the image tokens'
projections as streams, the output tokens' as fp32 matrices), the final attention, the output tokens, the upscaling
ConvTransposes (columns (tap, channel)), the prompt encoder's tables and its mask path (fp32), the heads' MLPs and
mask antialias taps.
Memory encoder (sam2::memory_encoder_part): the mask downsampler (fp32 first convolution, fp16 second weights
with fp32 biases, HMX streams for the third and fourth), pix_feat_proj, the fuser's blocks (fp16 depthwise taps,
fp32 bias and norm in HVX lane order, pwconv2 with the layer scale multiplied in), out_proj, no_obj_embed_spatial.
"""

from __future__ import annotations

import numpy as np
import torch

from benzene.kernels.gemm_fp16 import convolution_matrix, gemm_fp16_stream
from benzene.model_file import pack_parts

from . import network

PATCH_KERNEL = 7
PATCH_STRIP = 32


def _np(t: torch.Tensor) -> np.ndarray:
    return t.detach().float().cpu().numpy()


def linear_stream(module) -> bytes:
    """A Linear (or 1 x 1 convolution) as the fp16 GEMM's weight stream."""
    w = _np(module.weight).reshape(module.weight.shape[0], -1)
    b = _np(module.bias) if module.bias is not None else np.zeros(w.shape[0], np.float32)
    return gemm_fp16_stream(w, b)


def folded_stream(outer, inner) -> bytes:
    """outer(inner(x)) of two 1 x 1 convolutions as one stream (the product of the weights in float64)."""
    wo = outer.weight.detach().double().cpu().reshape(outer.weight.shape[0], -1)
    wi = inner.weight.detach().double().cpu().reshape(inner.weight.shape[0], -1)
    w = (wo @ wi).float().numpy()
    b = (wo @ inner.bias.detach().double().cpu() + outer.bias.detach().double().cpu()).float().numpy()
    return gemm_fp16_stream(w, b)


def patch_embedding_stream(conv) -> bytes:
    """The 7 x 7 stride-4 patch embedding [96][3][7][7] with K = (window row, column * 3 + channel) per strip."""
    w = _np(conv.weight)  # [co][c][ky][kx]
    co = w.shape[0]
    k = np.zeros((co, PATCH_KERNEL, PATCH_STRIP), np.float32)
    k[:, :, : 3 * PATCH_KERNEL] = w.transpose(0, 2, 3, 1).reshape(co, PATCH_KERNEL, 3 * PATCH_KERNEL)
    return gemm_fp16_stream(k.reshape(co, -1), _np(conv.bias))


def blob_hiera_block(block) -> tuple[bytes, np.ndarray]:
    shortcut = linear_stream(block.proj) if block.dim != block.dim_out else b""
    return pack_parts([_np(block.norm1.weight), _np(block.norm1.bias), linear_stream(block.attn.qkv), shortcut,
                       linear_stream(block.attn.proj), _np(block.norm2.weight), _np(block.norm2.bias),
                       linear_stream(block.mlp.layers[0]), linear_stream(block.mlp.layers[1])])


@torch.inference_mode()
def blob_image_encoder(model) -> tuple[bytes, np.ndarray]:
    trunk, neck, decoder = model.image_encoder.trunk, model.image_encoder.neck, model.sam_mask_decoder
    positions = _np(trunk._get_pos_embed((256, 256))[0]).reshape(256 * 256, -1)
    pixel_values = network.pixel_values().numpy().astype(np.float16).tobytes()
    return pack_parts([pixel_values, patch_embedding_stream(trunk.patch_embed.proj), positions,
                       linear_stream(neck.convs[0].conv), linear_stream(neck.convs[1].conv),
                       folded_stream(decoder.conv_s1, neck.convs[2].conv),
                       folded_stream(decoder.conv_s0, neck.convs[3].conv)])


def fused_stream(*modules) -> bytes:
    """Linears reading the same input as one stream (their outputs concatenated)."""
    w = np.concatenate([_np(m.weight) for m in modules])
    b = np.concatenate([_np(m.bias) for m in modules])
    return gemm_fp16_stream(w, b)


def transposed_stream(conv) -> bytes:
    """A ConvTranspose2d (kernel = stride) as a stream with columns (tap, output channel)."""
    return gemm_fp16_stream(np.ascontiguousarray(convolution_matrix(_np(conv.weight), True)),
                            np.tile(_np(conv.bias), conv.kernel_size[0] * conv.kernel_size[1]))


def convolution_stream(conv) -> bytes:
    """A convolution as a stream with K tap-major (tap, input channel)."""
    weights = convolution_matrix(_np(conv.weight), False)
    # The third downsampler uses five 32-wide K tiles for its 9 x 16 inputs.
    if weights.shape[1] % 32:
        weights = np.pad(weights, ((0, 0), (0, -weights.shape[1] % 32)))
    return gemm_fp16_stream(weights, _np(conv.bias))


def token_matrix(module) -> np.ndarray:
    """A Linear on the decoder's output tokens: fp32 [in][out] (out zero-padded to a multiple of 32), then the bias."""
    w = _np(module.weight)
    out = (w.shape[0] + 31) // 32 * 32
    m = np.zeros((w.shape[1] + 1, out), np.float32)
    m[:-1, : w.shape[0]] = w.T
    m[-1, : w.shape[0]] = _np(module.bias)
    return m


def downsampler_norm(norm) -> np.ndarray:
    return np.concatenate([_np(norm.weight), _np(norm.bias)])


def fuser_depthwise(block) -> tuple[bytes, np.ndarray]:
    """The HVX depthwise product splits each group of 64 channels into its even and odd lanes."""
    taps = _np(block.dwconv.weight).reshape(network.HIDDEN, 49).T
    params = np.stack([_np(block.dwconv.bias), _np(block.norm.weight), _np(block.norm.bias)])
    lanes = params.reshape(3, -1, 32, 2).transpose(0, 1, 3, 2)
    return taps.astype(np.float16).tobytes(), lanes


def blob_memory_layer(layer) -> tuple[bytes, np.ndarray]:
    sa, ca = layer.self_attn, layer.cross_attn_image
    return pack_parts([_np(layer.norm1.weight), _np(layer.norm1.bias), fused_stream(sa.q_proj, sa.k_proj, sa.v_proj),
                       linear_stream(sa.out_proj), _np(layer.norm2.weight), _np(layer.norm2.bias),
                       linear_stream(ca.q_proj), linear_stream(ca.k_proj), linear_stream(ca.v_proj),
                       linear_stream(ca.out_proj), _np(layer.norm3.weight), _np(layer.norm3.bias),
                       linear_stream(layer.linear1), linear_stream(layer.linear2)])


@torch.inference_mode()
def rotations(attention) -> np.ndarray:
    """RoPEAttention's axial freqs_cis [4096][128] as [4096][4][2][32]: per group of 32 dimension pairs cos then sin."""
    cis = attention.compute_cis(end_x=network.GRID, end_y=network.GRID).cpu()
    groups = cis.reshape(network.GRID * network.GRID, 4, 32)
    return np.stack([groups.real.numpy(), groups.imag.numpy()], axis=2).astype(np.float32)


@torch.inference_mode()
def blob_memory_attention(model) -> tuple[bytes, np.ndarray]:
    attention = model.memory_attention
    return pack_parts([_np(attention.norm.weight), _np(attention.norm.bias), rotations(attention.layers[0].self_attn),
                       _np(network.embedding_position(model)), _np(network.memory_position(model)),
                       _np(model.maskmem_tpos_enc).reshape(model.num_maskmem, -1), _np(model.no_mem_embed).ravel(),
                       _np(model.obj_ptr_tpos_proj.weight), _np(model.obj_ptr_tpos_proj.bias)])


def blob_decoder_layer(layer) -> tuple[bytes, np.ndarray]:
    sa, t2i, i2t = layer.self_attn, layer.cross_attn_token_to_image, layer.cross_attn_image_to_token
    return pack_parts([token_matrix(sa.q_proj), token_matrix(sa.k_proj), token_matrix(sa.v_proj),
                       token_matrix(sa.out_proj), _np(layer.norm1.weight), _np(layer.norm1.bias),
                       token_matrix(t2i.q_proj), fused_stream(t2i.k_proj, i2t.q_proj), linear_stream(t2i.v_proj),
                       token_matrix(t2i.out_proj), _np(layer.norm2.weight), _np(layer.norm2.bias),
                       token_matrix(layer.mlp.layers[0]), token_matrix(layer.mlp.layers[1]), _np(layer.norm3.weight),
                       _np(layer.norm3.bias), token_matrix(i2t.k_proj), token_matrix(i2t.v_proj),
                       linear_stream(i2t.out_proj), _np(layer.norm4.weight), _np(layer.norm4.bias)])


@torch.inference_mode()
def blob_mask_decoder(model) -> tuple[bytes, np.ndarray]:
    decoder, prompt = model.sam_mask_decoder, model.sam_prompt_encoder
    final = decoder.transformer.final_attn_token_to_image
    norm_final = decoder.transformer.norm_final_attn
    tokens = np.concatenate([_np(decoder.obj_score_token.weight), _np(decoder.iou_token.weight),
                             _np(decoder.mask_tokens.weight)])
    upscaling = decoder.output_upscaling
    scaling = prompt.mask_downscaling
    dense = _np(prompt.get_dense_pe()[0]).reshape(network.HIDDEN, -1).T
    return pack_parts([token_matrix(final.q_proj), linear_stream(final.k_proj), linear_stream(final.v_proj),
                       token_matrix(final.out_proj), _np(norm_final.weight), _np(norm_final.bias), tokens,
                       transposed_stream(upscaling[0]), _np(upscaling[1].weight), _np(upscaling[1].bias),
                       transposed_stream(upscaling[3]), dense, _np(prompt.no_mask_embed.weight).ravel(),
                       np.concatenate([_np(e.weight) for e in prompt.point_embeddings]),
                       _np(prompt.not_a_point_embed.weight).ravel(),
                       _np(prompt.pe_layer.positional_encoding_gaussian_matrix),
                       np.concatenate([_np(model.mask_downsample.weight).ravel(), _np(model.mask_downsample.bias)]),
                       np.concatenate([_np(scaling[0].weight).ravel(), _np(scaling[0].bias)]),
                       np.concatenate([_np(scaling[1].weight), _np(scaling[1].bias)]),
                       np.concatenate([_np(scaling[3].weight).ravel(), _np(scaling[3].bias)]),
                       np.concatenate([_np(scaling[4].weight), _np(scaling[4].bias)]),
                       np.concatenate([_np(scaling[6].weight).reshape(network.HIDDEN, -1).T.ravel(),
                                       _np(scaling[6].bias)])])


def mask_antialias_taps() -> bytes:
    """Fixed 1024-to-256 bilinear mask filter in mask_decoder.cpp AntialiasTaps order."""
    scale = network.IMAGE_SIZE // network.LOW_RES
    assert scale == 4 and network.LOW_RES * scale == network.IMAGE_SIZE
    centers = (np.arange(network.LOW_RES, dtype=np.float32) + 0.5) * scale
    first = np.maximum(centers - scale + 0.5, 0).astype(np.int32)
    end = np.minimum(centers + scale + 0.5, network.IMAGE_SIZE).astype(np.int32)
    indices = first[:, None] + np.arange(2 * scale)
    distance = (indices.astype(np.float32) + 0.5 - centers[:, None]) / scale
    weights = np.maximum(1 - np.abs(distance), 0)
    weights[indices >= end[:, None]] = 0
    weights /= weights.sum(axis=1, keepdims=True)
    return first.tobytes() + (end - first).tobytes() + weights.tobytes()


def blob_mask_heads(model) -> tuple[bytes, np.ndarray]:
    decoder = model.sam_mask_decoder
    parts = [token_matrix(layer) for mlp in decoder.output_hypernetworks_mlps for layer in mlp.layers]
    for mlp in (decoder.iou_prediction_head, decoder.pred_obj_score_head, model.obj_ptr_proj):
        parts += [token_matrix(layer) for layer in mlp.layers]
    return pack_parts(parts + [_np(model.no_obj_ptr).ravel(), mask_antialias_taps()])


def blob_memory_encoder(model) -> tuple[bytes, np.ndarray]:
    encoder = model.memory_encoder
    down = encoder.mask_downsampler.encoder
    parts = [np.concatenate([_np(down[0].weight).ravel(), _np(down[0].bias)]), downsampler_norm(down[1]),
             _np(down[3].weight).astype(np.float16).tobytes(), _np(down[3].bias), downsampler_norm(down[4]),
             convolution_stream(down[6]), downsampler_norm(down[7]),
             convolution_stream(down[9]), _np(down[10].weight), _np(down[10].bias), linear_stream(down[12]),
             linear_stream(encoder.pix_feat_proj)]
    for block in encoder.fuser.layers:
        gamma = _np(block.gamma)
        pointwise2 = gemm_fp16_stream(gamma[:, None] * _np(block.pwconv2.weight), gamma * _np(block.pwconv2.bias))
        parts += [*fuser_depthwise(block), linear_stream(block.pwconv1), pointwise2]
    return pack_parts(parts + [linear_stream(encoder.out_proj), _np(model.no_obj_embed_spatial).ravel()])
