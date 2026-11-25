"""HorizonStream's aggregator run frame by frame after its first chunk, on the checkout's own modules, as the device
runs it.

The checkout's aggregator (horizonstream.runtime.models.horizonstream.HorizonStreamAggregator) takes a chunk of
frames at a time: the first chunk of WINDOW frames jointly (its global attention masked causally across the frames,
its pose tokens of frame f over every frame of the chunk), every later chunk with the KV caches of the previous
WINDOW - 1 frames. In a later chunk each frame depends only on the frames before it: its frame attention, its pose
tokens' attention over its window (the previous WINDOW - 1 frames and itself), its global attention over that window's
patch tokens and its own pose tokens, and the KDA blocks' state, which runs over the tokens in stream order. So a later
chunk is the same computation frame after frame (aggregate_frame), with the caches advanced per frame; only the
chunk's metric scale (the readout token's mean over the chunk) and the temporal RoPE positions (rope_frame_start)
depend on the chunk. This keeps the work per frame to one frame's tokens; the checkout's chunk forward gathers every
frame's window at once (21 frames x 10 window frames of K / V per layer), which the dev PC's 16 GB GPUs do not hold.

Per frame the aggregator leaves the heads' inputs: the patch tokens (metric readout token first) of frame | global
blocks KEPT_LAYERS [1, 1, P, 2048], and the first pose token of every window slot after frame | global block 23
[1, 1, WINDOW, 2048].
"""

from __future__ import annotations

import torch

WINDOW = 10
KEPT_LAYERS = (4, 11, 17, 23)


def stream_state(model) -> dict:
    """The checkout's sequence state (HorizonStream.build_sequence_state): KV caches and the KDA cache."""
    return model.build_sequence_state()


def frame_positions(model, chunk_frame: int, rope_start: int, rows: int, columns: int, device) -> torch.Tensor:
    """3D RoPE positions [1, P, 3] of a frame's patch tokens, the metric readout token first: (t, y, x) + 1 with
    t = rope_start + chunk_frame, the readout token at 0 (HorizonStreamAggregator.forward)."""
    y, x = torch.meshgrid(torch.arange(rows, device=device), torch.arange(columns, device=device), indexing="ij")
    patches = torch.stack([torch.full_like(y, rope_start + chunk_frame), y, x], dim=-1).reshape(-1, 3) + 1
    return torch.cat([patches.new_zeros(1, 3), patches])[None]


@torch.inference_mode()
def aggregate_frame(model, image: torch.Tensor, chunk_frame: int, rope_start: int, state: dict) -> dict:
    """One frame of a later chunk (image [3, H, W] in [0, 1]) through the aggregator, advancing the state's caches
    by the frame; returns kept {layer: [1, 1, P, 2048]} and pose [1, 1, WINDOW, 2048] (the module docstring)."""
    from horizonstream.runtime.models.horizonstream import KVCache

    agg = model.agg_regator
    _, H, W = image.shape
    rows, columns = H // agg.patch_size, W // agg.patch_size
    x = ((image[None] - agg._resnet_mean[0]) / agg._resnet_std[0])
    patches = agg.patch_embed(x)
    patches = patches["x_norm_patchtokens"] if isinstance(patches, dict) else patches
    C = patches.shape[-1]
    tokens = torch.cat([agg.metric_readout_token.expand(1, -1, -1).to(patches.dtype), patches], dim=1)
    P = tokens.shape[1]
    X = agg.num_pose_tokens
    pose = torch.cat([agg.pose_token[1:2].expand(WINDOW - 1, -1, -1), agg.pose_token[0:1]]).to(patches.dtype)
    patch_pos = frame_positions(model, chunk_frame, rope_start, rows, columns, image.device)
    pose_pos = patch_pos.new_zeros(WINDOW, X, 3)
    all_pos = torch.cat([patch_pos, pose_pos.view(1, WINDOW * X, 3)], dim=1)
    frame_kept, global_kept, frame_pose, global_pose = {}, {}, None, None
    for layer in range(agg.depth):
        block = agg.frame_blocks[layer]
        local = KVCache()
        tokens = block(tokens, patch_pos, kv_cache=local)
        cache = state["frame_kv_caches"][layer]
        window = torch.cat([cache.kv_ori, local.kv_new[:, :, None]], dim=2)  # (2, 1, WINDOW, H, P, D)
        cache.kv_ori = window[:, :, 1:]
        pose = block(pose, pose_pos, kv_cache=KVCache(kv_ori=window.flatten(1, 2),
                                                       kv_new=torch.tensor([], device=image.device)))
        if layer in KEPT_LAYERS:
            frame_kept[layer] = tokens
            if layer == KEPT_LAYERS[-1]:
                frame_pose = pose[:, 0]

        if agg.global_attn_arch == "gla" and agg.global_is_serial[layer]:
            mixed = agg.global_gla_blocks[str(layer)](torch.cat([tokens, pose.reshape(1, WINDOW * X, C)], dim=1),
                                                      None, kv_cache=state["gla_cache"])
            tokens, pose = mixed[:, :P], mixed[:, P:].reshape(WINDOW, X, C)
        block = agg.global_blocks[layer]
        cache = state["global_kv_caches"][layer]
        all_tokens = torch.cat([tokens, pose.reshape(1, WINDOW * X, C)], dim=1)
        q, k, v = block.attn.qkv_forward(block.norm1(all_tokens), all_pos)  # (1, H, A, D)
        new_kv = torch.stack([k, v], dim=0)
        window = torch.cat([cache.kv_ori, new_kv[:, :, :, None, :P]], dim=3)  # (2, 1, H, WINDOW, P, D)
        cache.kv_ori = window[:, :, :, 1:]
        keys = torch.cat([window.flatten(3, 4), new_kv[..., P:, :]], dim=3)
        all_tokens = block(all_tokens, all_pos, kv_cache=KVCache(kv_ori=keys), q_cache=q)
        tokens, pose = all_tokens[:, :P], all_tokens[:, P:].reshape(WINDOW, X, C)
        if layer in KEPT_LAYERS:
            global_kept[layer] = tokens
            if layer == KEPT_LAYERS[-1]:
                global_pose = pose[:, 0]
    if state.get("gla_cache") is not None:
        state["gla_cache"].advance(is_last_chunk=False)
    kept = {layer: torch.cat([frame_kept[layer], global_kept[layer]], dim=-1)[:, None] for layer in KEPT_LAYERS}
    return {"kept": kept, "pose": torch.cat([frame_pose, global_pose], dim=-1)[None, None]}
