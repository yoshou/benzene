"""HorizonStream model loading and streaming inference with controlled precision.

load_model builds the checkout's HorizonStream (horizonstream.models.horizonstream, configs/horizonstream_infer.yaml's
horizonstream_cfg) with the released weights. predict runs a stream of frames as the checkout's run_inference_cfg
does: the first chunk of WINDOW frames, then chunks of `sliding` frames, each chunk through the aggregator (its KV
caches and KDA states carried in the sequence state) and the heads, as HorizonStream.forward_chunk, with the
aggregator under `agg` autocast and the camera, metric and depth heads under `head` autocast (None = fp32, the
checkout's inference). Its outputs, fp32 on the CPU, per frame f of the stream:
  cam_map       [S, window, 9]  the camera head's last iteration for frame f's window (absT_quaR_FoV of window frame
                                w relative to frame f, translations times the chunk's metric scale; window: WINDOW, or
                                S for a stream of fewer frames)
  depth         [S, H, W]       times the chunk's metric scale
  depth_conf    [S, H, W]
  metric_scale  [S]             the metric scale of frame f's chunk
and trajectory(): the online motion-averaged absolute poses [S, 9] (horizonstream.runtime.motion_averaging) of the
per-chunk camera maps.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import torch
import yaml

from .paths import CHECKPOINT, CONFIG

WINDOW = 10  # window_size: the first chunk and every frame's window
SLIDING = 21  # sliding_size of the reported inference: frames per later chunk
TEMPORAL_PERIOD = 21  # rope_temporal_period


SCORE_BUDGET = 1 << 28  # scores per scaled_dot_product_attention block (1 GiB in fp32)


def model_config() -> dict:
    return copy.deepcopy(yaml.safe_load(CONFIG.read_text())["model"]["horizonstream_cfg"])


class _AttentionInBlocks:
    """torch.nn.functional for the checkout's attention module, with scaled_dot_product_attention run in blocks of
    batch entries and queries of at most SCORE_BUDGET scores: on the dev PC's ROCm build, fp32 SDPA and SDPA with a
    mask run only on the math backend (flash attention takes neither, the memory-efficient kernel is experimental),
    which materializes the scores of the whole call (a later chunk's global attention: 21 frames x 16 heads x 1320 x
    10320 in fp32, 18 GB). Each query's softmax is its own, so the blocks compute the same."""

    def __getattr__(self, name):
        return getattr(torch.nn.functional, name)

    @staticmethod
    def scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, **kwargs):
        sdpa = torch.nn.functional.scaled_dot_product_attention
        batch, heads, queries, keys = q.shape[0], q.shape[1], q.shape[-2], k.shape[-2]
        if batch * heads * queries * keys <= SCORE_BUDGET:
            return sdpa(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, **kwargs)
        rows = max(1, SCORE_BUDGET // (heads * keys))
        out = []
        for b in range(batch):
            mask = None if attn_mask is None else attn_mask[b] if attn_mask.dim() == 4 and attn_mask.shape[0] > 1 \
                else attn_mask[0] if attn_mask.dim() == 4 else attn_mask
            blocks = [sdpa(q[b : b + 1, :, first : first + rows], k[b : b + 1], v[b : b + 1],
                           attn_mask=None if mask is None else mask[..., first : first + rows, :],
                           dropout_p=dropout_p, **kwargs) for first in range(0, queries, rows)]
            out.append(torch.cat(blocks, dim=-2))
        return torch.cat(out)


def load_model(device: str = "cuda:0"):
    from horizonstream.models.horizonstream import HorizonStream
    from horizonstream.runtime.layers import attention

    attention.F = _AttentionInBlocks()
    model = HorizonStream(**model_config())
    state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True, mmap=True)["model"]
    model.load_state_dict({k.removeprefix("horizonstream."): v for k, v in state.items()}, strict=True)
    return model.to(device).eval()


def load_sample(path: str | Path, device: str) -> dict[str, Any]:
    """A prepared stream (prepare_data) with x, its frames as the model input [S, 3, H, W] (the uint8 values / 255)."""
    rec = torch.load(path, map_location="cpu", weights_only=False)
    rec["x"] = rec["images"].to(device).float() / 255.0
    rec["name"] = Path(path).stem
    return rec


def chunk_schedule(frames: int, sliding: int = SLIDING) -> list[tuple[int, int]]:
    """[start, end) of every chunk (horizonstream.core.infer._chunk_schedule)."""
    if frames <= WINDOW:
        return [(0, frames)]
    chunks = [(0, WINDOW)]
    while chunks[-1][1] < frames:
        chunks.append((chunks[-1][1], min(chunks[-1][1] + sliding, frames)))
    return chunks


def rope_frame_start(chunk_index: int, frames: int) -> int:
    """The temporal RoPE position of a chunk's first frame (before the +1 of every position): HorizonStream's
    (chunk_idx * S) % rope_temporal_period, S the chunk's frames."""
    return (chunk_index * frames) % TEMPORAL_PERIOD


def _ac(dtype):
    return torch.autocast("cuda", dtype=dtype or torch.float32, enabled=dtype is not None)


def _aggregate_frames(model, images: torch.Tensor, rope_start: int, state: dict) -> tuple[dict, torch.Tensor, int]:
    """A later chunk's frames one after the other (network.aggregate_frame), assembled as the checkout's chunk
    forward returns them: ({layer: [1, F, P, 2048]}, pose tokens [1, F, WINDOW, 2048], the patch start)."""
    from .network import KEPT_LAYERS, aggregate_frame

    frames = [aggregate_frame(model, image, index, rope_start, state) for index, image in enumerate(images[0])]
    output_dict = {layer: torch.cat([f["kept"][layer] for f in frames], dim=1) for layer in KEPT_LAYERS}
    output_dict[-1] = output_dict[KEPT_LAYERS[-1]]
    return output_dict, torch.cat([f["pose"] for f in frames], dim=1), 1


@torch.inference_mode()
def predict(model, x: torch.Tensor, agg=None, head=None, sliding: int = SLIDING, chunked: bool = False,
            keep_tokens: bool = False) -> dict[str, torch.Tensor]:
    """x: [S, 3, H, W] in [0, 1] on the model's device. The first chunk runs through the checkout's chunk forward, the
    later chunks frame by frame (network.aggregate_frame; the same computation in a fraction of the memory), or with
    `chunked` through the checkout's chunk forward too."""
    S = x.shape[0]
    state = model.build_sequence_state()
    chunks = chunk_schedule(S, sliding)
    out: dict[str, list] = {"cam_map": [], "depth": [], "depth_conf": [], "metric_scale": [], "chunk_cam_map": []}
    tokens = []
    for chunk_index, (start, end) in enumerate(chunks):
        images = x[None, start:end]
        F = end - start
        window = F if chunk_index == 0 else WINDOW
        per_frame = chunk_index > 0 and not chunked
        with _ac(agg):
            if per_frame:
                output_dict, pose_tokens, patch_start = _aggregate_frames(
                    model, images, rope_frame_start(chunk_index, F), state)
            else:
                output_dict, pose_tokens, patch_start = model.agg_regator(
                    images, frame_kv_caches=state["frame_kv_caches"], global_kv_caches=state["global_kv_caches"],
                    n_views=1, window_size=window, chunk_idx=chunk_index,
                    rope_frame_start=rope_frame_start(chunk_index, F), gla_cache=state.get("gla_cache"))
        aggregated = model._output_dict_to_list(output_dict)
        with _ac(head):
            cam_maps = model.cam_decoder(pose_tokens, chunk_idx=chunk_index)
            scale, _ = model._predict_metric_scale(aggregated, patch_start)
            cam_maps = model._scale_chunk_camera_maps(cam_maps, scale, 1, F)
            depth, depth_conf = model.dpt_decoder(aggregated, images=images, patch_start_idx=patch_start,
                                                  frames_chunk_size=model.frames_chunk_size)
            depth = depth * scale.to(depth.dtype).view(1, 1, 1, 1, 1)
        if keep_tokens:
            tokens.append({k: v.float().cpu() for k, v in output_dict.items() if k >= 0})
        out["chunk_cam_map"].append(cam_maps[-1].float())
        out["cam_map"].append(cam_maps[-1].float().reshape(F, window, -1).cpu())
        out["depth"].append(depth[0, ..., 0].float().cpu())
        out["depth_conf"].append(depth_conf[0].float().cpu())
        out["metric_scale"].append(scale.float().cpu().expand(F))
        if not per_frame:  # (aggregate_frame advances the state per frame)
            model.advance_sequence_state(state, is_last_chunk=chunk_index == len(chunks) - 1)
    result = {k: torch.cat(v) for k, v in out.items() if k != "chunk_cam_map"}
    result["chunk_cam_maps"] = [c.cpu() for c in out["chunk_cam_map"]]
    if keep_tokens:
        result["tokens"] = tokens
    return result


def trajectory(chunk_cam_maps: list[torch.Tensor], frames: int) -> torch.Tensor:
    """The online motion-averaged trajectory [S, 9] (absT_quaR_FoV, relative to frame 0) of the per-chunk camera maps
    (horizonstream.runtime.motion_averaging.compute_motion_averaged_camera_maps in fp32 as the checkout's inference; on
    the CPU: the dev PC's ROCm gets batched small matmuls wrong)."""
    from horizonstream.runtime.motion_averaging import compute_motion_averaged_camera_maps

    maps = compute_motion_averaged_camera_maps([c.float().cpu() for c in chunk_cam_maps], frames_num=frames,
                                               window_size=WINDOW, dtype=torch.float32)
    return maps["online_cam_map"][0]
