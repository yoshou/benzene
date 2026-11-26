"""ABot-Recon model loading and streaming inference with controlled precision.

load_model builds the checkout's ABotReconNetwork (abot_recon.modeling.streaming.network) as its released runtime
does (abot_recon.model.ReleasedABotReconModel: the 12-frame window, 3D RoPE on the global blocks, the attention gates
of all 36 decoder blocks, the adjacent pose head) with the PyTorch SDPA backend. predict runs a stream frame by frame
as the network's inference_stream_iter does (forward with the packed KV carry and the camera state), split into the
trunk (DINOv2 encoder and decoder, under `trunk` autocast) and the heads (the point, confidence and camera decoders and
the point and confidence heads' projections, under `head` autocast; None = fp32, the checkout's CPU inference; the
device runs those projections in fp16), the depth's exp and the adjacent pose head in fp32 as in the network's
forward. Its outputs, fp32 on the CPU, per frame f of the stream:
  points      [S, H, W, 3]  the local point map in frame f's camera (x z, y z, z of the point head; z the depth)
  confidence  [S, H, W]     sigmoid of the confidence head
  poses       [S, 4, 4]     camera-to-world of frame f (frame 0 the identity): the composed adjacent poses
  relative    [S, 4, 4]     frame f's adjacent pose (the corrected delta from frame f - 1; frame 0 the identity)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from .paths import CHECKPOINT

HEIGHT = 280  # the released inference size (abot_recon.config.InferenceConfig)
WIDTH = 504
WINDOW = 12  # local_window_frames: a frame's global attention reaches the 11 frames before it
REGISTER_TOKENS = 5  # the decoder's register tokens before a frame's patch tokens (patch_start_idx)

RELATIVE_CAMERA_HEAD = {"head_type": "token_pair", "rotation_format": "quat", "hidden_dim": 512,
                        "pair_hidden_dim": 512, "num_pose_tokens": 5, "init_std": 1.0e-4,
                        "rot_correction_mode": "temporal_rotation_refinement", "rot_correction_kernel": 10,
                        "rot_correction_max_deg": 2.0, "rot_correction_use_age_embed": True,
                        "translation_param": "vector"}


def load_model(device: str = "cuda:0"):
    """The released network (ReleasedABotReconModel's arguments with the SDPA backend), fp32, eval."""
    from abot_recon.checkpoint import load_model_checkpoint
    from abot_recon.modeling.streaming.network import ABotReconNetwork

    with torch.device(device), torch.no_grad():
        model = ABotReconNetwork(
            pos_type="rope100", decoder_size="large", load_vggt=False, freeze_encoder=False,
            freeze_prediction_heads=False, use_global_points=False, train_conf=False, enable_confidence=True,
            confidence_only_train=False, init_conf_decoder_from_point=False, num_dec_blk_not_to_checkpoint=4,
            causal_global_attn=True, use_packaged_flash_attn=False, camera_pose_mode="relative_adjacent",
            relative_camera_head_cfg=dict(RELATIVE_CAMERA_HEAD), point_z_log_max=10.0, ckpt=None, use_paged_kv=False,
            paged_max_total_frames=22_000, paged_force_fp32=False, global_pos_encoding="rope3d",
            rope3d_config={"theta": 10_000.0, "max_seq_len": 22_000, "fhw_dim": [20, 22, 22]},
            local_window_frames=WINDOW, infer_mode="stream", gate_layers=list(range(36)))
    load_model_checkpoint(model, CHECKPOINT)
    return model.eval()


def preprocess(image) -> torch.Tensor:
    """The checkout's preprocess_image (width-locked bicubic antialiased resize to 504, centre crop or pad to 280) on
    the CPU: the model input [3, 280, 504] fp32, values about [0, 1] (the resize's overshoots kept)."""
    from abot_recon.preprocessing import preprocess_image

    return preprocess_image(image, height=HEIGHT, width=WIDTH)[0]


def load_sample(path: str | Path, device: str) -> dict[str, Any]:
    """A prepared stream (prepare_data) with x, its frames as the model input [S, 3, H, W] on `device`."""
    rec = torch.load(path, map_location="cpu", weights_only=False)
    rec["x"] = rec["images"].to(device)
    rec["name"] = Path(path).stem
    return rec


def _ac(dtype):
    return torch.autocast("cuda", dtype=dtype or torch.float32, enabled=dtype is not None)


@torch.inference_mode()
def trunk_frame(model, image: torch.Tensor, carry):
    """One frame [3, H, W] through the encoder and the decoder with the KV carry of the frames before it (None for
    the first): (the decoder's output [1, P, 2048] (frame | global block of the last pair), positions [1, P, 2], the
    carry advanced by the frame). P = REGISTER_TOKENS + the patches."""
    from abot_recon.modeling.streaming.core.cache_utils import detach_carry

    _, H, W = image.shape
    x = (image[None] - model.image_mean) / model.image_std
    hidden = model.encoder(x, is_training=True)["x_norm_patchtokens"]
    hidden, pos, carry = model.decode(hidden, 1, H, W, causal_global=True, stream_use_cache=False,
                                      past_key_values=carry, long_sequence_parallel=True, streaming_inference=True)
    return hidden, pos, model._postprocess_stream_carry(detach_carry(carry), spatial_hw=(H, W))


@torch.inference_mode()
def predict(model, x: torch.Tensor, trunk=None, head=None, keep_hidden: bool = False) -> dict[str, torch.Tensor]:
    """x: [S, 3, H, W] on the model's device (the module docstring)."""
    from abot_recon.modeling.pi3.models.depth_utils import depth_from_log_z

    S, _, H, W = x.shape
    carry, camera_state = None, None
    out: dict[str, list] = {"points": [], "confidence": [], "poses": [], "relative": [], "hidden": []}
    previous = torch.eye(4, device=x.device)
    for f in range(S):
        with _ac(trunk):
            hidden, pos, carry = trunk_frame(model, x[f], carry)
        with _ac(head):
            point_hidden = model.point_decoder(hidden, xpos=pos)
            conf_hidden = model.conf_decoder(hidden, xpos=pos)
            camera_hidden = model.camera_decoder(hidden, xpos=pos)
            ret = model.point_head([point_hidden[:, REGISTER_TOKENS:]], (H, W)).reshape(H, W, 3)
            conf = model.conf_head([conf_hidden[:, REGISTER_TOKENS:]], (H, W)).reshape(H, W)
        with torch.autocast("cuda", enabled=False):
            xy, z = ret.float().split([2, 1], dim=-1)
            z = depth_from_log_z(z, model.point_z_log_max)
            poses, camera_state = model._predict_camera_poses(
                camera_hidden.float(), B=1, N=1, patch_h=H // 14, patch_w=W // 14, camera_state=camera_state,
                return_state=True)
        pose = poses[0, 0].float()
        out["points"].append(torch.cat([xy * z, z], dim=-1).float().cpu())
        out["confidence"].append(torch.sigmoid(conf.float()).cpu())
        out["poses"].append(pose.cpu())
        out["relative"].append((torch.linalg.inv(previous.double().cpu()) @ pose.double().cpu()).float())
        if keep_hidden:
            out["hidden"].append(hidden.float().cpu())
        previous = pose
    result = {k: torch.stack(v) for k, v in out.items() if v}
    return result
