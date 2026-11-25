"""SAM 2.1's video predictor (sam2.sam2_video_predictor.SAM2VideoPredictor, the paths.SRC_DIR checkout) decomposed into
the device's four calls, in PyTorch, and the bookkeeping between them that the host command runs (Tracker):

  image_encoder     a frame resized as the predictor resizes it (1024 x 1024, uint8 RGB) -> the image embedding
                    [4096][256] (FPN level 2 of the 64 x 64 grid), feat_s0 [256 * 256][32] and feat_s1 [128 * 128][64]
                    (the mask decoder's conv_s0 / conv_s1 on FPN levels 0 / 1), rows in raster order
  memory_attention  the image embedding and the memories selected for an object (spatial memories with their t_pos,
                    object pointers with their signed frame distance) -> the object's conditioned embedding; an
                    initial conditioning frame (no memories) gets the embedding + no_mem_embed
  mask_decoder      an embedding, the high-res features and a prompt (points with labels, a box as the points labelled
                    2 and 3, none) -> mask logits [masks][256][256] (NO_OBJ_SCORE where the object score is not
                    positive), IoU estimates, the object score logit, the chosen mask and the object pointer;
                    mask_as_output: a mask prompt as the predictor takes it (use_mask_input_as_output_without_sam)
  memory_encoder    the image embedding and an object's chosen low-res mask logits with its object score -> the memory
                    features [4096][64], rounded to bf16 as the predictor stores them

The predictor runs as runner.load_predictor builds it (no post-processing: no hole filling, no dynamic multimask
selection, no binarized masks for the memory encoder). Tracker takes prompts on frames before the propagation (as
add_new_points_or_box / add_new_mask before propagate_in_video), one per frame and object, and tracks forward from the
earliest prompted frame.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

NO_OBJ_SCORE = -1024.0  # sam2.modeling.sam2_base.NO_OBJ_SCORE
IMAGE_SIZE = 1024
GRID = 64  # the image embedding's grid (stride 16)
LOW_RES = 256  # the mask logits' grid (stride 4)
HIDDEN = 256
MEMORY_DIMENSIONS = 64
IMAGE_MEAN = (0.485, 0.456, 0.406)  # load_video_frames' normalization
IMAGE_STD = (0.229, 0.224, 0.225)


def resize_frame(path) -> np.ndarray:
    """A frame as the predictor loads it (sam2.utils.misc._load_img_as_tensor): RGB resized to 1024 x 1024 by PIL's
    default filter, uint8 [1024][1024][3]."""
    from PIL import Image

    with Image.open(path) as image:
        return np.array(image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE)))


def normalized_frame(frame: np.ndarray, device) -> torch.Tensor:
    """[1][3][1024][1024] float32 as load_video_frames normalizes it: u / 255 (float64 -> float32), then (x - mean) /
    std in float32."""
    x = torch.from_numpy(frame / 255.0).permute(2, 0, 1).float()
    mean = torch.tensor(IMAGE_MEAN, dtype=torch.float32)[:, None, None]
    std = torch.tensor(IMAGE_STD, dtype=torch.float32)[:, None, None]
    return ((x - mean) / std)[None].to(device)


def pixel_values() -> torch.Tensor:
    """[3][256] float32: the normalized value of every byte value per channel, as normalized_frame computes it."""
    u = torch.from_numpy(np.arange(256, dtype=np.float64)[None, :].repeat(3, 0) / 255.0).float()
    mean = torch.tensor(IMAGE_MEAN, dtype=torch.float32)[:, None]
    std = torch.tensor(IMAGE_STD, dtype=torch.float32)[:, None]
    return (u - mean) / std


@torch.inference_mode()
def image_encoder(model, frame: np.ndarray) -> dict[str, torch.Tensor]:
    """SAM2Base.forward_image and _prepare_backbone_features on one frame: embedding [4096][256], feat_s0
    [65536][32], feat_s1 [16384][64] (rows in raster order)."""
    backbone_out = model.forward_image(normalized_frame(frame, model.device))
    _, feats, _, _ = model._prepare_backbone_features(backbone_out)
    return {"embedding": feats[2][:, 0], "feat_s0": feats[0][:, 0], "feat_s1": feats[1][:, 0]}


def _grid(rows: torch.Tensor, side: int) -> torch.Tensor:
    """Raster rows [side * side][C] -> [1][C][side][side]."""
    return rows.T.reshape(1, -1, side, side)


def high_res_features(features: dict) -> list[torch.Tensor]:
    return [_grid(features["feat_s0"], 4 * GRID), _grid(features["feat_s1"], 2 * GRID)]


def memory_position(model) -> torch.Tensor:
    """The spatial position encoding of a memory [4096][64] (MemoryEncoder.position_encoding of the 64 x 64 grid, the
    same for every frame)."""
    x = torch.zeros(1, MEMORY_DIMENSIONS, GRID, GRID, device=model.device)
    return model.memory_encoder.position_encoding(x).flatten(2)[0].T


def embedding_position(model) -> torch.Tensor:
    """The image embedding's position encoding [4096][256] (the FPN neck's PositionEmbeddingSine of level 2)."""
    x = torch.zeros(1, HIDDEN, GRID, GRID, device=model.device)
    return model.image_encoder.neck.position_encoding(x).flatten(2)[0].T


def pointer_position(model, t_diffs: list[int], num_frames: int) -> torch.Tensor:
    """The temporal position encodings [pointers][64] of object pointers t_diff frames before the current frame
    (_prepare_memory_conditioned_features: a 1D sine encoding of t_diff / t_diff_max through obj_ptr_tpos_proj)."""
    from sam2.modeling.sam2_utils import get_1d_sine_pe

    t_diff_max = min(num_frames, model.max_obj_ptrs_in_encoder) - 1
    positions = torch.tensor(t_diffs, device=model.device)
    return model.obj_ptr_tpos_proj(get_1d_sine_pe(positions / t_diff_max, dim=HIDDEN))


@torch.inference_mode()
def memory_attention(model, embedding: torch.Tensor, memories: list[tuple[torch.Tensor, int]],
                     pointers: list[tuple[torch.Tensor, int]], num_frames: int) -> torch.Tensor:
    """The conditioned embedding [4096][256] of an object (_prepare_memory_conditioned_features): memories = [(features
    [4096][64], t_pos)] in the predictor's order (conditioning frames with t_pos 0, then the previous frames with t_pos
    1 .. 6), pointers = [(obj_ptr [256], signed frame distance)]. No memories: an initial conditioning frame."""
    if not memories:
        return embedding + model.no_mem_embed[0]
    position = memory_position(model)
    # fp32 as the predictor's torch.cat with the fp32 object pointers makes them (with no pointer it passes them as
    # bf16, which only autocast's cast accepts: the same values under autocast)
    tokens = [features.float() for features, _ in memories]
    token_positions = [position + model.maskmem_tpos_enc[model.num_maskmem - t_pos - 1, 0] for _, t_pos in memories]
    pointer_tokens = 0
    if pointers:
        ptrs = torch.stack([ptr for ptr, _ in pointers]).float()
        split = HIDDEN // MEMORY_DIMENSIONS
        tokens.append(ptrs.reshape(-1, MEMORY_DIMENSIONS))  # pointer p -> tokens 4p .. 4p + 3
        token_positions.append(pointer_position(model, [t for _, t in pointers], num_frames)
                               .repeat_interleave(split, dim=0))
        pointer_tokens = len(pointers) * split
    out = model.memory_attention(curr=[embedding[:, None]], curr_pos=[embedding_position(model)[:, None]],
                                 memory=torch.cat(tokens)[:, None], memory_pos=torch.cat(token_positions)[:, None],
                                 num_obj_ptr_tokens=pointer_tokens)
    return out[:, 0]


@dataclass
class Decoded:
    """A frame's result for an object, as track_step leaves it."""

    low_res: torch.Tensor  # the chosen mask logits [256][256] float32 (NO_OBJ_SCORE where the object is absent)
    obj_ptr: torch.Tensor  # [256]
    object_score: float
    masks: torch.Tensor | None = None  # every mask the decoder output [masks][256][256] (None: mask as output)
    ious: torch.Tensor | None = None


def _points(model, points: torch.Tensor | None, labels: torch.Tensor | None) -> dict | None:
    if points is None:
        return None
    return {"point_coords": points[None].to(model.device).float(),
            "point_labels": labels[None].to(model.device).int()}


@torch.inference_mode()
def mask_decoder(model, embedding: torch.Tensor, features: dict, points: torch.Tensor | None = None,
                 labels: torch.Tensor | None = None, multimask: bool = True) -> Decoded:
    """SAM2Base._forward_sam_heads on an embedding [4096][256] with points [P][2] in model coordinates (a box: its
    corners labelled 2 and 3 first) or none (tracking: the padding point only)."""
    (low_res_multimasks, _, ious, low_res, _, obj_ptr, score) = model._forward_sam_heads(
        backbone_features=_grid(embedding, GRID), point_inputs=_points(model, points, labels),
        mask_inputs=None, high_res_features=high_res_features(features), multimask_output=multimask)
    return Decoded(low_res[0, 0], obj_ptr[0], float(score[0, 0]), low_res_multimasks[0], ious[0])


@torch.inference_mode()
def mask_as_output(model, features: dict, mask: torch.Tensor) -> Decoded:
    """SAM2Base._use_mask_as_output on a mask prompt [1024][1024] (0 / 1): the mask as logits (antialiased bilinear
    to 256 x 256 of mask * 20 - 10), the object pointer of the decoder with the mask as its dense prompt."""
    low_res, _, _, _, _, obj_ptr, score = model._use_mask_as_output(
        _grid(features["embedding"], GRID), high_res_features(features),
        mask[None, None].to(model.device).float())
    return Decoded(low_res[0, 0], obj_ptr[0], float(score[0, 0]))


@torch.inference_mode()
def memory_encoder(model, embedding: torch.Tensor, low_res: torch.Tensor, object_score: float,
                   prompted: bool) -> torch.Tensor:
    """SAM2Base._encode_new_memory of an object's chosen mask logits [256][256] (bilinear to 1024 x 1024 as the
    predictor upsamples them): the memory features [4096][64] in bf16. prompted: a prompted frame's memory
    (propagate_in_video_preflight encodes it with is_mask_from_pts)."""
    high_res = F.interpolate(low_res[None, None].float(), size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear",
                             align_corners=False)
    score = torch.tensor([[object_score]], device=model.device)
    features, _ = model._encode_new_memory(current_vision_feats=[embedding[:, None]], feat_sizes=[(GRID, GRID)],
                                           pred_masks_high_res=high_res, object_score_logits=score,
                                           is_mask_from_pts=prompted)
    return features.to(torch.bfloat16).flatten(2)[0].T


# ---- prompts in model coordinates, as the predictor converts them


def model_points(points: torch.Tensor, width: int, height: int) -> torch.Tensor:
    """Points [P][2] (x, y) in video pixels -> model coordinates (add_new_points_or_box with normalize_coords)."""
    return points.float() / torch.tensor([width, height]) * IMAGE_SIZE


def model_mask(mask: torch.Tensor) -> torch.Tensor:
    """A video-resolution mask -> the 1024 x 1024 0 / 1 mask add_new_mask feeds the model (antialiased bilinear,
    >= 0.5)."""
    m = mask[None, None].float()
    if m.shape[-2:] != (IMAGE_SIZE, IMAGE_SIZE):
        m = F.interpolate(m, size=(IMAGE_SIZE, IMAGE_SIZE), align_corners=False, mode="bilinear", antialias=True)
        m = (m >= 0.5).float()
    return m[0, 0]


@dataclass
class Prompt:
    points: torch.Tensor | None = None  # [P][2] model coordinates (a box: its two corners first, labels 2, 3)
    labels: torch.Tensor | None = None
    mask: torch.Tensor | None = None  # [1024][1024] 0 / 1


@dataclass
class ObjectState:
    """An object's outputs by frame: conditioning frames (prompted) and tracked frames."""

    conditioning: dict[int, Decoded] = field(default_factory=dict)
    tracked: dict[int, Decoded] = field(default_factory=dict)
    memories: dict[int, torch.Tensor] = field(default_factory=dict)  # frame -> memory features (bf16)


class Tracker:
    """The host's bookkeeping over the four calls: prompts (before the propagation), then frame by frame from the
    earliest prompted frame, per object a tracked frame's memory selection, the decoder with multimask output and
    the memory encoder (prompted frames keep their prompt's result)."""

    def __init__(self, model, frames: list[np.ndarray]):
        self.model = model
        self.frames = frames
        self.objects: list[ObjectState] = []
        self.cache: tuple[int, dict] | None = None

    def features(self, frame: int) -> dict:
        if self.cache is None or self.cache[0] != frame:  # the predictor caches the most recent frame only
            self.cache = (frame, image_encoder(self.model, self.frames[frame]))
        return self.cache[1]

    def add_prompt(self, frame: int, obj: int, prompt: Prompt) -> None:
        """add_new_points_or_box / add_new_mask before any tracking: an initial conditioning frame of obj; its memory is
        encoded as propagate_in_video_preflight does (from the stored low-res logits)."""
        while len(self.objects) <= obj:
            self.objects.append(ObjectState())
        state = self.objects[obj]
        if frame in state.conditioning:  # the predictor would refine that prompt's result with its mask logits
            raise ValueError(f"object {obj} already has a prompt on frame {frame}")
        features = self.features(frame)
        if prompt.mask is not None:
            out = mask_as_output(self.model, features, prompt.mask)
        else:
            multimask = self.model._use_multimask(True, _points(self.model, prompt.points, prompt.labels))
            out = mask_decoder(self.model, memory_attention(self.model, features["embedding"], [], [], 0), features,
                               prompt.points, prompt.labels, multimask)
        state.conditioning[frame] = out
        state.memories[frame] = memory_encoder(self.model, features["embedding"], out.low_res, out.object_score, True)

    def selection(self, state: ObjectState, frame: int) -> tuple[list, list]:
        """_prepare_memory_conditioned_features' memories for a tracked frame: every conditioning frame (t_pos 0, in
        prompt order), then frames t - 6 .. t - 1 (t_pos 1 .. 6) that were tracked; object pointers of the
        conditioning frames up to t (signed distance t - frame), then of tracked frames t - 1 .. t - 15."""
        model = self.model
        memories = [(state.memories[t], 0) for t in state.conditioning]
        for t_pos in range(1, model.num_maskmem):
            previous = frame - (model.num_maskmem - t_pos)
            if previous in state.tracked:
                memories.append((state.memories[previous], t_pos))
        pointers = [(out.obj_ptr, frame - t) for t, out in state.conditioning.items() if t <= frame]
        for t_diff in range(1, min(len(self.frames), model.max_obj_ptrs_in_encoder)):
            t = frame - t_diff
            if t < 0:
                break
            if t in state.tracked:
                pointers.append((state.tracked[t].obj_ptr, t_diff))
        return memories, pointers

    def propagate(self):
        """Yields (frame, low-res logits [objects][256][256]) from the earliest prompted frame to the last frame."""
        start = min(t for state in self.objects for t in state.conditioning)
        for frame in range(start, len(self.frames)):
            logits = []
            for state in self.objects:
                if frame in state.conditioning:
                    logits.append(state.conditioning[frame].low_res)
                    continue
                features = self.features(frame)
                memories, pointers = self.selection(state, frame)
                conditioned = memory_attention(self.model, features["embedding"], memories, pointers,
                                               len(self.frames))
                out = mask_decoder(self.model, conditioned, features, multimask=self.model._use_multimask(False, None))
                state.tracked[frame] = out
                state.memories[frame] = memory_encoder(self.model, features["embedding"], out.low_res,
                                                       out.object_score, False)
                logits.append(out.low_res)
            yield frame, torch.stack(logits)
