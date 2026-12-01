"""RoMa v2 on the evaluation pairs (benzene.models.lightglue.prepare_data with their colour images,
evaluation.load_color_pair): the network input, one pass A -> B, RoMa's match sampling with a seeded generator.

Settings (what the network sees):
  size    the input resolution H x W (RoMa resizes both images to it, aspect not kept): 640 x 640 its "base" setting,
          512 x 512 "fast", 320 x 320 "turbo"
  resize  "torch": RoMa's own match() - F.interpolate bicubic with antialiasing on the [0, 1] image (fp32);
          "pil": PIL's bicubic on the uint8 image (the device input: uint8 codes, x / 255 exact)
  matches the matches sampled for the pose (RoMa's sample(): 4x that many by the overlap within the frame, then that
          many of them by 1 / (1 + KDE density), density < 10 excluded), 5000 as in RoMa's demos
run_pair() outputs (CPU): warp [H, W, 2] (A's pixel grid at the network resolution -> normalized positions in B),
overlap [H, W] (sigmoid of the overlap logit), precision [H, W, 3] (p00, p10, p11), and the sampled matches as the
matcher evaluation reads them: kpts0, kpts1 [k, 2] pixel coordinates of the original images (pixel centres at
integers, the intrinsics' convention), mconf0 [k] (their overlap), matches0 = arange(k).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from ..lightglue import evaluation
from .network import Network, grid, load_network

KDE_STD = 0.1


@dataclass(frozen=True)
class Settings:
    size: tuple[int, int] = (640, 640)  # (H, W)
    resize: str = "pil"
    matches: int = 5000

    @property
    def name(self) -> str:
        return f"{self.size[0]}x{self.size[1]}-{self.resize}-m{self.matches}"


def load_pair(path) -> dict:
    return evaluation.load_color_pair(path)


def load_model(device: str = "cuda:0") -> Network:
    return load_network(device)


def network_image(rgb: np.ndarray, settings: Settings) -> torch.Tensor:
    """[1, 3, H, W] fp32 in [0, 1] of a uint8 [h, w, 3] image at settings.size (CPU)."""
    H, W = settings.size
    if settings.resize == "pil":
        if rgb.shape[:2] != (H, W):
            rgb = np.asarray(Image.fromarray(rgb).resize((W, H), Image.Resampling.BICUBIC))
        return torch.from_numpy(np.array(rgb)).permute(2, 0, 1)[None].float() / 255
    assert settings.resize == "torch", settings.resize
    x = torch.from_numpy(np.array(rgb)).permute(2, 0, 1)[None].float() / 255
    return F.interpolate(x, size=(H, W), mode="bicubic", align_corners=False, antialias=True)


def network_codes(rgb: np.ndarray, settings: Settings) -> torch.Tensor:
    """The device input of a "pil" setting: uint8 [3, H, W] (network_image = codes / 255)."""
    assert settings.resize == "pil"
    H, W = settings.size
    if rgb.shape[:2] != (H, W):
        rgb = np.asarray(Image.fromarray(rgb).resize((W, H), Image.Resampling.BICUBIC))
    return torch.from_numpy(np.array(rgb)).permute(2, 0, 1).contiguous()


def kde(x: torch.Tensor, std: float = KDE_STD) -> torch.Tensor:
    """RoMa's kde (half precision): the Gaussian density of each row of x among all rows."""
    x = x.half()
    return (-(torch.cdist(x, x) ** 2) / (2 * std**2)).exp().sum(dim=-1)


def sample(warp: torch.Tensor, overlap: torch.Tensor, count: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """RoMa's sample() of one direction with a seeded generator: matches [k, 4] (x_A, y_A, x_B, y_B normalized) and
    their overlap [k]."""
    H, W, _ = warp.shape
    generator = torch.Generator(device=warp.device).manual_seed(seed)
    matches = torch.cat((grid(H, W, warp.device)[0], warp), dim=-1).reshape(-1, 4)
    weights = overlap.reshape(-1) * matches.abs().amax(dim=-1).le(1 - 1 / H).float()
    chosen = torch.multinomial(weights, 4 * count, replacement=False, generator=generator)
    matches, weights = matches[chosen], weights[chosen]
    density = kde(matches)
    p = 1 / (density + 1)
    p[density < 10] = 1e-7
    balanced = torch.multinomial(p, min(count, len(matches)), replacement=False, generator=generator)
    return matches[balanced], weights[balanced]


def to_pixels(x: torch.Tensor, width: int, height: int) -> torch.Tensor:
    """Normalized positions -> pixel coordinates with pixel centres at integers."""
    return torch.stack(((x[:, 0] + 1) / 2 * width - 0.5, (x[:, 1] + 1) / 2 * height - 0.5), dim=-1)


def outputs(rec: dict, warp: torch.Tensor, confidence: torch.Tensor, settings: Settings, seed: int) -> dict:
    """run_pair's outputs from the network's warp [H, W, 2] and confidence [H, W, 4] (any device)."""
    overlap = confidence[..., 0].float().sigmoid()
    matches, mconf = sample(warp.float(), overlap, settings.matches, seed)
    h0, w0 = rec["image0"].shape
    h1, w1 = rec["image1"].shape
    out = {"warp": warp.float(), "overlap": overlap, "precision": confidence[..., 1:4].float(),
           "kpts0": to_pixels(matches[:, :2], w0, h0), "kpts1": to_pixels(matches[:, 2:], w1, h1), "mconf0": mconf,
           "matches0": torch.arange(len(matches))}
    return {k: v.cpu() for k, v in out.items()}


def run_pair(net: Network, rec: dict, settings: Settings, seed: int) -> dict:
    images = [network_image(rec[f"rgb{i}"].numpy(), settings).to(net.device) for i in (0, 1)]
    out = net(images[0], images[1])
    return outputs(rec, out["warp"][0], out["confidence"][0], settings, seed)
