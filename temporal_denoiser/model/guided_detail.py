"""Reconstruct local detail around a frozen recurrent fast02 estimate."""

import torch
import torch.nn.functional as F
from torch import nn

from .temporal_filter import frame_scale


class GuidedDetail(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.LeakyReLU(0.1),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.LeakyReLU(0.1),
            nn.Conv2d(32, 12, 3, padding=1),
            nn.PixelShuffle(2),
        )
        nn.init.zeros_(self.encoder[-2].weight)
        nn.init.zeros_(self.encoder[-2].bias)

    def forward(self, frame, anchor, state):
        accumulated = state[:, :3]
        # Scale follows the available radiance, including reprojected light on
        # an empty sample frame. The correction stays zero on an empty history.
        unit = frame_scale(anchor)
        features = torch.cat(
            (
                (anchor / unit).log1p(),
                (accumulated / unit).log1p(),
                frame[:, 3:9],
                state[:, 9:10] * 0.1,
                frame[:, 10:11],
                state[:, 10:11] / 32,
                (frame[:, :3].mean(1, True) / unit).log1p(),
            ),
            1,
        )
        h, w = anchor.shape[-2:]
        delta = self.encoder(features.to(self.encoder[0].weight.dtype)).float()
        delta = delta[..., :h, :w].tanh()
        # Share most of the correction across RGB to limit noise-induced tint.
        delta = 0.65 * delta.mean(1, True) + 0.35 * delta
        if anchor.device.type == "mps":
            # MPS can read spurious values at an implicit pool boundary, even
            # for a zero frame. Explicit support gives the same border average.
            border = (1, 1, 1, 1)
            support = F.avg_pool2d(F.pad(torch.ones_like(anchor[:, :1]), border), 3, 1)
            patch = F.avg_pool2d(F.pad(anchor, border), 3, 1) / support
        else:
            patch = F.avg_pool2d(anchor, 3, 1, 1, count_include_pad=False)
        delta = 0.5 * (anchor + patch) * delta
        low = F.avg_pool2d(delta, 8, 8, ceil_mode=True, count_include_pad=False)
        low = F.interpolate(low, scale_factor=8, mode="bilinear", align_corners=False)
        return (anchor + delta - 0.85 * low[..., :h, :w]).clamp_min(0)


class GuidedFrame(nn.Module):
    def __init__(self, base, correction):
        super().__init__()
        self.base = base
        self.correction = correction

    def initial_state(self, frame):
        return self.base.initial_state(frame)

    def forward(self, frame, history):
        anchor, new_history = self.base(frame, history)
        return self.correction(frame, anchor, new_history), new_history
