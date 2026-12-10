"""Causal low-frequency correction around a frozen Stage 4 denoiser."""

import torch
import torch.nn.functional as F
from torch import nn

from .temporal_filter import warp


def pool4(value):
    return F.avg_pool2d(value, 4, stride=4, ceil_mode=True, count_include_pad=False)


class PairedTemporalFilter(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.head = nn.Sequential(
            nn.Conv2d(15, 32, 3, padding=1),
            nn.LeakyReLU(0.1),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.LeakyReLU(0.1),
            nn.Conv2d(32, 4, 1),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    @staticmethod
    def initial_state(frame):
        return torch.cat(
            (torch.zeros_like(frame[:, :11]), torch.zeros_like(frame[:, :3])), 1
        )

    def forward(self, frame, state):
        baseline, base_state, grid, valid, scale = self.base.reconstruct(
            frame, state[:, :11].detach()
        )
        old = warp(state[:, 11:14], grid)
        scale = scale.clamp_min(1e-8)
        current = torch.log1p(baseline / scale)
        delta = torch.log1p(old / scale) - current
        raw_delta = torch.log1p(frame[:, :3] / scale) - current
        visibility = pool4(valid)
        history_delta = pool4(valid * delta.clamp(-0.7, 0.7)) / visibility.clamp_min(
            0.05
        )
        features = torch.cat(
            (
                pool4(current),
                history_delta,
                pool4(raw_delta),
                pool4(raw_delta.abs().mean(1, keepdim=True)),
                pool4(delta.abs().mean(1, keepdim=True)),
                visibility,
                pool4(frame[:, 10:11]),
                pool4(torch.log1p(frame[:, 11:13].abs().sum(1, keepdim=True))),
                pool4(frame[:, 3:6].mean(1, keepdim=True)),
            ),
            1,
        )
        weights = self.head(features).float().tanh()
        # A learned history blend plus a bounded RGB residual, both on the coarse grid.
        coarse = 0.8 * weights[:, :1] * history_delta + 0.12 * weights[:, 1:]
        correction = F.interpolate(
            coarse, size=baseline.shape[-2:], mode="bilinear", align_corners=False
        )
        # Exactly zero at initialization and where no history is available.
        output = (
            baseline + (baseline + scale) * ((correction * valid).exp() - 1)
        ).clamp_min(0)
        return output, torch.cat((base_state, output), 1)
