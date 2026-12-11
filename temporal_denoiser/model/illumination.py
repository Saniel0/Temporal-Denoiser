"""Low-frequency illumination correction for a frozen native student."""

import torch
import torch.nn.functional as F
from torch import nn


class IlluminationCorrection(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(12, 24, 3, padding=1),
            nn.LeakyReLU(0.1),
            nn.Conv2d(24, 24, 3, padding=1),
            nn.LeakyReLU(0.1),
            nn.Conv2d(24, 3, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    @staticmethod
    def pool(x):
        return F.avg_pool2d(x, 16, 16, ceil_mode=True, count_include_pad=False)

    @staticmethod
    def features(current, accumulated, pred, albedo):
        unit = (
            0.08 * pred.mean((1, 2, 3), keepdim=True) + pred.mean(1, True)
        ).clamp_min(1e-8)
        return torch.cat(
            (
                (current / unit).log1p(),
                (accumulated / unit).log1p(),
                (pred / unit).log1p(),
                albedo,
            ),
            1,
        )

    def forward(self, features):
        return (
            0.85 * self.net(features.to(self.net[0].weight.dtype)).float().tanh()
        ).exp()


class CorrectedNativeFrame(nn.Module):
    def __init__(self, base, correction):
        super().__init__()
        self.base = base
        self.correction = correction

    def initial_state(self, frame):
        return self.base.initial_state(frame)

    def forward(self, frame, history):
        out, next_history = self.base(frame, history)
        # The frozen model keeps its own prediction in its recurrent state.
        # The correction is a causal output adjustment with no additional state.
        low = self.correction.pool
        features = self.correction.features(
            low(frame[:, :3]), low(next_history[:, :3]), low(out), low(frame[:, 3:6])
        )
        gain = self.correction(features)
        h, w = out.shape[-2:]
        return out * F.interpolate(
            gain, scale_factor=16, mode="bilinear", align_corners=False
        )[..., :h, :w], next_history
