"""Training-only supervision from an independently rolled-out denoiser."""

import torch
import torch.nn.functional as F

from rill.model import frame_scale


def transfer_loss(student, teacher, target):
    """Match reliable local structure across both draws, preserving clean targets."""
    # The teacher has no access to high-spp targets. Use the high-spp image here
    # only to weight examples. When the teacher misses a contour its contribution
    # should fall on *both* draws. Keep every original reference loss active.
    b, t = target.shape[:2]
    scale = frame_scale(target[:, 0]).clamp_min(1e-6)[:, None]

    def bands(x):
        values = torch.log1p(x.reshape(-1, b, t, *x.shape[2:]) / scale)
        y = values[:, :, 2:].flatten(1, 2).flatten(0, 1)
        low = F.avg_pool2d(y, 7, 1, 3, count_include_pad=False)
        return (y - low).view(-1, b * (t - 2), *y.shape[-3:])

    with torch.no_grad():
        a, b2 = bands(teacher).unbind()
        truth = bands(target)[0]
        shared = (a + b2) * 0.5
        discrepancy = (shared - truth).abs() + 0.5 * (a - b2).abs()
        structure = truth.abs().mean(1, keepdim=True)
        reliability = (
            1 + discrepancy.mean(1, keepdim=True) / (0.04 + 0.32 * structure)
        ).reciprocal()
        weights = reliability * (0.2 + structure.clamp_max(0.5) * 4)
    output = bands(student)
    cost = (output - shared).abs().mean(2, keepdim=True)
    return (weights * cost).mean() / weights.mean().clamp_min(0.04)
