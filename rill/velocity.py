"""Motion cues for learning history trust. The input flow still drives reprojection."""

import torch
import torch.nn.functional as F
from torch import nn


def encode(flow, mode):
    """Eight channels in [-1, 1], with equal input widths in all ablations."""
    speed = flow / (flow.abs() + 1.5)
    zero = torch.zeros_like(speed)
    if mode == "speed":
        return torch.cat((speed, zero, zero, zero), 1)
    f = flow - flow.floor()
    spread = 4 * f * (1 - f)
    # Continuous at integer pixel crossings. This odd component distinguishes
    # a quarter-pixel shift from a three-quarter shift at equal filter width.
    skew = 2.5 * spread * (1 - 2 * f)
    if mode == "phase":
        return torch.cat((speed, spread, skew, zero), 1)
    if mode != "relative":
        raise ValueError(mode)
    local = flow - F.avg_pool2d(flow, 3, 1, 1, count_include_pad=False)
    relative = local / (local.abs() + 0.4)
    return torch.cat((speed, spread, skew, relative), 1)


@torch.no_grad()
def expand(source):
    """Fuse the new inputs into both old convolutions, preserving existing weights."""
    if source.in_channels != 16 or source.groups != 1 or source.bias is None:
        raise ValueError("Expected 16-channel input projection")
    conv = nn.Conv2d(
        24,
        source.out_channels,
        source.kernel_size,
        source.stride,
        source.padding,
        source.dilation,
    ).to(source.weight)
    conv.weight.zero_()
    conv.weight[:, :16].copy_(source.weight)
    conv.bias.copy_(source.bias)
    return conv
