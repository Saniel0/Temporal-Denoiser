"""Operations shared by the low-resolution and native-history families."""

import torch.nn.functional as F
from torch import nn

# Packed NCHW order starts with Combined RGB, then these five passes.
GUIDES = ("albedo", "normal", "depth", "roughness", "motion_vectors")
CHANNELS = (3, 3, 3, 1, 1, 2)


def layer(inputs, outputs, k=3, stride=1):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, k, stride, (k - 1) // 2), nn.LeakyReLU(0.1)
    )


def zero_projection(module):
    """Add a branch without changing the parent's initial prediction."""
    nn.init.zeros_(module.weight)
    if module.bias is not None:
        nn.init.zeros_(module.bias)
    return module


def log_depth(depth):
    return depth.clamp(0, 10000).log1p()


def pad_to(x, multiple):
    h, w = x.shape[-2:]
    if h % multiple or w % multiple:
        return F.pad(x, (0, (-w) % multiple, 0, (-h) % multiple), mode="replicate")
    return x


def read_history(history, grid, cubic=False):
    """Black outside the previous frame also clears carried coverage."""
    return F.grid_sample(
        history,
        grid,
        mode="bicubic" if cubic else "bilinear",
        padding_mode="zeros",
        align_corners=False,
    )
