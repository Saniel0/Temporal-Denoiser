"""Portable spatial branch adapted from Intel Open Image Denoise's large U-Net.

Copyright 2018 Intel Corporation. SPDX-License-Identifier: Apache-2.0
Modified for recurrent training with per-frame exposure, arbitrary image sizes,
differentiable transfer functions, and native PyTorch layer groups.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn

PU_MAX = 0.192653254 * math.log(65504 + 0.00626026094) + 0.998620152


def encode_pu(x):
    power = 1.64593172 * x.clamp_min(1.5794576e-6).pow(0.431384981) - 0.00294139609
    log = 0.192653254 * torch.log(x + 0.00626026094) + 0.998620152
    return (
        torch.where(
            x < 1.5794576e-6, 1412.83765 * x, torch.where(x < 0.0322087631, power, log)
        )
        / PU_MAX
    )


def decode_pu(y):
    y = (y.float() * PU_MAX).clamp(0, PU_MAX)
    power = ((y + 0.00294139609) / 1.64593172).pow(1 / 0.431384981)
    log = torch.exp((y - 0.998620152) / 0.192653254) - 0.00626026094
    return torch.where(
        y < 0.00223151711, y / 1412.83765, torch.where(y < 0.370974749, power, log)
    )


def conv_pair(i, o):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(o, o, 3, padding=1),
        nn.ReLU(),
    )


class SpatialPrior(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.ModuleList(
            conv_pair(i, o)
            for i, o in [(9, 64), (64, 96), (96, 128), (128, 192), (192, 256)]
        )
        self.decoder = nn.ModuleList(
            conv_pair(i, o) for i, o in [(384, 192), (288, 128), (192, 96), (105, 64)]
        )
        self.rgb = nn.Conv2d(64, 3, 3, padding=1)

    def forward(self, rgb, albedo, normal, scale):
        h, w = rgb.shape[-2:]
        exposure = 0.18 / scale
        feat = torch.cat((encode_pu(rgb * exposure), albedo, 0.5 * normal + 0.5), 1)
        x = F.pad(feat, (0, (-w) % 16, 0, (-h) % 16), mode="replicate")
        skips = [x]
        for stage in self.encoder[:-1]:
            x = F.max_pool2d(stage(x), 2)
            skips.append(x)
        x = self.encoder[-1](x)
        for stage, skip in zip(self.decoder, reversed(skips[:-1])):
            x = F.interpolate(x, scale_factor=2, mode="nearest")
            x = stage(torch.cat((x, skip), 1))
        return decode_pu(self.rgb(x)[..., :h, :w]) / exposure
