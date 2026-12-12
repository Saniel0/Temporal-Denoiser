"""Learned surface-conditioned reprojection and reconstruction at native resolution."""

import torch
import torch.nn.functional as F
from torch import nn

from rill.layers import read_history


class Correspondence(nn.Module):
    """Use a shared point embedding for previous keys and current queries."""

    def __init__(self, mode):
        super().__init__()
        if mode not in ("taps", "moments", "local"):
            raise ValueError(mode)
        self.mode = mode
        self.channels = {"taps": 8, "moments": 11, "local": 6}[mode]
        self.embed = nn.Conv2d(8, 2 if mode == "taps" else 1, 1, bias=False)
        # A nonconstant initialization avoids a zero derivative of the kernel.
        # The embedding can adapt to surfaces with unreliable diffuse guides.
        with torch.no_grad():
            self.embed.weight.mul_(0.25)
            self.embed.weight[0, :3] += 0.30
            self.embed.weight[0, 7] += 0.8
            if mode == "taps":
                self.embed.weight[1, 6] += 1.8
                self.embed.weight[1, 3:6] += 0.32
        if mode == "local":
            self.gain = nn.Conv2d(32, 3, 3, padding=1)
            nn.init.zeros_(self.gain.weight)
            nn.init.constant_(self.gain.bias, 0.45)

    def project(self, descriptor):
        return self.embed(descriptor).float()

    def pack(self, rgb, key):
        if self.mode == "taps":
            return [key]
        if self.mode == "moments":
            return [key, key.square(), key * rgb]
        return []

    def read(self, history, grid, motion, key):
        if self.mode == "taps":
            return cross_attention(history, motion, grid, key)
        prev = read_history(history, grid)
        if self.mode == "local":
            return prev
        # The conditional RGB estimate uses all four source samples through
        # their moments. Premultiply by the same in-frame mass as the parent.
        mass = prev[:, 4:5]
        mean = prev / mass.clamp_min(1e-5)
        rgb, _, q, qq, product = mean.split((3, 3, 1, 1, 3), 1)
        adjustment = regression(rgb, key, q, qq, product)
        return torch.cat(
            ((prev[:, :3] + adjustment * mass).clamp_min(0), prev[:, 3:6]), 1
        )

    def display(self, rgb, key, context, stride):
        h, w = rgb.shape[-2:]
        values = torch.cat((rgb, key, key.square(), rgb * key), 1)
        mean = F.avg_pool2d(values, 3, 1, 1, count_include_pad=False)
        base, q, qq, product = mean.split((3, 1, 1, 3), 1)
        gain = F.interpolate(
            self.gain(context).float(),
            scale_factor=stride,
            mode="bilinear",
            align_corners=False,
        )[:, :, :h, :w].tanh()
        return (rgb + gain * regression(base, key, q, qq, product)).clamp_min(0)


def regression(rgb, key, q, qq, product):
    """Fit a regularized local RGB slope, with bounded extrapolation."""
    variance = (qq - q.square()).clamp_min(0)
    distance = key - q
    # Cap the leverage of queries well outside the observed key distribution.
    slope = distance / (variance + 0.0025 + 0.08 * distance.square())
    return (product - rgb * q) * slope


def cross_attention(history, motion, grid, key):
    """Four distinct fetches in one nearest-neighbor grid_sample. No pre-blend."""
    n, _, h, w = history.shape
    frac = (motion - motion.floor()).permute(0, 2, 3, 1)
    dx, dy = frac.split(1, -1)
    prior = torch.cat(((1 - dx) * (1 - dy), dx * (1 - dy), (1 - dx) * dy, dx * dy), -1)
    # Keep offsets on-device, including during training graph capture.
    x = grid[..., :1] - dx * (2.0 / w)
    y = grid[..., 1:] - dy * (2.0 / h)
    right, below = x + 2.0 / w, y + 2.0 / h
    xs = torch.cat((x, right, x, right), -1)
    ys = torch.cat((y, y, below, below), -1)
    lookup = torch.stack((xs, ys), -1).reshape(n, h, w * 4, 2)
    samples = F.grid_sample(history, lookup, mode="nearest", align_corners=False)
    taps = samples.reshape(n, 8, h, w, 4)
    d = ((taps[:, 6:] - key.unsqueeze(-1)) * 6.0).square().sum(1)
    score = prior * (-d).exp()
    weights = score / score.sum(-1, keepdim=True).clamp_min(0.06)
    return (taps[:, :6] * weights.unsqueeze(1)).sum(-1)
