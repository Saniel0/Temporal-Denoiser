"""Stride-one denoising with native RGB, geometric and learned recurrent state."""

import torch
import torch.nn.functional as F
from torch import nn

from temporal_denoiser.model.temporal_filter import frame_scale, reprojection, warp
from temporal_denoiser.runs.hybrid2ms01.model import luma


class FullNativeFilter(nn.Module):
    tile = 1

    def __init__(self, setup="full_native8"):
        super().__init__()
        self.setup = setup
        self.atrous = setup == "full_native_atrous8"
        if self.atrous:
            tap = torch.tensor([0.25, 0.5, 0.25])
            kernel = torch.outer(tap, tap).expand(6, 1, 3, 3).contiguous()
            self.register_buffer("tent_kernel", kernel, persistent=False)
        self.stem = nn.Conv2d(18, 8, 1)
        self.spatial = nn.Conv2d(8, 8, 3, padding=1)
        self.context = nn.Conv2d(8, 8, 3, padding=3, dilation=3)
        self.head = nn.Conv2d(8, 10, 1)
        self.history_bias = nn.Parameter(torch.tensor(3.0))
        self.change_slope = nn.Parameter(torch.tensor(6.0))
        with torch.no_grad():
            self.head.weight.mul_(0.1)
            self.head.bias.zero_()
            self.head.bias[:3].copy_(torch.tensor([-1.5, 0.0, 1.0]))

    def empty_state(self, frame):
        return frame.new_zeros(frame.shape[0], 10, *frame.shape[-2:])

    def forward(self, color, albedo, normal, depth, roughness, flow, history):
        z = depth.clamp(0, 10000).log1p()
        scale = frame_scale(color).clamp_min(1.0e-8)
        grid, inside = reprojection(flow)
        old, old_z, old_n, age, features = warp(history, grid).split((3, 1, 3, 1, 2), 1)
        trust = (
            inside
            * (
                -8 * (z - old_z).abs() - 3 * (normal - old_n).square().sum(1, True)
            ).exp()
        )
        support = trust * (age / (age + 1))
        # Fixed-support estimates slide by one pixel. Their outputs retain H and W.
        means = F.avg_pool2d(
            torch.cat((luma(color), luma(old)), 1), 5, 1, 2, count_include_pad=False
        )
        now, before = means.split(1, dim=1)
        change = (now - before) / (0.12 * scale + now + before)
        keep = (
            support
            * (
                self.history_bias.float()
                - self.change_slope.float().clamp_min(0) * change.abs()
            ).sigmoid()
        )
        accum = torch.lerp(color, old, keep)
        if self.atrous:
            # Undecimated binomial filters span 3, 7, 15 and 31 pixels. Each pass
            # evaluates all image positions, including between its dilated taps.
            field = torch.cat(((accum / scale).clamp_max(65000), albedo), 1).to(
                self.tent_kernel.dtype
            )
            for dilation in (1, 2, 4, 8):
                field = F.conv2d(
                    F.pad(field, (dilation,) * 4, mode="replicate"),
                    self.tent_kernel,
                    dilation=dilation,
                    groups=6,
                )
                if dilation == 1:
                    near = field[:, :3].float() * scale
            broad = field[:, :3].float() * scale
            broad_albedo = field[:, 3:].float()
        else:
            near = F.avg_pool2d(accum, 3, 1, 1, count_include_pad=False)
            broad, broad_albedo = F.avg_pool2d(
                torch.cat((near, albedo), 1), 7, 1, 3, count_include_pad=False
            ).split(3, dim=1)
        guides = torch.cat(
            (
                (accum / scale).log1p(),
                (broad / scale).log1p(),
                albedo,
                normal,
                z * 0.1,
                roughness,
                keep,
                change,
                features * support,
            ),
            1,
        )
        x = F.leaky_relu(self.stem(guides.to(self.stem.weight.dtype)), 0.1)
        x = x + F.leaky_relu(self.spatial(x), 0.1)
        x = x + F.leaky_relu(self.context(x), 0.1)
        head = self.head(x).float()
        w0, w1, w2 = head[:, :3].softmax(1).split(1, dim=1)
        modulation = ((albedo - broad_albedo) / (0.16 + broad_albedo)).clamp(-0.85, 2)
        modulation = modulation * (albedo.amax(1, True) > 0) * head[:, 6:7].sigmoid()
        base = w0 * accum + w1 * near + w2 * broad * (1 + modulation)
        black = 0.03 * scale
        rgb = ((base + black) * (1.8 * head[:, 3:6].tanh()).exp() - black).clamp_min(0)
        clean = torch.lerp(accum, rgb, 0.1 + 0.8 * head[:, 7:8].sigmoid())
        latent = torch.lerp(head[:, 8:10].tanh(), features, 0.5 * keep)
        state = torch.cat(
            (clean, z, normal, (1 + age * trust).clamp_max(24), latent), 1
        )
        return rgb, state
