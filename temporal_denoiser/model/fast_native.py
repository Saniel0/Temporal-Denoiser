"""A narrow, native-resolution DaND spatial prior and a native recurrent output."""

import torch
import torch.nn.functional as F
from torch import nn

from .fast_detail import FastDetailFilter
from .spatial_prior import SpatialPrior, conv_pair
from .temporal_filter import frame_scale, reprojection, warp


class CompactSpatialPrior(SpatialPrior):
    def __init__(self, full_width=16):
        nn.Module.__init__(self)
        self.encoder = nn.ModuleList(
            conv_pair(i, o)
            for i, o in (
                (9, full_width),
                (full_width, 24),
                (24, 32),
                (32, 48),
                (48, 64),
            )
        )
        self.decoder = nn.ModuleList(
            conv_pair(i, o)
            for i, o in ((96, 48), (72, 32), (32 + full_width, 24), (33, full_width))
        )
        self.rgb = nn.Conv2d(full_width, 3, 3, padding=1)


class FastNativeFilter(FastDetailFilter):
    def __init__(self):
        super().__init__(detail_only=True)
        self.spatial_stride = 1
        self.prior = CompactSpatialPrior()

    def spatial_estimate(self, accumulated, alb, normal, scale, broad):
        return self.prior(accumulated, alb, normal, scale), alb


class CompactNativeFilter(nn.Module):
    """Spend the spatial budget in the native U-Net, then route RGB and history per pixel."""

    spatial_stride = 1
    local_detail = False
    narrow_prior = True
    initial_state = staticmethod(FastNativeFilter.initial_state)

    def __init__(self):
        super().__init__()
        self.prior = CompactSpatialPrior(full_width=8)
        self.retention = nn.Parameter(torch.tensor(2.2))
        self.change_slope = nn.Parameter(torch.tensor(6.0))
        self.fusion = nn.Sequential(
            nn.Conv2d(16, 8, 1), nn.LeakyReLU(0.1), nn.Conv2d(8, 5, 1)
        )
        nn.init.zeros_(self.fusion[-1].weight)
        nn.init.zeros_(self.fusion[-1].bias)

    def forward(self, frame, history):
        rgb, alb, normal, depth, rough, flow = frame.split((3, 3, 3, 1, 1, 2), 1)
        h, w = rgb.shape[-2:]
        grid, inside = reprojection(flow)
        old, past, norm0, z0, age = warp(history, grid).split((3, 3, 3, 1, 1), 1)
        z = torch.log1p(depth.clamp(0, 10000))
        valid = (
            (-6 * (z0 - z).abs() - 2 * (norm0 - normal).square().sum(1, True)).exp()
            * inside
            * age.clamp(0, 1)
        )
        means = F.avg_pool2d(
            torch.cat((rgb, old), 1), 8, 8, ceil_mode=True, count_include_pad=False
        )
        now, before = means.split(3, 1)
        has_light = rgb.amax((1, 2, 3), keepdim=True) > 0
        scale = torch.where(
            has_light,
            frame_scale(rgb),
            before.mean((1, 2, 3), keepdim=True).clamp_min(1e-8),
        )
        change = ((now - before).abs() / (0.12 * scale + now + before)).mean(1, True)
        trust = (
            self.retention.float() - self.change_slope.float().clamp_min(0) * change
        ).sigmoid()
        trust = F.interpolate(
            trust, scale_factor=8, mode="bilinear", align_corners=False
        )[..., :h, :w]
        keep = valid * age / (1 + age) * trust
        accum = (rgb + keep * (old - rgb)).clamp_min(0)
        prior = self.prior(accum, alb, normal, scale)
        features = torch.cat(
            (
                (accum / scale).log1p(),
                (prior / scale).log1p(),
                (past / scale).log1p(),
                alb,
                valid,
                rough,
                age / 32,
                trust,
            ),
            1,
        ).to(self.fusion[0].weight.dtype)
        gain, sample, reuse = self.fusion(features).float().split((3, 1, 1), 1)
        limit = scale + 4 * prior.mean(1, True) + 2 * valid * past.mean(1, True)
        bounded = accum * (limit / accum.mean(1, True).clamp_min(1e-12)).clamp_max(1)
        spatial = torch.lerp(
            prior * gain.clamp(-3, 3).exp(), bounded, (sample - 3.5).sigmoid()
        )
        out = torch.lerp(
            spatial * has_light, past, valid * trust * reuse.sigmoid()
        ).clamp_min(0)
        return out, torch.cat(
            (accum, out, normal, z, (1 + valid * age).clamp_max(32)), 1
        )
