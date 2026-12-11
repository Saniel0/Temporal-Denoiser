"""Reduced-resolution spatial prior with native-resolution recurrent reconstruction."""

import torch
import torch.nn.functional as F
from torch import nn

from .spatial_prior import SpatialPrior
from .temporal_filter import frame_scale, reprojection, warp


class FastTemporalFilter(nn.Module):
    """Use the same frame and history contract as the release."""

    def __init__(self, spatial_stride=4, local_detail=False, narrow_prior=False):
        super().__init__()
        if spatial_stride not in (2, 3, 4):
            raise ValueError("Spatial stride must be 2, 3 or 4")
        self.spatial_stride = spatial_stride
        self.local_detail = local_detail
        self.narrow_prior = narrow_prior
        self.prior = SpatialPrior()
        if narrow_prior:
            for block in (*self.prior.encoder, *self.prior.decoder):
                first, second = block[0], block[2]
                width = first.out_channels // 2
                block[0] = nn.Conv2d(first.in_channels, width, 3, padding=1)
                block[2] = nn.Conv2d(width, second.out_channels, 3, padding=1)
        self.detail = nn.Sequential(
            nn.Conv2d(16, 24, 3, stride=2, padding=1),
            nn.LeakyReLU(0.1),
            nn.Conv2d(24, 24, 3, padding=1),
            nn.LeakyReLU(0.1),
            nn.Conv2d(24, 24, 1),
            nn.PixelShuffle(2),
        )
        nn.init.zeros_(self.detail[-2].weight)
        nn.init.zeros_(self.detail[-2].bias)
        if local_detail:
            # Start close to the warm-started predictor. Learn how much of the
            # current neighborhood to use and how much raw history to retain.
            self.local_mix = nn.Conv2d(24, 4, 1)
            nn.init.zeros_(self.local_mix.weight)
            nn.init.constant_(self.local_mix.bias, -2.0)
            self.retention = nn.Parameter(torch.tensor(2.197225))
            self.change_slope = nn.Parameter(torch.tensor(6.0))

    @staticmethod
    def initial_state(frame):
        return torch.zeros_like(frame[:, :11])

    def reduce(self, x):
        return F.avg_pool2d(
            x,
            self.spatial_stride,
            stride=self.spatial_stride,
            ceil_mode=True,
            count_include_pad=False,
        )

    def forward(self, frame, history):
        rgb, alb, normal, depth, rough, flow = frame.split((3, 3, 3, 1, 1, 2), 1)
        h, w = frame.shape[-2:]
        scale = frame_scale(rgb)
        z = torch.log1p(depth.clamp(0, 10000))
        grid, inside = reprojection(flow)
        old, past, norm0, z0, age = warp(history, grid).split((3, 3, 3, 1, 1), 1)
        valid = (
            (-6 * (z0 - z).abs() - 2 * (norm0 - normal).square().sum(1, True)).exp()
            * inside
            * age.clamp(0, 1)
        )
        retention = 0.9
        if self.local_detail:
            means = F.avg_pool2d(
                torch.cat((rgb, old), 1), 8, 8, ceil_mode=True, count_include_pad=False
            )
            now, before = means.split(3, 1)
            contrast = ((now - before).abs() / (0.12 * scale + now + before)).mean(
                1, True
            )
            trust = (
                self.retention.float()
                - self.change_slope.float().clamp_min(0) * contrast
            ).sigmoid()
            retention = F.interpolate(
                trust, scale_factor=8, mode="bilinear", align_corners=False
            )[..., :h, :w]
        keep = valid * age / (1 + age) * retention
        accumulated = (rgb + keep * (old - rgb)).clamp_min(0)
        low_rgb = self.reduce(accumulated)
        low_alb = self.reduce(alb)
        prior = self.prior(low_rgb, low_alb, self.reduce(normal), scale)
        prior, smooth_alb = F.interpolate(
            torch.cat((prior, low_alb), 1),
            scale_factor=self.spatial_stride,
            mode="bilinear",
            align_corners=False,
        )[..., :h, :w].split(3, 1)
        log_prior = torch.log1p(prior / scale)
        log_accum = torch.log1p(accumulated / scale)
        change = (torch.log1p(past / scale) - log_prior).abs().mean(1, True)
        features = torch.cat(
            (log_accum, log_prior, alb, normal, z * 0.1, rough, valid, change), 1
        )
        hidden = self.detail[1](
            self.detail[0](features.to(self.detail[0].weight.dtype))
        )
        hidden = self.detail[3](self.detail[2](hidden))
        head = self.detail[5](self.detail[4](hidden))[..., :h, :w].float()
        gain, material, identity, reuse = head.split((3, 1, 1, 1), 1)
        modulation = (alb + 0.12) / (smooth_alb + 0.12)
        spatial = (
            prior
            * (1 + material.sigmoid() * (modulation - 1))
            * gain.clamp(-4, 4).exp()
        )
        if self.local_detail:
            # A native 3x3 estimate preserves structures smaller than a prior pixel.
            # Use the current frame to give the head a direct response to light changes.
            near = F.avg_pool2d(rgb, 3, 1, 1, count_include_pad=False)
            local = (
                F.pixel_shuffle(self.local_mix(hidden), 2)[..., :h, :w]
                .float()
                .sigmoid()
            )
            spatial = torch.lerp(spatial, near, local)
        spatial = torch.lerp(spatial, accumulated, (identity - 2.8).sigmoid())
        spatial = spatial * (rgb.amax((1, 2, 3), keepdim=True) > 0)
        blend = valid * (reuse + 0.3).sigmoid()
        if self.local_detail:
            blend = blend * retention
        out = torch.lerp(spatial, past, blend).clamp_min(0)
        return out, torch.cat(
            (accumulated, out, normal, z, (1 + valid * age).clamp_max(32)), 1
        )
