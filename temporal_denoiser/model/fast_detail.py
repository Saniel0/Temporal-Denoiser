"""Native-pixel detail reconstruction for the third-resolution fast student."""

import torch
import torch.nn.functional as F
from torch import nn

from .fast_temporal import FastTemporalFilter
from .temporal_filter import frame_scale, reprojection, warp


class FastDetailFilter(FastTemporalFilter):
    def __init__(self, spread_excess=False, detail_only=False):
        super().__init__(spatial_stride=3, local_detail=True)
        if spread_excess and detail_only:
            raise ValueError(
                "Coarse excess recovery requires prefiltering the raw radiance"
            )
        self.native = nn.Sequential(
            nn.Conv2d(16, 16, 3, padding=1),
            nn.LeakyReLU(0.1),
            nn.Conv2d(16, 7, 1),
        )
        nn.init.zeros_(self.native[-1].weight)
        nn.init.zeros_(self.native[-1].bias)
        self.detail_only = detail_only
        self.spread_excess = spread_excess
        if spread_excess:
            self.restore_logit = nn.Parameter(torch.tensor(0.7))

    def spatial_estimate(self, accumulated, alb, normal, scale, broad):
        h, w = alb.shape[-2:]
        low_alb = self.reduce(alb)
        low_rgb = self.reduce(accumulated)
        if self.spread_excess:
            low_rgb = low_rgb + self.restore_logit.float().sigmoid() * broad
        prior = self.prior(low_rgb, low_alb, self.reduce(normal), scale)
        return F.interpolate(
            torch.cat((prior, low_alb), 1),
            scale_factor=3,
            mode="bilinear",
            align_corners=False,
        )[..., :h, :w].split(3, 1)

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

        broad = None
        if not self.detail_only:
            # A lone path cannot support its own brightness. Replicate borders so
            # a flat bright surface retains its scale even at the edge of a frame.
            brightness = rgb.mean(1, keepdim=True)
            neighborhood = F.avg_pool2d(
                F.pad(brightness, (1, 1, 1, 1), mode="replicate"), 3, 1
            )
            neighbors = ((9 * neighborhood - brightness) / 8).clamp_min(0)
            limit = (
                1.5 * scale + 4 * neighbors + 2.5 * valid * past.mean(1, keepdim=True)
            )
            bounded = rgb * (limit / brightness.clamp_min(1e-12)).clamp_max(1)
            if self.spread_excess:
                # Recover clipped energy in the broad illumination estimate. It
                # stays out of the native detail samples and the raw history.
                excess = self.reduce(rgb - bounded)
                broad = F.avg_pool2d(excess, 3, 1, 1, count_include_pad=False)
            rgb = bounded

        means = F.avg_pool2d(
            torch.cat((rgb, old), 1), 8, 8, ceil_mode=True, count_include_pad=False
        )
        now, before = means.split(3, 1)
        # A completely black draw has no exposure of its own. Use the pooled
        # raw history to keep the reuse logits invariant to a change of HDR units.
        has_light = rgb.amax((1, 2, 3), keepdim=True) > 0
        history_scale = before.mean((1, 2, 3), keepdim=True).clamp_min(1e-8)
        scale = torch.where(has_light, scale, history_scale)
        contrast = ((now - before).abs() / (0.12 * scale + now + before)).mean(1, True)
        trust = (
            self.retention.float() - self.change_slope.float().clamp_min(0) * contrast
        ).sigmoid()
        retention = F.interpolate(
            trust, scale_factor=8, mode="bilinear", align_corners=False
        )[..., :h, :w]
        keep = valid * age / (1 + age) * retention
        accumulated = (rgb + keep * (old - rgb)).clamp_min(0)
        prior, smooth_alb = self.spatial_estimate(
            accumulated, alb, normal, scale, broad
        )
        log_prior = torch.log1p(prior / scale)
        change = (torch.log1p(past / scale) - log_prior).abs().mean(1, True)
        features = torch.cat(
            (
                torch.log1p(accumulated / scale),
                log_prior,
                alb,
                normal,
                z * 0.1,
                rough,
                valid,
                change,
            ),
            1,
        ).to(self.detail[0].weight.dtype)
        hidden = self.detail[1](self.detail[0](features))
        hidden = self.detail[3](self.detail[2](hidden))
        coarse_head = self.detail[5](self.detail[4](hidden))[..., :h, :w].float()
        coarse_local = F.pixel_shuffle(self.local_mix(hidden), 2)[..., :h, :w].float()
        # Same-pixel logits see both sides of each native edge, independent of
        # which phase of the strided branches produced this pixel.
        head = torch.cat((coarse_head, coarse_local), 1) + self.native(features).float()
        gain, material, identity, reuse, local = head.split((3, 1, 1, 1, 1), 1)
        spatial = prior
        if self.spatial_stride != 1:
            modulation = (alb + 0.12) / (smooth_alb + 0.12)
            spatial = prior * (1 + material.sigmoid() * (modulation - 1))
        spatial = spatial * gain.clamp(-4, 4).exp()
        native_accum = accumulated
        if self.detail_only:
            # The prior sees all incident energy. Bound only direct sample
            # contributions to fine detail using the prior and valid history.
            limit = scale + 4 * prior.mean(1, True) + 2 * valid * past.mean(1, True)
            rgb = rgb * (limit / rgb.mean(1, True).clamp_min(1e-12)).clamp_max(1)
            native_accum = accumulated * (
                limit / accumulated.mean(1, True).clamp_min(1e-12)
            ).clamp_max(1)
            guide = 1 + material.sigmoid() * (alb - 0.8)
            near = F.avg_pool2d(rgb / guide, 3, 1, 1, count_include_pad=False) * guide
        else:
            near = F.avg_pool2d(rgb, 3, 1, 1, count_include_pad=False)
        spatial = torch.lerp(spatial, near, local.sigmoid())
        spatial = torch.lerp(spatial, native_accum, (identity - 2.8).sigmoid())
        spatial = spatial * has_light
        blend = valid * (reuse + 0.3).sigmoid() * retention
        out = torch.lerp(spatial, past, blend).clamp_min(0)
        return out, torch.cat(
            (accumulated, out, normal, z, (1 + valid * age).clamp_max(32)), 1
        )
