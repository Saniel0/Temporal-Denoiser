"""Causal multiscale reconstruction of averaged HDR path-tracer frames."""

import torch
import torch.nn.functional as F
from torch import nn


def frame_scale(rgb):
    lum = 0.2126 * rgb[:, :1] + 0.7152 * rgb[:, 1:2] + 0.0722 * rgb[:, 2:3]
    mean = lum.mean((2, 3), keepdim=True).clamp_min(1e-8)
    return mean * torch.exp(torch.log(lum / mean + 0.05).mean((2, 3), keepdim=True))


def reprojection(flow):
    h, w = flow.shape[-2:]
    y = (
        torch.arange(h, device=flow.device, dtype=flow.dtype)[None, :, None]
        + 0.5
        + flow[:, 1]
    )
    x = (
        torch.arange(w, device=flow.device, dtype=flow.dtype)[None, None, :]
        + 0.5
        + flow[:, 0]
    )
    valid = (x >= 0.5) & (x <= w - 0.5) & (y >= 0.5) & (y <= h - 0.5)
    return torch.stack((2 * x / w - 1, 2 * y / h - 1), -1), valid[:, None]


def warp(state, grid):
    return F.grid_sample(state, grid, padding_mode="border", align_corners=False)


def block(i, o, stride=1):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, stride, 1),
        nn.LeakyReLU(0.1),
        nn.Conv2d(o, o, 3, padding=1),
        nn.LeakyReLU(0.1),
    )


def up(x, like):
    return F.interpolate(x, size=like.shape[-2:], mode="bilinear", align_corners=False)


def local_filter(rgb, logits):
    # Replicating boundaries preserves flat fields at the image edge.
    h, w = rgb.shape[-2:]
    taps = F.unfold(F.pad(rgb, (1, 1, 1, 1), mode="replicate"), 3)
    taps = taps.reshape(rgb.shape[0], 3, 9, h, w)
    return (taps * logits.float().softmax(1)[:, None]).sum(2)


class TemporalFilter(nn.Module):
    """frame [B,13,H,W], state [B,11,H,W]. Clear state at a camera cut."""

    def __init__(self, with_prior=False):
        super().__init__()
        self.stem = block(21, 24)
        self.down1 = block(24, 40, 2)
        self.down2 = block(40, 64, 2)
        self.down3 = block(64, 96, 2)
        self.up2 = block(160, 64)
        self.up1 = block(104, 40)
        self.up0 = block(64, 32)
        self.fine = nn.Conv2d(32, 17, 1)
        self.mid = nn.Conv2d(40, 10, 1)
        self.low = nn.Conv2d(64, 10, 1)
        self.coarse = nn.Conv2d(96, 9, 1)
        for head in (self.fine, self.mid, self.low, self.coarse):
            nn.init.normal_(head.weight, std=0.01)
            nn.init.zeros_(head.bias)

        self.prior = None
        if with_prior:
            from .spatial_prior import SpatialPrior

            self.prior = SpatialPrior()
            self.offset = nn.Conv2d(32, 2, 3, padding=1)
            nn.init.zeros_(self.offset.weight)
            nn.init.zeros_(self.offset.bias)
            self.fusion = nn.Sequential(
                nn.Conv2d(38, 24, 3, padding=1), nn.LeakyReLU(0.1), nn.Conv2d(24, 3, 1)
            )
            nn.init.zeros_(self.fusion[-1].weight)
            with torch.no_grad():
                self.fusion[-1].bias.copy_(torch.tensor([2.0, 0.0, 0.0]))

    @staticmethod
    def initial_state(frame):
        return torch.zeros_like(frame[:, :11])

    def forward(self, frame, state):
        out, next_state, _, _, _ = self.reconstruct(frame, state)
        return out, next_state

    def reconstruct(self, frame, state):
        rgb, alb, normal, depth, rough, flow = frame.split([3, 3, 3, 1, 1, 2], dim=1)
        scale = frame_scale(rgb)
        z = torch.log1p(depth.clamp(0, 10000))
        grid, inside = reprojection(flow)
        old_raw, old_out, old_normal, old_z, age = warp(state, grid).split(
            [3, 3, 3, 1, 1], 1
        )
        # A soft check tolerates camera motion along the view axis. Zero normals represent sky.
        geom = (
            -(old_z - z).abs() * 6
            - (old_normal - normal).square().sum(1, keepdim=True) * 2
        ).exp()
        valid = geom * inside * age.clamp(0, 1)
        safe_alb = torch.where(alb > 0.02, alb.clamp_min(0.08), torch.ones_like(alb))
        raw = rgb / scale
        feat = torch.cat(
            [
                torch.log1p(raw),
                torch.log1p(raw / safe_alb),
                alb,
                normal,
                z * 0.1,
                rough,
                torch.log1p(old_raw / scale),
                torch.log1p(old_out / scale),
                valid,
            ],
            1,
        )
        a = self.stem(feat.contiguous(memory_format=torch.channels_last))
        b = self.down1(a)
        c = self.down2(b)
        d = self.down3(c)
        c = self.up2(torch.cat((c, up(d, c)), 1))
        b = self.up1(torch.cat((b, up(c, b)), 1))
        a = self.up0(torch.cat((a, up(b, a)), 1))
        fine = self.fine(a).float()
        if self.prior is not None:
            # Predict a local correction to the primary-hit motion from current appearance
            # and the first warped history. Geometry still bounds history near disocclusions.
            correction = 6 * self.offset(a).float().tanh()
            grid, inside = reprojection(flow + correction)
            old_raw, old_out, old_normal, old_z, age = warp(state, grid).split(
                [3, 3, 3, 1, 1], 1
            )
            geom = (
                -(old_z - z).abs() * 6
                - (old_normal - normal).square().sum(1, keepdim=True) * 2
            ).exp()
            valid = geom * inside * age.clamp(0, 1)
        g = fine[:, 10:11]
        keep = valid * torch.sigmoid(g + 2.2) * (age / (age + 1))
        accumulated = rgb + keep * (old_raw - rgb)
        # Learn when albedo is informative, including partial glossy/diffuse mixtures.
        modulation = torch.exp(torch.sigmoid(fine[:, 11:12] + 1) * safe_alb.log())
        radiance = (accumulated / scale / modulation).clamp_min(0)
        levels = [radiance]
        for _ in range(3):
            levels.append(
                F.avg_pool2d(
                    levels[-1], 2, stride=2, ceil_mode=True, count_include_pad=False
                )
            )
        coarse = local_filter(levels[3], self.coarse(d))
        for value, head in (
            (levels[2], self.low(c)),
            (levels[1], self.mid(b)),
            (radiance, fine),
        ):
            filtered = local_filter(value, head[:, :9])
            coarse = torch.lerp(
                filtered, up(coarse, value), head[:, 9:10].float().sigmoid()
            )
        spatial = coarse * modulation * torch.exp(1.5 * fine[:, 12:15].tanh()) * scale
        # A narrow identity path preserves sharp, already converged parts of a frame.
        spatial = torch.lerp(spatial, accumulated, torch.sigmoid(fine[:, 15:16] - 4))
        reuse_logit = fine[:, 16:17] + 0.5
        if self.prior is not None:
            prior = self.prior(accumulated.clamp_min(0), alb, normal, scale)
            prior = prior * (rgb.amax((1, 2, 3), keepdim=True) > 0)
            lp = torch.log1p(prior / scale)
            evidence = torch.cat(
                [
                    a.float(),
                    lp - torch.log1p(spatial / scale),
                    lp - torch.log1p(old_out / scale),
                ],
                1,
            )
            routing = self.fusion(evidence).float()
            prior = prior * torch.exp(0.3 * routing[:, 2:3].tanh())
            spatial = torch.lerp(spatial, prior, routing[:, :1].sigmoid())
            reuse_logit = reuse_logit + routing[:, 1:2]
        reuse = valid * torch.sigmoid(reuse_logit)
        out = torch.lerp(spatial, old_out, reuse).clamp_min(0)
        next_age = (1 + valid * age).clamp_max(32)
        return (
            out,
            torch.cat([accumulated, out, normal, z, next_age], 1),
            grid,
            valid,
            scale,
        )


def model_from_checkpoint(checkpoint):
    if checkpoint.get("architecture") == "fast_temporal_v1":
        from .fast_temporal import FastTemporalFilter

        model = FastTemporalFilter(
            checkpoint.get("spatial_stride", 4),
            checkpoint.get("local_detail", False),
            checkpoint.get("narrow_prior", False),
        )
        model.load_state_dict(checkpoint["model"])
        return model
    model = TemporalFilter(with_prior=checkpoint.get("with_prior", False))
    if checkpoint.get("paired_correction", False):
        from .paired_correction import PairedTemporalFilter

        model = PairedTemporalFilter(model)
    model.load_state_dict(checkpoint["model"])
    return model
