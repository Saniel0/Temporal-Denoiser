"""Reprojected tile radiance with learned history retention and spatial filtering."""

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from temporal_denoiser.model.temporal_filter import frame_scale, reprojection, warp

# Tile side, hidden width, width on the coarser grid, native radiance encoder.
SETUPS = {
    "kernel16": (4, 16, 0, False),
    "context32": (4, 16, 32, False),
    "phase24": (4, 16, 24, True),
    "context48": (4, 24, 48, False),
    "tile3": (3, 16, 32, False),
    "tile3wide": (3, 24, 48, False),
    "reflection_detail": (3, 24, 48, False),
    "quiet_reuse": (3, 24, 48, False),
    "quiet_feedback": (3, 24, 48, False),
    "gain_smooth": (3, 24, 48, False),
    "wide_noise": (3, 24, 48, False),
    "tile2": (2, 8, 24, False),
    "tile3phase": (3, 16, 32, True),
    "guided4": (4, 16, 32, False),
    "guided3": (3, 16, 32, False),
    "two_rate": (2, 16, 32, False),
}


def luma(x):
    return x[:, :1] * 0.2126 + x[:, 1:2] * 0.7152 + x[:, 2:3] * 0.0722


class HybridFilter(nn.Module):
    """Streaming six-pass filter. The state carries linear radiance in the scene's units."""

    def __init__(self, setup):
        super().__init__()
        self.setup = setup
        self.edge_boost = setup.endswith("_boost")
        setup = setup.removesuffix("_boost")
        self.tile, width, context, self.phase = SETUPS[setup]
        self.two_rate = setup == "two_rate"
        self.regression = setup in ("guided4", "guided3")
        self.native_detail = setup == "reflection_detail"
        self.quiet_reuse = setup in ("quiet_reuse", "quiet_feedback")
        self.feedback = setup == "quiet_feedback"
        self.gain_memory = setup == "gain_smooth"
        self.wide_noise = setup == "wide_noise"
        self.stem = nn.Conv2d(16 + (8 if self.phase else 0), width, 3, padding=1)
        if self.phase:
            self.samples = nn.Conv2d(3, 8, self.tile, stride=self.tile)
        self.context = None
        if context:
            self.context = nn.Sequential(
                nn.Conv2d(width, context, 3, stride=2, padding=1),
                nn.LeakyReLU(0.1),
                nn.Conv2d(context, context, 3, padding=1),
                nn.LeakyReLU(0.1),
                nn.Conv2d(context, width, 1),
            )
        self.mix = nn.Conv2d(width, width, 3, padding=1)
        # Reuse gate, nine spatial weights, three RGB gains, albedo response.
        self.head = nn.Conv2d(
            width,
            14
            + int(self.regression)
            + int(self.native_detail)
            + int(self.wide_noise)
            + (self.tile**2 if self.phase or self.two_rate else 0),
            1,
        )
        nn.init.normal_(self.head.weight, std=0.005)
        nn.init.zeros_(self.head.bias)
        with torch.no_grad():
            self.head.bias[5] = 2.0

    def empty_state(self, frame):
        b, _, h, w = frame.shape
        s = self.tile
        return frame.new_zeros(
            b,
            13 if self.regression or self.gain_memory else 10,
            (h + s - 1) // s,
            (w + s - 1) // s,
        )

    def pool(self, x):
        return F.avg_pool2d(x, self.tile, self.tile)

    def forward(self, color, albedo, normal, depth, roughness, flow, history):
        height, width = color.shape[-2:]
        inputs = (color, albedo, normal, depth, roughness, flow)
        s = self.tile
        if height % s or width % s:
            pad = (0, (-width) % s, 0, (-height) % s)
            color, albedo, normal, depth, roughness, flow = [
                F.pad(x, pad, mode="replicate") for x in inputs
            ]
        rgb, alb, n = self.pool(color), self.pool(albedo), self.pool(normal)
        scale = frame_scale(rgb).clamp_min(1e-8)
        pixel_z = depth.clamp(0, 10000).log1p()
        z = self.pool(pixel_z)
        low_flow = flow[:, :, s // 2 :: s, s // 2 :: s] / s
        grid, inside = reprojection(low_flow)
        previous = warp(history, grid)
        old, fast, age, dev, old_n, old_z = previous[:, :10].split(
            (3, 1, 1, 1, 3, 1), 1
        )
        trust = (
            inside
            * (-8 * (z - old_z).abs() - 3 * (n - old_n).square().sum(1, True)).exp()
        )
        support = trust * (age / (1 + age))
        y = luma(rgb)
        fast = torch.lerp(y, fast, support.clamp_max(0.5))
        lag = ((fast - luma(old)).abs() / (0.10 * scale + dev + 0.02 * y)).clamp_max(8)
        dev = torch.lerp((y - fast).abs(), dev, support)
        features = [
            (rgb / scale).log1p(),
            (old / scale).log1p(),
            alb,
            n,
            z * 0.1,
            self.pool(roughness),
            lag * 0.25,
            support,
        ]
        dtype = self.stem.weight.dtype
        if self.phase:
            detail = self.samples((color / scale).log1p().to(dtype))
            features.append(detail)
        packed = torch.cat(features, 1).to(dtype)
        if self.two_rate:
            packed = F.avg_pool2d(packed, 2, 2, ceil_mode=True, count_include_pad=False)
        stem = F.leaky_relu(self.stem(packed), 0.1)
        if self.context is not None:
            coarse = self.context(stem)
            stem = stem + F.interpolate(
                coarse, size=stem.shape[-2:], mode="bilinear", align_corners=False
            )
        head = self.head(F.leaky_relu(self.mix(stem), 0.1)).float()
        gate = head[:, :1]
        if self.two_rate:
            gate = F.interpolate(
                gate, size=z.shape[-2:], mode="bilinear", align_corners=False
            )
        if self.quiet_reuse:
            gate = gate + 1.5 * support / (1 + lag.square())
        keep = support * (2.5 + gate - lag).sigmoid()
        slow = torch.lerp(rgb, old, keep)
        weights = head[:, 1:10].softmax(1)
        # Nine views on a padded tensor avoid materializing a native-resolution patch matrix.
        source, material = slow, alb
        if self.two_rate:
            source = F.avg_pool2d(slow, 2, 2, ceil_mode=True, count_include_pad=False)
            material = F.avg_pool2d(alb, 2, 2, ceil_mode=True, count_include_pad=False)
        h, w = source.shape[-2:]
        padded = F.pad(source, (1, 1, 1, 1), mode="replicate")
        taps = [
            padded[:, :, j : j + h, i : i + w] * weights[:, 3 * j + i : 3 * j + i + 1]
            for j in range(3)
            for i in range(3)
        ]
        filtered = sum(taps)
        if self.wide_noise:
            coarse_rgb = F.avg_pool2d(
                source, 3, 3, ceil_mode=True, count_include_pad=False
            )
            broad = F.avg_pool2d(coarse_rgb, 3, 1, 1, count_include_pad=False)
            broad = F.interpolate(
                broad, size=(h, w), mode="bilinear", align_corners=False
            )
            filtered = torch.lerp(filtered, broad, head[:, 14:15].sigmoid())
        black = 0.03 * scale
        gain = 1.8 * head[:, 10:13].tanh()
        if self.gain_memory:
            gain = torch.lerp(
                gain, previous[:, 10:13], 0.55 * support / (1 + lag.square())
            )
        corrected = ((filtered + black) * gain.exp() - black).clamp_min(0)
        if self.edge_boost:
            mean = F.avg_pool2d(corrected, 3, 1, 1, count_include_pad=False)
            cap = 0.22 * corrected + 0.015 * scale
            corrected = (
                corrected
                + 0.38 * support / (1 + lag) * (corrected - mean).clamp(-cap, cap)
            ).clamp_min(0)
        # Affine reconstruction preserves individual native albedo pixels.
        slope = corrected * head[:, 13:14].sigmoid() / (0.18 + material)
        intercept = corrected - slope * material
        fields = [intercept, slope]
        if self.native_detail:
            fields.append(0.6 * head[:, 14:15].tanh())
        state_fields = [slow, fast, (1 + age * trust).clamp_max(24), dev, n, z]
        if self.gain_memory:
            state_fields.append(gain)
        if self.feedback:
            # A bounded fraction of the existing spatial estimate can enter next-frame
            # history only when reprojected geometry and radiance both allow retention.
            cap = 0.4 * dev + 0.03 * scale
            state_fields[0] = slow + (0.18 * keep) * (filtered - slow).clamp(-cap, cap)
        if self.regression:
            # Fit RGB versus log depth over neighboring tiles using native cross-moments.
            # The ridge limits amplification on flat surfaces. Warp slopes in radiance units.
            moments = torch.cat(
                (rgb, z, self.pool(pixel_z.square()), self.pool(color * pixel_z)), 1
            )
            mean_rgb, mean_z, mean_z2, cross = F.avg_pool2d(
                moments, 3, 1, 1, count_include_pad=False
            ).split((3, 1, 1, 3), 1)
            variance = (mean_z2 - mean_z.square()).clamp_min(0)
            fit = (cross - mean_rgb * mean_z) / (variance + 0.035)
            bound = 3 * (mean_rgb + 0.05 * scale)
            fit = torch.lerp(fit.clamp(-bound, bound), previous[:, 10:], keep)
            weight = head[:, 14:15].sigmoid()
            fields.extend((fit * weight, z))
            state_fields.append(fit)
        fields = torch.cat(fields, 1)
        if self.two_rate:
            # Accumulate on 2x2 cells. Pay for learned nine-tap filtering on 4x4 cells.
            # Reuse measured half-resolution detail under a learned per-cell shrinkage.
            h2, w2 = slow.shape[-2:]
            bias, response = F.interpolate(
                fields, size=(h2, w2), mode="bilinear", align_corners=False
            ).split(3, 1)
            base = bias + response * alb
            weight = F.pixel_shuffle(head[:, 14:], 2)[:, :, :h2, :w2].sigmoid()
            detail = (slow - base).clamp(-base, 2 * base + 0.1 * scale)
            fields = torch.cat((bias + weight * detail, response), 1)
        native = F.interpolate(
            fields, scale_factor=s, mode="bilinear", align_corners=False
        )
        output = native[:, :3] + native[:, 3:6] * albedo
        if self.native_detail:
            # Recover measured sub-tile contrast. The local radiance bound limits fireflies.
            limit = output.clamp_min(0) + 0.04 * scale
            residual = (color - output).clamp(min=-limit, max=2 * limit)
            output = output + native[:, 6:7] * residual
        if self.regression:
            detail = native[:, 6:9] * (pixel_z - native[:, 9:10])
            output = output + detail.clamp(-0.9 * output, 2 * output + 0.05 * scale)
        if self.phase:
            gain = F.pixel_shuffle(head[:, 14:], s).tanh()
            output = output * (1 + 0.8 * gain)
        state = torch.cat(state_fields, 1)
        return output[:, :, :height, :width].clamp_min(0), state


def make_model(setup):
    if setup in ("compact_point", "compact_blob10"):
        from temporal_denoiser.runs.hybrid2ms01.blob_head import ColorHead

        return ColorHead(setup)

    if setup in ("full_native8", "full_native_atrous8"):
        from temporal_denoiser.runs.hybrid2ms01.full_native import FullNativeFilter

        return FullNativeFilter(setup)

    from temporal_denoiser.runs.hybrid2ms01.temporal_memory import (
        CONFIGS,
        TemporalMemory,
    )

    return TemporalMemory(setup) if setup in CONFIGS else HybridFilter(setup)


def load_model(path, device="cuda", half=False):
    data = torch.load(Path(path), map_location="cpu", weights_only=True)
    model = make_model(data["setup"])
    model.load_state_dict(data["weights"])
    model = model.to(device).eval()
    return model.half() if half else model
