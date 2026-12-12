"""Motion-reprojected feature memory and a phase-specific native lighting decoder."""

import torch
import torch.nn.functional as F
from torch import nn

from temporal_denoiser.model.temporal_filter import frame_scale, reprojection, warp
from temporal_denoiser.runs.hybrid2ms01.model import HybridFilter, luma

CONFIGS = {
    "memory3": (3, False),
    "phase4_memory": (4, True),
    "phase3_memory": (3, True),
    "phase4_compact": (4, True),
    "phase4_band": (4, True),
    "phase4_fast": (4, True),
    "phase4_joint": (4, True),
    "phase4_joint_smooth": (4, True),
    "native_spatial": (4, False),
    "native_history": (4, False),
    "native_luma": (4, False),
}


class TemporalMemory(HybridFilter):
    def __init__(self, setup):
        super().__init__("gain_smooth")
        self.setup = setup
        self.tile, self.phase_decode = CONFIGS[setup]
        self.joint = setup in ("phase4_joint", "phase4_joint_smooth")
        self.direct = self.joint or setup == "phase4_fast"
        self.smooth_base = setup == "phase4_joint_smooth"
        self.band_history = setup == "phase4_band"
        self.compact = self.direct or setup in ("phase4_compact", "phase4_band")
        if self.band_history:
            self.band_strength = nn.Parameter(torch.tensor(0.75))
        self.native_filter = setup in (
            "native_spatial",
            "native_history",
            "native_luma",
        )
        self.native_history = setup in ("native_history", "native_luma")
        self.native_rgb = setup == "native_history"
        self.signal_channels = 3 if self.native_rgb else 1
        if self.native_filter:
            # One feature vector and one RGB correction per output pixel. Stride stays one.
            self.pixel_filter = nn.Sequential(
                nn.Conv2d(8 if self.native_rgb else 4, 8, 3, padding=1),
                nn.LeakyReLU(0.1),
                nn.Conv2d(8, 3 + int(self.native_history) + int(self.native_rgb), 1),
            )
            with torch.no_grad():
                self.pixel_filter[-1].weight.mul_(0.1)
                self.pixel_filter[-1].bias.zero_()
        # Six warped features and two measured temporal statistics give 24 inputs.
        self.stem = nn.Conv2d(24 + (8 if self.phase_decode else 0), 24, 3, padding=1)
        if self.phase_decode:
            self.encoder = nn.Conv2d(
                4 if self.joint else (3 if self.compact else 8),
                8,
                self.tile,
                stride=self.tile,
            )
        # 14 base filter coefficients, three latent writes, feedback gate, subpixel gains.
        phases = self.tile**2 if self.phase_decode else 0
        self.head = nn.Conv2d(24, 18 + phases, 1)

    def empty_state(self, frame):
        b, _, h, w = frame.shape
        s = self.tile
        return frame.new_zeros(
            b,
            16
            + 3 * int(self.band_history)
            + ((self.signal_channels + 1) * s * s if self.native_history else 0),
            (h + s - 1) // s,
            (w + s - 1) // s,
        )

    def forward(self, color, albedo, normal, depth, roughness, flow, history):
        height, width = color.shape[-2:]
        s = self.tile
        if height % s or width % s:
            pad = (0, (-width) % s, 0, (-height) % s)
            color, albedo, normal, depth, roughness, flow = [
                F.pad(x, pad, mode="replicate")
                for x in (color, albedo, normal, depth, roughness, flow)
            ]
        rgb, alb, n = self.pool(color), self.pool(albedo), self.pool(normal)
        pixel_z = depth.clamp(0, 10000).log1p()
        z = self.pool(pixel_z)
        scale = frame_scale(rgb).clamp_min(1e-8)
        grid, inside = reprojection(flow[:, :, s // 2 :: s, s // 2 :: s] / s)
        prior = warp(history if self.band_history else history[:, :16], grid)
        old, fast, age, dev, old_n, old_z, old_gain, latent = prior[:, :16].split(
            (3, 1, 1, 1, 3, 1, 3, 3), 1
        )
        trust = (
            inside
            * (-8 * (z - old_z).abs() - 3 * (n - old_n).square().sum(1, True)).exp()
        )
        support = trust * (age / (1 + age))
        y = luma(rgb)
        fast = torch.lerp(y, fast, support.clamp_max(0.5))
        signed = (fast - luma(old)) / (0.10 * scale + dev + 0.02 * y)
        lag = signed.abs().clamp_max(8)
        dev = torch.lerp((y - fast).abs(), dev, support)
        features = [
            (rgb / scale).log1p(),
            (old * trust / scale).log1p(),
            alb,
            n,
            z * 0.1,
            self.pool(roughness),
            lag * 0.25,
            support,
            old_gain * support,
            latent * support,
            signed.clamp(-4, 4) * 0.25,
            (dev / scale).log1p(),
        ]
        dtype = self.stem.weight.dtype
        if self.phase_decode:
            native = normal if self.direct else (color / scale).clamp_max(48)
            if self.joint:
                native = torch.cat(((luma(color) / scale).clamp_max(48), normal), 1)
            elif not self.compact:
                native = torch.cat((native, normal, pixel_z * 0.1, roughness), 1)
            features.append(self.encoder(native.to(dtype)))
        x = F.leaky_relu(self.stem(torch.cat(features, 1).to(dtype)), 0.1)
        x = x + F.interpolate(
            self.context(x), size=x.shape[-2:], mode="bilinear", align_corners=False
        )
        head = self.head(F.leaky_relu(self.mix(x), 0.1)).float()
        keep = support * (2.5 + head[:, :1] - lag).sigmoid()
        slow = torch.lerp(rgb, old, keep)
        weights = head[:, 1:10].softmax(1)
        h, w = slow.shape[-2:]
        samples = F.pad(slow, (1, 1, 1, 1), mode="replicate")
        filtered = sum(
            samples[:, :, j : j + h, i : i + w] * weights[:, 3 * j + i : 3 * j + i + 1]
            for j in range(3)
            for i in range(3)
        )
        gain = torch.lerp(
            1.8 * head[:, 10:13].tanh(), old_gain, 0.55 * support / (1 + lag.square())
        )
        black = 0.03 * scale
        corrected = ((filtered + black) * gain.exp() - black).clamp_min(0)
        slope = corrected * head[:, 13:14].sigmoid() / (0.18 + alb)
        if self.band_history:
            # Accumulate only the smooth lighting component. The native slopes,
            # phase gains and complementary spatial detail retain their current-frame values.
            near = F.avg_pool2d(corrected, 3, 1, 1, count_include_pad=False)
            low = torch.lerp(near, corrected, 0.5)
            previous = prior[:, 16:19]
            local_contrast = (luma(corrected) - luma(near)).abs() / (
                0.12 * scale + luma(near)
            )
            delta = (luma(low) - luma(previous)) / (
                0.12 * scale + luma(low) + luma(previous)
            )
            weight = (
                self.band_strength.float().clamp(0, 0.98)
                * support
                / (1 + 6 * delta.square() + 8 * local_contrast.square())
            )
            band = torch.lerp(low, previous, weight)
            corrected = corrected + (band - low).clamp(
                min=-0.65 * corrected, max=0.65 * (corrected + black)
            )
        if self.direct:
            # Synthesize all offsets before the native affine albedo correction.
            phase = (1.6 * head[:, 18:].tanh()).exp()[:, None]
            if self.smooth_base:
                # The trained per-position modulation stays intact while the unit-gain
                # base interpolates across cells. This isolates the source of visible seams.
                fields = torch.cat((corrected - slope * alb, slope), 1)
                base = F.interpolate(
                    fields, scale_factor=s, mode="bilinear", align_corners=False
                )
                residual = F.pixel_shuffle(
                    (corrected[:, :, None] * (phase - 1)).flatten(1, 2), s
                )
                output = base[:, :3] + base[:, 3:6] * albedo + residual
            else:
                intercept = corrected[:, :, None] * phase - (slope * alb)[:, :, None]
                output = (
                    F.pixel_shuffle(intercept.flatten(1, 2), s)
                    + F.interpolate(slope, scale_factor=s, mode="nearest") * albedo
                )
        else:
            fields = torch.cat((corrected - slope * alb, slope), 1)
            native = F.interpolate(
                fields, scale_factor=s, mode="bilinear", align_corners=False
            )
            output = native[:, :3] + native[:, 3:6] * albedo
            if self.phase_decode:
                phase = F.pixel_shuffle((1.6 * head[:, 18:].tanh()).exp(), s)
                output = output * phase
        clean = torch.lerp(slow, filtered, keep * head[:, 17:18].sigmoid())
        latent = torch.lerp(head[:, 14:17].tanh(), latent, keep)
        state = torch.cat(
            (clean, fast, (1 + age * trust).clamp_max(24), dev, n, z, gain, latent), 1
        )
        if self.band_history:
            state = torch.cat((state, band), 1)
        if self.native_filter:
            signal = color if self.native_rgb else luma(color)
            if self.native_history:
                # Restore every HDR sample and depth value at its original pixel.
                # Packing into channels changes storage layout without spatial pooling.
                full_grid, valid = reprojection(flow)
                previous, previous_z = warp(
                    F.pixel_shuffle(history[:, 16:], s), full_grid
                ).split((self.signal_channels, 1), dim=1)
                geometry = valid * (-8 * (previous_z - pixel_z).abs()).exp()
                retention = geometry * F.interpolate(
                    keep, scale_factor=s, mode="nearest"
                )
                signal = torch.lerp(signal, previous, retention)
            pixel_features = [(signal / scale).log1p(), normal]
            if self.native_rgb:
                pixel_features += [pixel_z * 0.1, roughness]
            native_head = self.pixel_filter(
                torch.cat(pixel_features, 1).to(dtype)
            ).float()
            factor = (1.6 * native_head[:, :3].tanh()).exp()
            output = ((output.clamp_min(0) + black) * factor - black).clamp_min(0)
            if self.native_rgb:
                # An explicit measured RGB route also recovers chromatic subpixel edges.
                detail = (signal - output).clamp(
                    min=-output, max=3 * output + 4 * black
                )
                output = output + (native_head[:, 4:5] - 2).sigmoid() * detail
            if self.native_history:
                clean = torch.lerp(
                    signal,
                    output if self.native_rgb else luma(output),
                    retention * native_head[:, 3:4].sigmoid(),
                )
                planes = F.pixel_unshuffle(torch.cat((clean, pixel_z), 1), s)
                state = torch.cat((state, planes), 1)
        return output[:, :, :height, :width].clamp_min(0), state


@torch.no_grad()
def warm_start(setup, parent):
    m = TemporalMemory(setup)
    weights = m.state_dict()
    for key, value in parent.state_dict().items():
        if key == "stem.weight":
            weights[key].mul_(0.16)
            weights[key][:, :16].copy_(value)
        elif key in ("head.weight", "head.bias"):
            weights[key].mul_(0.05)
            weights[key][:14].copy_(value)
            if key == "head.bias":
                weights[key][17] = -2
        else:
            weights[key].copy_(value)
    m.load_state_dict(weights)
    return m
