"""Causal denoiser for linear Combined HDR and five renderer guides."""

import torch
import torch.nn.functional as F
from torch import nn

from rill.layers import layer, log_depth, pad_to, read_history, zero_projection
from temporal_denoiser.model.temporal_filter import frame_scale, reprojection


def resize(x, like):
    return F.interpolate(x, size=like.shape[-2:], mode="bilinear", align_corners=False)


class Rill(nn.Module):
    """NCHW, FP32 inputs and state. Only the neural trunk uses reduced precision."""

    def __init__(
        self,
        stride=3,
        width=16,
        native_guides=False,
        feedback=False,
        agreement=False,
        fine=False,
        pixel=False,
        context=False,
    ):
        super().__init__()
        self.config = {"stride": stride, "width": width, "native_guides": native_guides}
        self.feedback = feedback
        self.config["feedback"] = feedback
        self.agreement = agreement
        self.config["agreement"] = agreement
        if agreement:
            if not feedback:
                raise ValueError("The agreement projection requires the lighting state")
            self.confidence = nn.Conv2d(8, 2, 1)
            zero_projection(self.confidence)
        self.native_guides = native_guides
        self.s = stride
        # Overlap the analysis windows. No strided convolution in the HDR carrier.
        self.config["fine"] = self.fine = fine
        self.config["pixel"] = self.pixel = pixel
        self.config["context"] = self.context = context
        if context and not pixel:
            raise ValueError("Decoder context requires the native pixel branch")
        if pixel:
            if not native_guides:
                raise ValueError("The pixel branch needs full-resolution guides")
            self.native_gain = nn.Sequential(
                layer(16 if context else 8, 16), layer(16, 8), nn.Conv2d(8, 1, 1)
            )
            zero_projection(self.native_gain[-1])
        self.detail = nn.Conv2d(
            8 if native_guides else 3, 32 if fine else 8, stride + 2, stride, 1
        )
        if fine:
            self.refine = nn.Sequential(
                nn.Conv2d(24 + width, 32, 1),
                nn.LeakyReLU(0.1),
                nn.Conv2d(32, stride**2, 1),
            )
            zero_projection(self.refine[-1])
        self.inlet = layer(32, width)
        self.mid = nn.Sequential(layer(width, 32, stride=2), layer(32, 32))
        self.wide = nn.Sequential(layer(32, 48, stride=2), layer(48, 48), layer(48, 32))
        self.decode = layer(32, width)
        self.mix = layer(width, width)
        # Reuse, latent gate and writes, support weights, log RGB gain,
        # material slope, direct sample logit and per-pixel brightness residual.
        self.head = nn.Conv2d(width, 14 + stride**2 + int(feedback), 1)
        with torch.no_grad():
            self.head.weight.mul_(0.1)
            self.head.bias.zero_()
            self.head.bias[0] = 2.0
            self.head.bias[6:9] = torch.tensor([-1.5, 0.0, 0.5])
            self.head.bias[13] = -5.0

    def empty_state(self, color):
        b, _, h, w = color.shape
        s = self.s
        channels = 12 + 3 * int(self.feedback) + int(self.agreement)
        return color.new_zeros(b, channels, (h + s - 1) // s, (w + s - 1) // s)

    def forward(self, color, albedo, normal, depth, roughness, motion_vectors, history):
        s = self.s
        h, w = color.shape[-2:]
        if h % s or w % s:
            color, albedo, normal, depth, roughness, motion_vectors = [
                pad_to(a, s)
                for a in (color, albedo, normal, depth, roughness, motion_vectors)
            ]

        def pool(x):
            return F.avg_pool2d(x, s, s)

        rgb, alb, n = pool(color), pool(albedo), pool(normal)
        depth_feature = log_depth(depth)
        z = pool(depth_feature)
        scale = frame_scale(rgb).clamp_min(1e-8)
        flow = pool(motion_vectors) / s
        grid, _ = reprojection(flow)
        # Zero padding makes the carried coverage zero outside the previous frame.
        prev = read_history(history, grid)
        old, old_n, old_z, coverage, memory = prev[:, :12].split((3, 3, 1, 1, 4), 1)
        dtype = self.detail.weight.dtype
        native = torch.log1p(color / scale)
        if self.native_guides:
            native = torch.cat((native, normal, depth_feature * 0.2, roughness), 1)
        native = native.to(dtype)
        detail = self.detail(native)
        current = torch.log1p(rgb / scale)
        past = torch.log1p(old / scale)
        features = torch.cat(
            (
                current,
                past,
                alb,
                n,
                z * 0.2,
                pool(roughness),
                (z - old_z).abs().clamp_max(1),
                (n - old_n).square().sum(1, True),
                coverage,
                memory,
                flow / (1 + flow.abs()),
                (current - past).abs().mean(1, True),
            ),
            1,
        )
        x = self.inlet(torch.cat((features.to(dtype), detail[:, :8]), 1))
        m = self.mid(x)
        ctx = self.decode(m + resize(self.wide(m), m))
        decoded = self.mix(x + resize(ctx, x))
        logits = self.head(decoded).float()
        keep, write, candidate, support, gain, material, direct, residual = logits[
            :, : 14 + s * s
        ].split((1, 1, 4, 3, 3, 1, 1, s * s), 1)
        # Both gates are learned. RGB stays in linear units across exposure changes.
        light_logit = logits[:, -1:]
        if self.agreement:
            diffuse = alb.mean(1, True)
            cues = torch.cat(
                (
                    (current - past).abs(),
                    (past - torch.log1p(prev[:, 12:15] / scale)).abs().mean(1, True),
                    8 * (diffuse - prev[:, 15:]).abs(),
                    8 * (z - old_z).abs().clamp_max(1),
                    (n - old_n).square().sum(1, True),
                    flow.abs().sum(1, True).log1p(),
                ),
                1,
            )
            raw_delta, light_delta = self.confidence(cues.to(dtype)).float().chunk(2, 1)
            keep = keep + raw_delta
            light_logit = light_logit + light_delta
        acc = rgb + keep.sigmoid() * (old - coverage * rgb)
        hidden = torch.lerp(memory, candidate.tanh(), write.sigmoid())
        fields = [acc, n, z, torch.ones_like(z), hidden]
        local = F.avg_pool2d(acc, 3, 1, 1, count_include_pad=False)
        broad = resize(F.avg_pool2d(local, 4, 4, ceil_mode=True), acc)
        a, b, c = support.softmax(1).chunk(3, 1)
        base = a * acc + b * local + c * broad
        # Learned radiance and native albedo coefficients. Zero diffuse is safe.
        level = (
            (base + 0.04 * scale) * (2 * gain.tanh()).exp() - 0.04 * scale
        ).clamp_min(0)
        if self.feedback:
            # Preserve stable lighting without feeding interpolated native edges back.
            reuse = light_logit.sigmoid()
            level = level + reuse * (prev[:, 12:15] - coverage * level)
            fields.append(level)
        if self.agreement:
            fields.append(diffuse)
        state = torch.cat(fields, 1)
        slope = material.sigmoid() * level / (0.12 + alb)
        fields = torch.cat((level - slope * alb, slope, direct.sigmoid()), 1)
        intercept, slope, raw = resize(fields, color).split((3, 3, 1), 1)
        if self.fine:
            # Direct native analysis skip. Preserve intra-cell variation even when
            # the temporal path is predicting strongly smoothed illumination.
            residual = (
                residual + self.refine(torch.cat((decoded, detail[:, 8:]), 1)).float()
            )
        phase = F.pixel_shuffle(residual, s)
        lighting = intercept + albedo * slope
        if self.pixel:
            # Native-pixel log gain bypasses pooling, interpolation and strided analysis.
            if self.context:
                # The head can see both a single ray and the smooth temporal estimate.
                extra = torch.cat(
                    (albedo, torch.log1p(lighting / scale), phase, raw), 1
                )
                native = torch.cat((native, extra.to(dtype)), 1)
            phase = phase + self.native_gain(native).float()
        spatial = lighting * (2 * phase.tanh()).exp()
        output = spatial + raw * (color - spatial)
        return output[:, :, :h, :w].clamp_min(0), state


def load(path, device="cpu", half=False):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data["config"].get("family") == "surf":
        from rill.surf import Surf

        net = Surf(**{k: v for k, v in data["config"].items() if k != "family"})
    else:
        net = Rill(**data["config"])
    net.load_state_dict(data["weights"])
    net.to(device).eval()
    return net.half() if half else net
