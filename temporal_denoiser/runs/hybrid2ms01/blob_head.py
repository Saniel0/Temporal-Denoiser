"""Matched point and ten-bin distributional RGB heads over the compact hybrid."""

import math

import torch
import torch.nn.functional as F
from torch import nn

from temporal_denoiser.model.temporal_filter import frame_scale
from temporal_denoiser.runs.hybrid2ms01.temporal_memory import TemporalMemory


class ColorHead(nn.Module):
    def __init__(self, setup):
        super().__init__()
        self.setup = setup
        self.tile = 4
        self.base = TemporalMemory("phase4_compact")
        self.base.requires_grad_(False)
        self.blob = setup == "compact_blob10"
        self.pixel = nn.Conv2d(14, 8, 3, padding=1)
        self.out = nn.Conv2d(8, 30 if self.blob else 3, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.register_buffer(
            "centers",
            torch.linspace(-math.log(4), math.log(4), 10).reshape(1, 1, 10, 1, 1),
            persistent=False,
        )

    def empty_state(self, frame):
        return self.base.empty_state(frame)

    def reconstruct(self, frame, anchor, scale):
        color, albedo, normal, depth, roughness, _ = frame
        floor = 0.04 * scale
        features = torch.cat(
            (
                (color / scale).log1p(),
                (anchor / scale).log1p(),
                normal,
                albedo,
                depth.clamp(0, 10000).log1p() * 0.1,
                roughness,
            ),
            1,
        )
        x = F.leaky_relu(self.pixel(features.to(self.pixel.weight.dtype)), 0.1)
        head = self.out(x)
        if self.blob:
            logits = head.unflatten(1, (3, 10))
            gain = (logits.softmax(2) * self.centers.to(logits.dtype)).sum(2).float()
        else:
            logits = None
            gain = math.log(4) * head.float().tanh()
        return ((anchor + floor) * gain.exp() - floor).clamp_min(0), logits

    def forward(self, color, albedo, normal, depth, roughness, flow, history):
        frame = (color, albedo, normal, depth, roughness, flow)
        anchor, state = self.base(*frame, history)
        scale = frame_scale(state[:, :3]).clamp_min(1.0e-8)
        out, _ = self.reconstruct(frame, anchor, scale)
        return out, state

    def categorical_loss(self, logits, anchor, scale, ref):
        floor = 0.04 * scale
        target = (
            ((ref + floor) / (anchor + floor)).log().clamp(-math.log(4), math.log(4))
        )
        spacing = 2 * math.log(4) / 9
        soft = (
            -0.5
            * ((target[:, :, None] - self.centers.float()) / (0.7 * spacing)).square()
        ).softmax(2)
        return -(soft * logits.float().log_softmax(2)).sum(2).mean()
