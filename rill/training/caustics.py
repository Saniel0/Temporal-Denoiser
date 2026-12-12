"""Training-only augmentation for narrow reflected light with independent motion."""

import math

import torch


def caustic(colors, reference, scale):
    """Superimpose a curved highlight with paired unbiased noisy observations.

    All input tensors use B,T,H,W,C. Scale is a B,1,1,1,1 radiance unit.
    No motion, material or geometric guide changes with this light.
    """
    b, t, h, w, _ = reference.shape
    device = reference.device

    def uniform(lo, hi, channels=1):
        return torch.empty(b, 1, 1, 1, channels, device=device).uniform_(lo, hi)

    x = torch.arange(w, device=device).view(1, 1, 1, w, 1) - (w - 1) / 2
    y = torch.arange(h, device=device).view(1, 1, h, 1, 1) - (h - 1) / 2
    frame = torch.arange(t, device=device).view(1, t, 1, 1, 1)
    angle = uniform(0, math.pi)
    u = x * angle.cos() + y * angle.sin()
    v = y * angle.cos() - x * angle.sin()
    speed = uniform(-2.8, 2.8) * (uniform(0, 1) > 0.25)
    bend = uniform(0, 6) * torch.sin(v * uniform(0.03, 0.18) + uniform(0, 2 * math.pi))
    center = uniform(-0.25, 0.25) * min(h, w) + (frame - t / 2) * speed + bend
    distance = (u - center) / uniform(0.42, 1.35)
    envelope = (1 - ((v - uniform(-12, 12)) / uniform(10, 55)).square()).relu()
    start = uniform(-t, 0.55 * t).floor()
    end = uniform(0.62 * t, 1.7 * t).ceil()
    strength = torch.exp2(uniform(-1.5, 2.2)) * torch.exp2(uniform(-0.8, 0.8, 3))
    light = (
        torch.exp(-0.5 * distance.square())
        * envelope
        * ((frame >= start) & (frame < end))
    )
    light = light * (strength * scale)
    chance = uniform(0.38, 1.0)
    chance = torch.where(uniform(0, 1) < 0.35, 1.0, chance)
    obs = []
    for ray in colors:
        hit = torch.rand(b, t, h, w, 1, device=device) < chance
        obs.append(ray + light * (hit / chance))
    return obs, reference + light
