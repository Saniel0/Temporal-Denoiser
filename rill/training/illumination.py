"""Training-only illumination supervision, independent of the evaluation sequences."""

import torch
import torch.nn.functional as F

from temporal_denoiser.model.temporal_filter import frame_scale, reprojection


def delayed_gain(stops, slow=False):
    """Causal rise and decay. The first target matches its own exposure."""
    num = stops.shape[1]
    t = torch.arange(num, device=stops.device)
    lag = t[:, None] - t[None, :]
    energy = stops.mean(2, keepdim=True)

    def smooth(x, alpha):
        kernel = alpha * (1 - alpha) ** lag.clamp_min(0) * (lag >= 0)
        return x[:, :1] + torch.einsum("tu,buc->btc", kernel, x - x[:, :1])

    if slow:
        return smooth(energy, 0.082) + smooth(stops - energy, 0.032)
    return smooth(energy, 0.19) + smooth(stops - energy, 0.077)


def pulse(inputs, target, slow=False, instant_target=False):
    """Change only the incident color. Never blend scene targets over time."""
    b, n, _, h, w = target.shape

    def draw(channels=1):
        return torch.rand(b, 1, channels, device=target.device)

    phase = torch.arange(n, device=target.device)[None, :, None]
    start = (draw() * n * 0.4 + n * 0.18).floor()
    length = 1 + (draw() * n * 0.78).floor()
    box = ((phase >= start) & (phase < start + length)).float()
    wave = torch.sin((phase - start) * (0.28 + draw() * 1.7)) * (phase >= start)
    amplitude = (draw(3) - 0.5) * 2.3 + (draw() - 0.5) * 1.8
    stops = torch.where(draw() < 0.64, box, wave) * amplitude * (draw() < 0.82)
    lagged = stops if instant_target else delayed_gain(stops, slow)
    x = torch.linspace(-1, 1, w, device=target.device)[None, None, None, None, :]
    y = torch.linspace(-1, 1, h, device=target.device)[None, None, None, :, None]

    def scalar():
        return draw()[..., None, None]

    field = (scalar() - 0.5) * x + (scalar() - 0.5) * y + scalar() * 0.55
    mask = torch.where(scalar() < 0.7, torch.sigmoid(field * 9), torch.ones_like(field))
    instant = torch.exp2(stops[..., None, None] * mask)
    inputs[:, :, :3].mul_(instant.repeat(2, 1, 1, 1, 1))
    return inputs, target * torch.exp2(lagged[..., None, None] * mask)


def track_stability(pred, ref, flow):
    """Direct log RGB movement on quiet tracks. Only for supervision.

    Compose backward coordinates by doubling the interval. Always sample
    the original outputs once so a long track is not repeatedly blurred.
    """
    b, t = ref.shape[:2]
    if t < 6:
        raise ValueError("Stability requires at least six frames")
    signals = torch.cat((ref, pred.flatten(0, 1)), 0)
    xy, valid = reprojection(flow[:, 1:].flatten(0, 1))
    field = torch.cat((xy.movedim(-1, 1), valid.float()), 1)
    step = 1
    costs = []
    while True:
        field = field.view(b, t - step, 3, *ref.shape[-2:])
        if step in (1, 4, 16):
            # Start after a short warm-up, even on the 16-frame validation clips.
            start = min(3, t - step - 1)
            current = signals[:, start + step :].flatten(0, 1)
            older = signals[:, start : t - step].flatten(0, 1)
            grid = field[:, start:].flatten(0, 1)
            past = F.grid_sample(
                older,
                grid[:, :2].movedim(1, -1).repeat(3, 1, 1, 1),
                align_corners=False,
            )
            target, a, c = (current - past).chunk(3)
            # Clean reference variation is only a confidence mask. A changing
            # color is not a request to follow every reference fluctuation.
            delta = target.abs().mean(1, keepdim=True)
            mask = (grid[:, 2:] > 0.999).float() / (1 + (delta / 0.045).square())
            motion = (a.abs() + c.abs()).mean(1, keepdim=True) * 0.5
            costs.append((mask * motion).sum() / mask.sum().clamp_min(1))
        if 2 * step >= t or step >= 16:
            break
        recent = field[:, step:].flatten(0, 1)
        old = F.grid_sample(
            field[:, :-step].flatten(0, 1),
            recent[:, :2].movedim(1, -1),
            align_corners=False,
        )
        field = torch.cat((old[:, :2], old[:, 2:] * recent[:, 2:]), 1)
        step *= 2
    return sum(c * w for c, w in zip(costs, (1.0, 0.50, 0.25)))


def chroma_stability(output, target, flow):
    """Charge changes in color error along tracks where the target is stable."""
    b, t = target.shape[:2]
    scale = frame_scale(target[:, 0]).clamp_min(1.0e-6)

    def pool(x):
        return F.avg_pool2d(x.flatten(0, 1), 4, 4).unflatten(0, (-1, t))

    def chroma(x):
        a = torch.log(pool(x) + 0.035 * scale.repeat(x.shape[0] // b, 1, 1, 1)[:, None])
        return a - a.mean(2, keepdim=True)

    ref = chroma(target)
    error = chroma(output) - ref.repeat(2, 1, 1, 1, 1)
    tracks = torch.cat((ref, error))
    grid, inside = reprojection(pool(flow)[:, 1:].flatten(0, 1) * 0.25)
    prev = F.grid_sample(
        tracks[:, :-1].flatten(0, 1), grid.repeat(3, 1, 1, 1), align_corners=False
    )
    dr, a, beta = (tracks[:, 1:].flatten(0, 1) - prev).chunk(3)
    weight = inside / (1 + 12 * dr.abs())
    return ((a.abs() + beta.abs()) * weight).sum() * 0.5 / weight.sum().clamp_min(1.0)
