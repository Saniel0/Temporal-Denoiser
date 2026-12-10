"""Supervise radiance, texture gradients and temporal changes on each unrolled clip."""

import torch

from .temporal_filter import frame_scale, reprojection, warp


def run_clip(model, pack):
    state = model.initial_state(pack[:, 0, :13])
    # A single unit for errors across the clip preserves true frame-to-frame brightness changes.
    unit = frame_scale(pack[:, 0, 13:16]).clamp_min(1e-6)
    errors = []
    spatial = temporal = 0.0
    for t, frame in enumerate(pack.unbind(1)):
        inp, target = frame[:, :13], frame[:, 13:16]
        out, state = model(inp, state)
        pred, ref = out / unit, target / unit
        err = torch.log1p(pred) - torch.log1p(ref)
        rel = (pred - ref).abs() / (0.12 + pred.detach() + ref)
        dx = err[..., 1:] - err[..., :-1]
        dy = err[..., 1:, :] - err[..., :-1, :]
        spatial = (
            spatial
            + err.abs().mean()
            + 0.5 * rel.mean()
            + 0.14 * (dx.abs().mean() + dy.abs().mean())
        )
        if t:
            grid, inside = reprojection(inp[:, 11:13])
            mask = (1 - frame[:, 16:17]) * inside
            temporal = (
                temporal + 0.35 * ((err - warp(errors[-1], grid)).abs() * mask).mean()
            )
        if t >= 2:
            temporal = (
                temporal + 0.10 * (err - 2 * errors[-1] + errors[-2]).abs().mean()
            )
        errors.append(err)
    return (spatial + temporal) / pack.shape[1]
