"""Paired 1-spp training on the existing long01 sequence split."""

import argparse
import copy
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from rill.datasets.facets import clips
from rill.datasets.flow_repair import repair_copy
from rill.layers import CHANNELS, GUIDES
from rill.model import Rill, load
from rill.surf import SURF_OPTIONS, Surf, shifted_context
from rill.training.caustics import caustic
from rill.training.illumination import chroma_stability, pulse, track_stability
from rill.training.materials import (
    bevel_pair,
    fluted_pair,
    layered_pair,
    material_pair,
    sparse_pair,
)
from temporal_denoiser.model.temporal_filter import frame_scale, reprojection
from temporal_denoiser.scripts.prepare_paired_clips import ROOT, SPLIT


def read(path):
    with np.load(path) as a:
        rays = a["samples_8spp"].transpose(0, 2, 3, 1, 4)
        fields = [rays.reshape(*rays.shape[:3], 24), a["reference"]]
        for k in GUIDES:
            x = a[k]
            fields.append(x[..., None] if x.ndim == 3 else x)
        packed = np.concatenate(fields, -1, dtype="f2", casting="unsafe")
    if not np.isfinite(packed).all():
        raise ValueError(f"Nonfinite training window {path}")
    return torch.from_numpy(packed)


def corpus(split):
    paths = [ROOT / "train" / f"{i}_{j}.npz" for i in split["train"] for j in (0, 1)]
    data = torch.empty(len(paths), 16, 128, 128, 37, dtype=torch.float16, device="cuda")
    with ThreadPoolExecutor(5) as pool:
        for start in range(0, len(paths), 20):
            for j, window in enumerate(
                pool.map(read, paths[start : start + 20]), start
            ):
                data[j].copy_(window)
    return data


def long_corpus(root, ids, bank, data=None, repairs=None, host=False):
    """Keep one long clip per scene on the GPU and alternate banks in place."""
    manifest = json.loads((root / "ready.json").read_text())
    if not set(ids) <= set(manifest):
        raise ValueError("Incomplete 32-frame training cache")
    if data is None:
        data = torch.empty(
            len(ids),
            32,
            128,
            128,
            37,
            dtype=torch.float16,
            device="cpu" if host else "cuda",
        )
    for i, name in enumerate(ids):
        src = np.load(root / f"{name}.npy", mmap_mode="r")
        # Alternate for each scene, switching to the other half on each reload.
        k = (bank + i) % 2
        x = src[k].copy(order="C")
        if repairs and f"{name}_{k}" in repairs:
            x = repair_copy(np.asarray(x).copy(), repairs[f"{name}_{k}"])
        data[i].copy_(torch.from_numpy(x))
    return data


def views(x, augment, relight=False, streaks=False, lag=False):
    # B,T,H,W,C. Each realization gets one disjoint RGB path per pixel.
    b, t, h, w, _ = x.shape
    x = x.float()
    if augment:
        if np.random.rand() < 0.5:
            x = x.flip(3)
            x[..., -2].neg_()
        if np.random.rand() < 0.5:
            x = x.flip(2)
            x[..., -1].neg_()
        if np.random.rand() < 0.5:
            x = x.transpose(2, 3)
            x[..., -2:] = x[..., -2:].flip(-1)
            h, w = w, h
    rays = x[..., :24].reshape(b, t, h, w, 8, 3)
    if augment:
        shape = (b, t, h, w, 1, 1) if np.random.rand() < 0.65 else (b, t, 1, 1, 1, 1)
        i = torch.randint(0, 8, shape, device=x.device)
        j = (i + torch.randint(1, 8, shape, device=x.device)) % 8
        colors = [rays.gather(4, k.expand(b, t, h, w, 1, 3)).squeeze(4) for k in (i, j)]
    else:
        colors = [rays[..., i, :] for i in (0, 4)]
    ref, guides = x[..., 24:27], x[..., 27:]
    if augment:
        if streaks and np.random.rand() < 0.30:
            scale = frame_scale(ref[:, 0].movedim(-1, 1)).unsqueeze(1)
            colors, ref = caustic(colors, ref, scale)
        gain = torch.exp2(
            torch.empty(b, 1, 1, 1, 3, device=x.device).uniform_(
                -1.1 if relight else -0.45, 1.1 if relight else 0.45
            )
        )
        target_gain = gain
        if np.random.rand() < 0.35:
            # One broad illumination change with no change to motion or geometry.
            u = torch.linspace(-1, 1, w, device=x.device)[None, None, None, :, None]
            phase = torch.arange(t, device=x.device)[None, :, None, None, None]
            level = torch.empty(
                b, 1, 1, 1, 3 if relight else 1, device=x.device
            ).uniform_(-1.6, 1.6)
            offset = torch.empty_like(level).uniform_(-0.6, 0.6)
            start = torch.randint(t // 3, 2 * t // 3, level.shape, device=x.device)
            light = torch.tanh(5 * (u - offset))
            instant = gain * torch.exp2(level * (phase >= start) * light)
            if lag:
                # Only the artificial broad change ramps on the target side.
                # Keep the actual scene radiance, time and geometry aligned.
                elapsed = (phase - start + 1).clamp_min(0)
                response = 1 - torch.exp(-elapsed / 4.5)
                target_gain = gain * torch.exp2(level * response * light)
            else:
                target_gain = instant
            gain = instant
        colors = [a * gain for a in colors]
        ref = ref * target_gain
    inputs = torch.cat([torch.cat([a, guides], -1) for a in colors], 0)
    return inputs.permute(0, 1, 4, 2, 3), ref.permute(0, 1, 4, 2, 3)


def rollout(model, frames):
    state = model.empty_state(frames[:, 0])
    outputs = []
    for frame in frames.unbind(1):
        output, state = model(*frame.split(CHANNELS, 1), state)
        outputs.append(output)
    return torch.stack(outputs, 1)


def line_loss(ref, error):
    """Supervise narrow ridges and valleys that continue in neighboring rows.

    ref contains log intensities. error stacks the two prediction errors along
    the first dimension. Only the reference determines the per-site weight.
    """
    loss = mass = 0.0
    for axis in (2, 3):
        y = ref.transpose(axis, 3)
        center = y[..., 2:-2]
        left, right = center - y[..., :-4], center - y[..., 4:]
        # A step has only one similar flank. A ridge stands above both.
        contrast = torch.minimum(left.abs(), right.abs()) * (left * right > 0)
        strength = (5 * (contrast - 0.10)).clamp(0, 1)
        signed = torch.cat((strength * (left > 0), strength * (left < 0)), 1)
        # Allow a one-pixel shift along a diagonal. Require support on both sides.
        near = F.max_pool2d(signed, (1, 3), stride=1, padding=(0, 1))
        pair = torch.minimum(near[:, :, 2:], near[:, :, :-2])
        weight = (signed[:, :, 1:-1] * pair).sum(1, keepdim=True)
        mass = mass + weight.sum()
        e = error.transpose(axis, 3)[:, :, 1:-1]
        delta = e[..., 2:-2] - 0.5 * (e[..., :-4] + e[..., 4:])
        weight = weight / (0.25 + contrast[:, :, 1:-1])
        loss = loss + (delta.abs() * weight.repeat(2, 1, 1, 1)).mean()
    # Limit the contribution of a single bright outlier in a quiet crop.
    return loss / (mass / ref.numel()).clamp_min(0.002)


def boundary_loss(y, e):
    """Supervise a coherent edge and both shoulders on paired path draws."""

    def smooth(a, k):
        return F.avg_pool2d(a, k, 1, k // 2, count_include_pad=False)

    mid = smooth(y, 3) - smooth(y, 9)
    weight = (mid.abs() * 6).clamp_max(1)
    weight = F.max_pool2d(weight, 3, 1, 1)
    a, b = e.chunk(2)
    mean_error = (a + b) * 0.5
    residual = (mean_error - smooth(mean_error, 5)).abs()
    # A stable but soft edge has a large residual. A crisp and partly random
    # estimate also pays for variation between independent path samples.
    return (
        weight * (residual + 0.38 * (a - b).abs())
    ).mean() / weight.mean().clamp_min(0.06)


def moving_edges(y, e, flow, aligned, valid):
    """Track contour error, preserving signed contrast on each side of an edge."""
    b, t = flow.shape[:2]

    def smooth(x, k):
        return F.avg_pool2d(x, k, 1, k // 2, count_include_pad=False)

    # Select coherent changes in the clean training clip. A moving reflection
    # can cross the image even if the primary hit has zero screen velocity.
    ref = smooth(y, 3).unflatten(0, (b, t))
    movement = (ref[:, 1:] - ref[:, :-1]).abs().flatten(0, 1)
    span = F.max_pool2d(y, 5, 1, 2) + F.max_pool2d(-y, 5, 1, 2)
    contour = (span.unflatten(0, (b, t))[:, 1:]).flatten(0, 1)
    area = (smooth(movement, 3) * 9).clamp_max(1) * (contour * 3).clamp_max(1)
    # Each aligned residual is (output - target)_t minus its warped past.
    # Supervise actual changes too, with less weight on new disocclusions.
    dr, da, db = aligned
    weight = area * valid / (1 + 2 * dr.abs())
    track = (weight * (da.abs() + db.abs()) * 0.5).mean()
    track = track / weight.mean().clamp_min(0.035)
    # A quiet but soft estimate should still incur a signed contrast deficit.
    detail = y - smooth(y, 5)
    diff = e - smooth(e, 5)
    avg = sum(diff.chunk(2)) * 0.5
    deficit = smooth(-detail * avg, 5).relu()
    amount = smooth(detail.square(), 5)
    relative = deficit / (0.008 + amount)
    relative = relative.unflatten(0, (b, t))[:, 1:].flatten(0, 1)
    shape = (area * relative).mean() / area.mean().clamp_min(0.05)
    return track + 0.24 * shape


def sparkle_loss(y, e):
    """Penalize path-dependent outliers without targeting real bright lines."""

    def avg(a, k):
        return F.avg_pool2d(a, k, 1, k // 2, count_include_pad=False)

    left, right = e.chunk(2)
    delta = left - right
    shared = 0.5 * (left + right)

    # Agreement alone can give a stable but featureless surface. Compare
    # coherent structure at two scales and supervise patch brightness too.
    def robust(a):
        return torch.sqrt(0.01 + a.square()) - 0.1

    detail = y - avg(y, 5)
    zone = (avg(detail.abs(), 5) * 9).clamp_max(1)
    support = 0.18 + zone
    speckle = robust(delta - avg(delta, 5)) + 0.25 * robust(delta)
    fine = shared - avg(shared, 5)
    shoulder = avg(shared, 3) - avg(shared, 9)
    # A rare bad path should cost more than ordinary low-amplitude grain.
    texture = speckle + 0.65 * fine.abs() + 0.7 * shoulder.abs()
    bias = F.avg_pool2d(shared, 8, 8)
    return (support * texture).mean() / support.mean() + 0.28 * robust(bias).mean()


def medium_loss(y, e):
    """Match signed contrast and both sides of an edge across two path draws."""

    def band(x):
        low = F.avg_pool2d(x, 11, 1, 5, count_include_pad=False)
        return F.avg_pool2d(x, 3, 1, 1, count_include_pad=False) - low

    def pool(x):
        return F.avg_pool2d(x, 8, 4)

    # Compare a prediction and a target in the same log exposure. A
    # reference-aligned projection rewards only structure in the right place.
    ref = band(y)
    a, b = band(e).chunk(2)
    mean = (a + b) * 0.5
    energy = pool(ref.square())
    denom = energy + 0.0016
    support = energy / denom
    signed = pool(mean * ref) / denom
    # Penalize missing contrast and overshoot. Local residuals also charge
    # halos that can be orthogonal to the reference edge.
    amplitude = (signed.square() + 0.0025).sqrt() - 0.05
    errors = pool(mean.square() + 0.32 * (a - b).square()) / denom
    cost = amplitude + 0.4 * ((errors + 0.01).sqrt() - 0.1)
    return (support * cost).mean() / support.mean().clamp_min(0.06)


def profile_loss(pred, ref):
    """Supervise signed RGB steps at the exact pixel and across their shoulders."""
    truth = ref.flatten(0, 1)
    a, b = pred.flatten(1, 2).unbind()
    loss = 0.0
    for axis in (2, 3):
        y, p, q = (v.transpose(axis, 3) for v in (truth, a, b))

        def slope(x, d):
            return (
                x[..., 3 + d : x.shape[-1] - 2 + d]
                - x[..., 2 - d : x.shape[-1] - 3 - d]
            )

        # A step should be visible both nearby and farther away. Weight from
        # training targets only, independent of the two predicted images.
        center = slope(y, 0)
        wide = (slope(y, 1) + slope(y, 2)) * 0.5
        support = F.avg_pool2d(wide, (3, 1), 1, (1, 0), count_include_pad=False)
        w = (center * support).mean(1, keepdim=True).clamp(0, 0.35)
        w = w / (0.035 + w)

        def err(e1, e2):
            mean_err = (e1 + e2) * 0.5
            random = (e1 - e2) * 0.5
            # A local signed average exposes systematic contrast loss. Also
            # charge errors before averaging to retain subpixel structure.
            coherence = F.avg_pool2d(
                mean_err, (5, 1), 1, (2, 0), count_include_pad=False
            )
            return 0.6 * coherence.abs() + 0.4 * mean_err.abs() + 0.55 * random.abs()

        cost = err(slope(p, 0) - center, slope(q, 0) - center)
        cost = cost + 0.45 * err(
            (slope(p, 1) + slope(p, 2)) * 0.5 - wide,
            (slope(q, 1) + slope(q, 2)) * 0.5 - wide,
        )
        loss = loss + (cost.mean(1, keepdim=True) * w).mean() / w.mean().clamp_min(
            0.035
        )
    return loss * 0.5


def objectives(
    output,
    target,
    flow,
    quiet=False,
    reveal=False,
    fine=False,
    contrast=False,
    palette=False,
    reflection=False,
    lines=False,
    boundaries=False,
    glide=False,
    silk=False,
    medium=False,
    chroma=False,
    stability=False,
    profile=False,
):
    """Report separate spatial, edge, seed, mottle and tracked-error terms."""
    b, t = target.shape[:2]
    scale = frame_scale(target[:, 0]).clamp_min(1e-6)[:, None]
    ref = torch.log1p(target / scale)
    pred = torch.log1p(output.view(2, b, t, *output.shape[2:]) / scale)
    err = pred - ref
    # Loss values use the same exposure throughout each sequence.
    photo = err.abs().mean()
    pair = (pred[0, :, 2:] - pred[1, :, 2:]).abs().mean()
    e = err.mean(3, keepdim=True).flatten(0, 2)
    y = ref.mean(2, keepdim=True).flatten(0, 1)

    def avg(a, k):
        return F.avg_pool2d(a, k, k)

    def blur(a):
        return F.avg_pool2d(a, 3, 1, 1, count_include_pad=False)

    # Error in signed, reference-aligned gradients. Isolated fireflies have low support.
    y3, e3 = blur(y), blur(e)
    edge = 0
    for axis in (2, 3):
        weight = (y3.diff(dim=axis).abs() * 10).clamp_max(1)
        edge = (
            edge
            + (e3.diff(dim=axis).abs() * (1 + 5 * weight.repeat(2, 1, 1, 1))).mean()
        )
    y4 = avg(y, 4)
    flat = 1 / (1 + 100 * (blur(y4.square()) - blur(y4).square()).clamp_min(0))
    e4 = avg(e, 4)
    low = F.interpolate(
        avg(e4, 4), size=e4.shape[-2:], mode="bilinear", align_corners=False
    )
    mottle = ((e4 - low).abs() * flat.repeat(2, 1, 1, 1)).mean()
    # Penalize unstable estimates most on tracks with quiet reference illumination.
    track = torch.cat([y, e], 0).view(3 * b, t, 1, *y.shape[-2:])
    grid, valid = reprojection(flow[:, 1:].flatten(0, 1))
    prev = F.grid_sample(
        track[:, :-1].flatten(0, 1), grid.repeat(3, 1, 1, 1), align_corners=False
    )
    shift = track[:, 1:].flatten(0, 1) - prev
    dr, da, db = shift.chunk(3)
    stable = valid / (1 + 6 * dr.abs())
    temporal = ((da.abs() + db.abs()) * 0.5 * stable).mean()
    terms = [photo, edge, pair, mottle, temporal]
    if glide:
        contour_cost = moving_edges(y, e, flow, (dr, da, db), valid)
    if quiet:
        # Penalize brief patch fluctuations, without requiring a moving light to
        # follow the surface. The mask is computed only from the training reference.
        q = avg(track.flatten(0, 1), 8).view(
            3 * b, t, 1, y.shape[-2] // 8, y.shape[-1] // 8
        )
        uv, inside = reprojection(avg(flow[:, 1:].flatten(0, 1), 8) / 8)
        projected = F.grid_sample(
            q[:, :-1].flatten(0, 1), uv.repeat(3, 1, 1, 1), align_corners=False
        )
        dr, da, db = (q[:, 1:].flatten(0, 1) - projected).chunk(3)
        weight = inside / (1 + 1000 * dr.square())
        terms.append(
            ((da.abs() + db.abs()) * 0.5 * weight).sum() / weight.sum().clamp_min(1)
        )
        # Directly supervise signed, high-contrast boundaries.
        sharp = 0.0
        for axis in (2, 3):
            change = y3.diff(dim=axis)
            strong = change.abs().clamp_max(0.4).square()
            sharp = sharp + (strong.repeat(2, 1, 1, 1) * e3.diff(dim=axis).abs()).mean()
        terms.append(sharp)
    if reveal:
        # Target-only weight for newly quiet areas that used to contain structure.
        def sequence(a):
            return a.view(-1, t, 1, *a.shape[-2:])

        movement = sequence(y3)[:, :-2] - sequence(y3)[:, 2:]
        texture = sequence(blur((y - y3).abs()))
        focus = (texture[:, :-2] * 12).clamp_max(1) * (movement.abs() * 4).clamp_max(1)
        focus = focus / (1 + 24 * texture[:, 2:])
        stale = (sequence(e3)[:, 2:] * movement.sign().repeat(2, 1, 1, 1, 1)).relu()
        terms.append((stale * focus.repeat(2, 1, 1, 1, 1)).mean())
    if fine:
        # Demand native contrast only where reference gradients also have
        # spatial support. This reduces reward for recreating isolated path noise.
        native = 0.0
        for axis in (2, 3):
            edge_weight = (y3.diff(dim=axis).abs() * 10).clamp_max(1)
            native = (
                native
                + (edge_weight.repeat(2, 1, 1, 1) * e.diff(dim=axis).abs()).mean()
            )
        terms.append(native)
    if contrast:
        # Signed slope deficit on patches. Correlated detail reduces the loss,
        # while random high-frequency energy has no consistent projection.
        deficit = 0
        for axis in (2, 3):
            low = y3.diff(dim=axis)
            high = y.diff(dim=axis)
            support = (low.abs() * 12).clamp_max(1)
            for d, g in ((e.diff(dim=axis), high), (e3.diff(dim=axis), low)):
                expected = g.clamp(-0.5, 0.5) * support
                projection = -d * expected.repeat(2, 1, 1, 1)
                deficit = deficit + avg(projection, 8).relu().mean()
        terms.append(deficit)
    if palette:
        # Match patch color after averaging linear energy. Equal log offsets are
        # exposure changes. The remaining two degrees of freedom encode chroma.
        def patch_color(x):
            small = avg(x.flatten(0, 1), 16).unflatten(0, (-1, b, t))
            return torch.log1p(small / scale)

        patch_error = patch_color(output) - patch_color(target)
        patch_offset = patch_error.mean(3, keepdim=True)
        terms.append(
            (patch_error - patch_offset).abs().mean() + 0.25 * patch_offset.abs().mean()
        )
    if reflection:
        # Reflections can move across a stationary first hit. Remove local
        # brightness first so delayed illumination has little cost here.
        def band(a):
            low = F.avg_pool2d(a, 9, 1, 4, count_include_pad=False)
            return (a - low).view(-1, t, 1, *a.shape[-2:])

        structure = band(y3)
        mistake = band(e3)
        static = 1 / (1 + flow.square().sum(2, keepdim=True))
        ghost = 0
        for lag in (4, 8):
            old = structure[:, :-lag]
            weight = (
                (old.abs() * 8).clamp_max(1)
                * static[:, lag:]
                / (1 + 24 * structure[:, lag:].abs())
            )
            signed = mistake[:, lag:] * old.sign().repeat(2, 1, 1, 1, 1)
            ghost = ghost + (signed.relu() * weight.repeat(2, 1, 1, 1, 1)).mean()
        terms.append(ghost * 0.5)
        # A patch can have correct mean contrast despite broken or speckled
        # lines. Compare the whole vector of signed high-frequency samples.
        detail = (y - y3).repeat(2, 1, 1, 1)
        delta = e - e3
        energy = avg(detail.square() + (detail + delta).square(), 8)
        terms.append((avg(delta.square(), 8) / (energy + 0.003)).mean())
    if lines:
        terms.append(line_loss(y, e))
    if boundaries:
        terms.append(boundary_loss(y, e))
    if glide:
        terms.append(contour_cost)
    if silk:
        terms.append(sparkle_loss(y, e))
    if medium:
        terms.append(medium_loss(y, e))
    if chroma:
        terms.append(chroma_stability(output, target, flow))
    if stability:
        terms.append(track_stability(pred, ref, flow))
    if profile:
        terms.append(profile_loss(pred, ref))
    return torch.stack(terms)


def use_native_loss(net):
    return isinstance(net, Surf) or net.fine or net.pixel


def use_contrast_loss(net):
    return isinstance(net, Surf) or net.context


@torch.no_grad()
def validate(
    net,
    valid,
    quiet=False,
    reveal=False,
    palette=False,
    reflection=False,
    lines=False,
    boundaries=False,
    glide=False,
    silk=False,
    medium=False,
    chroma=False,
    stability=False,
    profile=False,
):
    stats = []
    for x, ref in valid:
        y = rollout(net, x)
        stats.append(
            objectives(
                y,
                ref,
                x[:1, :, -2:],
                quiet,
                reveal,
                use_native_loss(net),
                use_contrast_loss(net),
                palette,
                reflection,
                lines,
                boundaries,
                glide,
                silk,
                medium,
                chroma,
                stability,
                profile,
            )
        )
    return torch.stack(stats).mean(0)


@torch.no_grad()
def denser_grid(net):
    """Transfer the 3x3 phases to 2x2 while preserving the gate channels."""
    if net.s != 3 or net.fine:
        raise ValueError("This transfer expects a stride-three model without refine")
    new = Rill(**{**net.config, "stride": 2}).to(net.head.weight)
    for key, source in net.named_parameters():
        target = new.get_parameter(key)
        if key == "detail.weight":
            target.copy_(
                F.interpolate(
                    source, (4, 4), mode="bilinear", align_corners=False, antialias=True
                )
                * (25 / 16)
            )
        elif key.startswith("head."):
            target[:14].copy_(source[:14])
            if net.feedback:
                target[-1].copy_(source[-1])
            phases = source[14:23].reshape(9, -1).T.reshape(-1, 1, 3, 3)
            reduced = F.interpolate(
                phases, (2, 2), mode="bilinear", align_corners=False
            )
            target[14:18].copy_(reduced.flatten(1).T.reshape_as(target[14:18]))
        else:
            target.copy_(source)
    return new


@torch.no_grad()
def transfer_context(net):
    """Keep the per-pixel stem and temporal update while changing the context stride."""
    if not isinstance(net, Surf) or not net.compact or net.s != 2 or net.split_display:
        raise ValueError("Expected the stride-two Compact checkpoint")
    new = Surf(
        compact=True,
        energy=net.energy,
        attention=net.config["attention"],
        scale_side=net.scale_side,
        fast_context=True,
    ).to(net.stem.weight)
    for key, p in net.named_parameters():
        if key == "halfway.0.0.weight":
            p = F.interpolate(p, (5, 5), mode="bilinear", align_corners=False) * (
                16 / 25
            )
        if key == "decode.1.weight":
            phases = p.view(8, 2, 2, 32).permute(3, 0, 1, 2)
            p = F.interpolate(phases, (3, 3), mode="bilinear", align_corners=False)
        if key == "decode.1.bias":
            p = p.view(8, 4).mean(1)
        new.get_parameter(key).copy_(p)
    return new


@torch.no_grad()
def split_readout(net):
    """Convert a Compact or Swift model without perturbing output or state."""
    if not isinstance(net, Surf) or not net.compact or net.split_display:
        raise ValueError("Expected a single-output Compact or Swift checkpoint")
    config = {k: v for k, v in net.config.items() if k != "family"}
    config["split_display"] = True
    result = Surf(**config).to(net.stem.weight)
    for key, p in net.named_parameters():
        target = result.get_parameter(key)
        if key.startswith("stem."):
            target = target[:8]
        target.copy_(p)
    return result


@torch.no_grad()
def add_recall(net):
    """Free one output channel of the linear Swift head for a learned memory."""
    if not isinstance(net, Surf) or net.s != 3 or net.split_display or net.recall:
        raise ValueError("Convert the single-output Swift network once")
    result = copy.deepcopy(net)
    result.recall = result.config["recall"] = True
    head = result.decode[1]
    for rows in (
        result.stem.weight,
        result.stem.bias,
        head.weight.transpose(0, 1),
        head.bias,
    ):
        rows[:3].add_(rows[7:8])
        rows[7].zero_()
    return result


@torch.no_grad()
def add_facet(net):
    """Lift the linear Recall head exactly into a nonlinear native decoder."""
    if not isinstance(net, Surf) or not net.recall or net.config["facet"]:
        raise ValueError("Start Facet from a Recall checkpoint")
    config = {k: v for k, v in net.config.items() if k != "family"}
    config["facet"] = True
    new = Surf(**config).to(net.stem.weight)
    for key, source in net.named_parameters():
        dest = new.get_parameter(key)
        if dest.shape == source.shape:
            dest.copy_(source)
        else:
            dim = 1 if key == "decode.1.weight" else 0
            dest.copy_(torch.cat((source, -source), dim))
    # LReLU(x) - LReLU(-x) = 1.1*x. The rows can specialize after conversion.
    eye = torch.eye(8, device=net.stem.weight.device)
    new.final[1].weight.copy_(torch.cat([eye, -eye], 1)[:, :, None, None] / 1.1)
    new.final[1].bias.zero_()
    return new


def main(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    split = json.loads(SPLIT.read_text())
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    if args.resume:
        net = load(args.resume, "cuda").train()
        if args.fast_context:
            net = transfer_context(net)
    elif args.fast_context:
        net = Surf(compact=True, scale_side=8, fast_context=True).cuda()
    elif args.surf or args.compact:
        net = Surf(compact=args.compact, scale_side=8 if args.compact else 1).cuda()
    else:
        net = Rill(args.stride, native_guides=args.native_guides).cuda()
    if isinstance(net, Surf) and any(
        (args.reveal, args.feedback, args.fine, args.pixel, args.denser, args.context)
    ):
        raise ValueError("Rill checkpoint conversions cannot be applied to Surf")
    if args.attention or args.energy:
        if not isinstance(net, Surf):
            raise ValueError("Attention and linear energy inputs require a Surf model")
        new = Surf(
            attention=args.attention or net.config["attention"],
            energy=args.energy or net.energy,
            compact=net.compact,
            scale_side=net.scale_side,
            fast_context=net.config["fast_context"],
            split_display=net.split_display,
            recall=net.recall,
        ).cuda()
        missing, extra = new.load_state_dict(net.state_dict(), strict=False)
        assert not extra and all(
            key.startswith(("attend.", "light.")) for key in missing
        )
        net = new
    if args.split_display:
        net = split_readout(net)
    options = {k: getattr(args, k) for k in SURF_OPTIONS if getattr(args, k)}
    if options:
        if not isinstance(net, Surf):
            raise ValueError("These conversions require a Surf-family checkpoint")
        net.configure(matched=True, **options)
    if args.recall:
        net = add_recall(net)
    if args.facet:
        # Match the data draws of a sibling run with no decoder conversion.
        with torch.random.fork_rng(devices=[]):
            net = add_facet(net)
    if args.span:
        if (
            not isinstance(net, Surf)
            or not net.recall
            or not isinstance(net.attend, torch.nn.Identity)
        ):
            raise ValueError("Start Span from a Recall-family CNN")
        with torch.random.fork_rng(devices=[]):
            net.attend = shifted_context().to(net.stem.weight)
        net.config["span"] = True
    if args.feedback and not net.feedback:
        new = Rill(**{**net.config, "feedback": True}).cuda()
        with torch.no_grad():
            for name, p in new.named_parameters():
                source = net.get_parameter(name)
                p.zero_()
                p[: source.shape[0]].copy_(source)
            new.head.bias[-1] = 0.5
        net = new
    if args.reveal:
        if not net.feedback:
            raise ValueError("Use a feedback checkpoint for reveal training")
        if not net.agreement:
            new = Rill(**{**net.config, "agreement": True}).cuda()
            missing, extra = new.load_state_dict(net.state_dict(), strict=False)
            assert not extra and set(missing) == {
                "confidence.weight",
                "confidence.bias",
            }
            net = new
        args.quiet = True
    if args.fine:
        if not net.agreement:
            raise ValueError("Start this refinement from a reveal checkpoint")
        args.quiet = args.reveal = True
        if not net.fine:
            new = Rill(**{**net.config, "fine": True}).cuda()
            with torch.no_grad():
                for name, p in net.named_parameters():
                    new.get_parameter(name)[: p.shape[0]].copy_(p)
            net = new
    if args.pixel:
        if not net.agreement:
            raise ValueError("Start this refinement from a reveal checkpoint")
        args.quiet = args.reveal = True
        if not net.pixel:
            new = Rill(**{**net.config, "pixel": True}).cuda()
            missing, extra = new.load_state_dict(net.state_dict(), strict=False)
            assert not extra and all(key.startswith("native_gain.") for key in missing)
            net = new
    if args.denser:
        net = denser_grid(net)
    if args.context:
        if not (net.pixel and net.agreement):
            raise ValueError("Start this refinement from a pixel checkpoint")
        args.quiet = args.reveal = True
        if not net.context:
            new = Rill(**{**net.config, "context": True}).cuda()
            with torch.no_grad():
                for key, p in net.named_parameters():
                    dest = new.get_parameter(key)
                    if key == "native_gain.0.0.weight":
                        dest.zero_()
                        dest = dest[:, :8]
                    dest.copy_(p)
            net = new
    if use_native_loss(net):
        args.quiet = args.reveal = True
    teacher = None
    if args.teacher is not None:
        from rill.training.distill import transfer_loss

        with torch.random.fork_rng(devices=[]):
            teacher = load(args.teacher, "cuda")
            teacher.requires_grad_(False).to(memory_format=torch.channels_last)
        if args.length < 4 or args.transfer_weight <= 0:
            raise ValueError(
                "A positive weight and 4+ frames are needed for distillation"
            )
    net.to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(
        net.parameters(), lr=args.lr, weight_decay=0.001, fused=True
    )
    print("Loading", vars(args), flush=True)
    if args.limit:
        split["train"] = split["train"][: args.limit]
    repairs = {}
    if args.flow_repairs:
        if not args.bank:
            raise ValueError("Flow correction needs the long training windows")
        if (args.bank / "guides.json").is_file():
            raise ValueError("Historical hold patches require an original bank")
        with np.load(args.flow_repairs) as a:
            repairs = {key: a[key] for key in a.files}
    if args.bank:
        data = long_corpus(
            args.bank, split["train"], 0, repairs=repairs, host=args.host_bank
        )
    else:
        data = corpus(split)
    if args.rendered_glass:
        if args.batch < 3 or args.bank is None:
            raise ValueError(
                "Rendered training clips require a long bank and an unused middle pair"
            )
        # A separate RNG preserves the original paired draws, augmentations and
        # procedural slots in the matched control. Only the second slot changes.
        mix_rng = np.random.default_rng(args.seed + 71215)
        glass = torch.stack([read(p) for p, _ in clips("train")]).to(data.device)
        if glass.shape[1:] != data.shape[1:]:
            raise ValueError("Extra training clips must match the long windows")
    if args.rigid:
        from rill.datasets.rigid_clips import clips as rigid_clips

        if args.batch < 4 or not args.bank or not (args.bank / "guides.json").is_file():
            raise ValueError(
                "Rigid clips require corrected long windows and a free third pair"
            )
        rigid_rng = np.random.default_rng(args.seed + 42771)
        rigid = torch.stack([read(p) for p in rigid_clips("train")]).to(data.device)
        if rigid.shape[1:] != data.shape[1:]:
            raise ValueError("Wrong size of motion-v2 renders")
    if not 3 <= args.length <= data.shape[1]:
        raise ValueError("Unroll length must fit the supplied corpus")
    valid = [
        views(read(ROOT / "validation" / f"{i}_1.npz")[None].cuda(), False)
        for i in split["validation"]
    ]
    w = torch.tensor(
        [1.0, 1.3, 1.0, 3.0, 1.6] if args.stable else [1.0, 1.35, 0.32, 1.7, 1.1],
        device="cuda",
    )
    best = float("inf")
    if args.quiet:
        w = torch.tensor([0.75, 1.35, 0.8, 2.0, 1.4, 4.0, 32.0], device="cuda")
    if args.reveal:
        w = torch.tensor([0.70, 1.25, 0.8, 2.4, 1.1, 7.0, 45.0, 12.0], device="cuda")
    if use_native_loss(net):
        w = torch.tensor(
            [0.7, 1.15, 0.85, 2.4, 1.0, 6.0, 55.0, 10.0, 2.8], device="cuda"
        )
    if use_contrast_loss(net):
        w = torch.tensor(
            [0.6, 1.0, 1.1, 2.5, 1.3, 10.0, 45.0, 12.0, 1.2, 10.0], device="cuda"
        )
    if args.color_loss:
        w[0] = 1.25
    long_delay = bool(args.stability and not args.moderate)
    if args.palette:
        w = torch.cat((w, w.new_tensor([0.6 if long_delay else 1.5])))
    if args.reflection is None:
        args.reflection = args.bank is not None
    if args.reflection:
        if args.length < 9:
            raise ValueError("Reflected edges need at least nine frames")
        w = torch.cat((w, w.new_tensor([16.0, 0.22])))
    if args.lines:
        w = torch.cat((w, w.new_tensor([0.16])))
    if args.boundaries:
        w = torch.cat((w, w.new_tensor([1.7])))
    if args.glide:
        w = torch.cat((w, w.new_tensor([2.4])))
    if args.silk:
        w = torch.cat((w, w.new_tensor([args.sparkle_weight])))
    if args.medium:
        w = torch.cat((w, w.new_tensor([args.medium])))
    if args.chroma:
        w = torch.cat((w, w.new_tensor([args.chroma])))
    if args.stability:
        if not (args.pulse and args.palette and args.length >= 20):
            raise ValueError(
                "Use long windows, pulse and palette for stability training"
            )
        # Reduce instantaneous photo and patch color pressure. Keep sharpness,
        # spatial detail, ghost suppression and two-draw consistency intact.
        if long_delay:
            w[0] = 0.35
        w = torch.cat((w, w.new_tensor([args.stability])))
    if args.profile:
        w = torch.cat((w, w.new_tensor([args.profile])))

    if args.clarity:
        if not (
            args.silk
            and args.stability
            and args.profile
            and args.chroma
            and args.medium
            and args.palette
            and args.lines
            and args.glide
        ):
            raise ValueError(
                "Clarity trials require the full spatial and temporal losses"
            )
        # Photo, independent-path difference, mottle, tracked error, quiet movement.
        # Keep the sharp-step, reflection and contour objectives in place.
        w[0] = 0.4
        w[2] = 1.65
        w[3] = 3.4
        w[4] = 1.45
        w[5] = 7.5
        w[10] = 0.75
        # The last five terms are sparkle, medium, chroma, stability, profile.
        w[-5] = 1.18
        w[-4] = 0.95
        w[-2] = 2.4
        w[-1] = 1.9
    if args.ribbons:
        from rill.training.ribbons import load_windows, replace_slot

        if not args.bank or args.batch < 4:
            raise ValueError(
                "Use the long training split with an available fourth pair"
            )
        ribbon_rng = np.random.default_rng(args.seed + 90231)
        ribbon_bank = load_windows(args.bank)
        uses = np.zeros(len(ribbon_bank), dtype=int)

    def sample():
        size = args.size
        t = np.random.randint(data.shape[1] + 1 - args.length)
        y, x = np.random.randint(129 - size, size=2)
        idx = torch.randint(len(data), (args.batch,), device="cuda")
        crop = data[
            idx.to(data.device), t : t + args.length, y : y + size, x : x + size
        ]
        if args.rendered_glass and mix_rng.random() < 0.75:
            j = int(mix_rng.integers(len(glass)))
            crop[1].copy_(glass[j, t : t + args.length, y : y + size, x : x + size])
        if args.rigid and rigid_rng.random() < 0.65:
            j = int(rigid_rng.integers(len(rigid)))
            crop[2].copy_(rigid[j, t : t + args.length, y : y + size, x : x + size])
        paired, target = views(
            crop.to("cuda"),
            True,
            args.relight,
            args.streaks,
            args.lag,
        )
        if args.materials and np.random.rand() < 0.70:
            generate = (
                fluted_pair
                if args.flutes and np.random.rand() < 0.68
                else material_pair
            )
            if args.pigment and generate is material_pair:
                mix, truth = material_pair(
                    1, args.length, size, paired.device, pigment=True
                )
            else:
                mix, truth = generate(1, args.length, size, paired.device)
            paired[:: args.batch].copy_(mix)
            target[:1].copy_(truth)
        if args.sparse and np.random.rand() < 0.8:
            pair = paired[args.batch - 1 :: args.batch]
            mix, truth = sparse_pair(pair, target[-1:])
            pair.copy_(mix)
            target[-1:].copy_(truth)
        if args.layered and np.random.rand() < 0.77:
            generate = (
                bevel_pair if args.bevel and np.random.rand() < 0.48 else layered_pair
            )
            mix, truth = generate(1, args.length, size, paired.device)
            paired[args.batch - 1 :: args.batch].copy_(mix)
            target[-1:].copy_(truth)
        if args.ribbons and ribbon_rng.random() < 0.48:
            # Replace only the procedural slot and leave the other random streams intact.
            index = replace_slot(paired, target, ribbon_bank, ribbon_rng, t, y, x)
            uses[index] += 1
        if args.pulse:
            return pulse(
                paired, target, slow=long_delay, instant_target=args.instant_target
            )
        return paired, target

    static_x, static_y = sample()

    def gradients():
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = rollout(net, static_x)
        costs = objectives(
            y,
            static_y,
            static_x[: args.batch, :, -2:],
            args.quiet,
            args.reveal,
            use_native_loss(net),
            use_contrast_loss(net),
            args.palette,
            args.reflection,
            args.lines,
            args.boundaries,
            args.glide,
            args.silk,
            args.medium,
            args.chroma,
            args.stability,
            args.profile,
        )
        loss = costs @ w
        if teacher is not None:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                guide = rollout(teacher, static_x)
            loss = loss + args.transfer_weight * transfer_loss(y, guide, static_y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
        return costs.detach()

    # Only training uses CUDA graph replay. The model stays standard PyTorch.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            gradients()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        report = gradients()
    print("Training, peak GB", torch.cuda.max_memory_allocated() / 1e9, flush=True)
    start = time.monotonic()
    running = torch.zeros_like(w)
    for step in range(1, args.steps + 1):
        if args.bank and step > 1 and (step - 1) % args.rotate == 0:
            long_corpus(
                args.bank, split["train"], (step - 1) // args.rotate, data, repairs
            )
        x, y = sample()
        static_x.copy_(x)
        static_y.copy_(y)
        lr = (
            args.lr
            * min(step / 50, 1)
            * (0.15 + 0.85 * math.cos(0.5 * math.pi * step / args.steps) ** 2)
        )
        opt.param_groups[0]["lr"] = lr
        graph.replay()
        opt.step()
        running += report
        if step % 50 == 0:
            print(
                step,
                round(time.monotonic() - start, 1),
                (running / 50).tolist(),
                flush=True,
            )
            if not torch.isfinite(running).all():
                raise FloatingPointError("Non-finite training loss")
            running.zero_()
        if step % args.interval == 0 or step == args.steps:
            metrics = validate(
                net,
                valid,
                args.quiet,
                args.reveal,
                args.palette,
                args.reflection,
                args.lines,
                args.boundaries,
                args.glide,
                args.silk,
                args.medium,
                args.chroma,
                args.stability,
                args.profile,
            )
            score = float(metrics @ w)
            row = {
                "step": step,
                "score": score,
                "terms": metrics.tolist(),
                "elapsed": time.monotonic() - start,
            }
            print("validation", json.dumps(row), flush=True)
            if args.ribbons:
                row["luminous_windows"] = uses.tolist()
            with (out / "validation.jsonl").open("a") as f:
                print(json.dumps(row), file=f)
            pack = dict(config=net.config, weights=net.state_dict(), **row)
            torch.save(pack, out / "last.pt")
            if score < best:
                best = score
                torch.save(pack, out / "best.partial")
                (out / "best.partial").replace(out / "best.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--stride", type=int, default=3)
    p.add_argument("--native-guides", action="store_true")
    p.add_argument("--feedback", action="store_true")
    p.add_argument("--reveal", action="store_true")
    p.add_argument("--fine", action="store_true")
    p.add_argument("--pixel", action="store_true")
    p.add_argument("--denser", action="store_true")
    p.add_argument("--context", action="store_true")
    p.add_argument("--surf", action="store_true")
    p.add_argument("--compact", action="store_true")
    p.add_argument("--fast-context", action="store_true")
    p.add_argument("--split-display", action="store_true")
    p.add_argument("--recall", action="store_true")
    p.add_argument("--streaks", action="store_true")
    p.add_argument(
        "--lag",
        action="store_true",
        help="Ease artificial light steps only in training targets",
    )
    p.add_argument("--bank", type=Path)
    p.add_argument(
        "--host-bank",
        action="store_true",
        help="Keep long crops in CPU memory while the renderer runs",
    )
    p.add_argument(
        "--flow-repairs", type=Path, help="Sparse training-only camera hold corrections"
    )
    p.add_argument(
        "--rendered-glass",
        action="store_true",
        help="Mix in only the new faceted train split",
    )
    p.add_argument("--rotate", type=int, default=2000)
    p.add_argument("--relight", action="store_true")
    p.add_argument("--palette", action="store_true")
    p.add_argument(
        "--instant-target",
        action="store_true",
        help="Keep identical pulse inputs but follow the synthetic light immediately",
    )
    p.add_argument("--surface", choices=("prior", "display"))
    p.add_argument("--registration", choices=("key", "shift", "both"))
    p.add_argument(
        "--teacher",
        type=Path,
        help="Local frozen teacher evaluated only on training pairs",
    )
    p.add_argument("--transfer-weight", type=float, default=6.0)
    p.add_argument(
        "--clarity",
        action="store_true",
        help="Emphasize noise and stability during optimization and checkpoint selection",
    )
    p.add_argument(
        "--ribbons",
        action="store_true",
        help="Use the main dataset's new self-lit curve sequences",
    )
    p.add_argument("--thin", choices=("outer", "flat"))
    p.add_argument("--velocity", choices=("speed", "phase", "relative"))
    p.add_argument("--correspondence", choices=("taps", "moments", "local"))
    p.add_argument("--capacity", choices=("native", "context"))
    p.add_argument(
        "--native-outer",
        action="store_true",
        help="1:1 outer layer pair with 1:2 and 1:4 contextual features",
    )
    p.add_argument(
        "--full-grid",
        action="store_true",
        help="Run the entire CNN at native resolution",
    )
    p.add_argument(
        "--transport",
        action="store_true",
        help="Learn a per-channel material factor for stored RGB",
    )
    p.add_argument(
        "--rigid", action="store_true", help="Sample training-only motion-v2 renders"
    )
    p.add_argument(
        "--moderate",
        action="store_true",
        help="Keep standard pulse rates and color losses with track stability",
    )
    p.add_argument(
        "--pigment", action="store_true", help="Include dense shared-light materials"
    )
    p.add_argument(
        "--dye", action="store_true", help="Learn the signed native material response"
    )
    p.add_argument(
        "--profile", type=float, default=0.0, help="Paired oriented RGB step loss"
    )
    p.add_argument(
        "--modulated", action="store_true", help="Native features with contextual gain"
    )
    p.add_argument(
        "--stability",
        type=float,
        default=0.0,
        help="Weight clean-track RGB changes at 1, 4 and 16 frames",
    )
    p.add_argument(
        "--lines", action="store_true", help="Supervise coherent line contrast"
    )
    p.add_argument(
        "--reflection",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Penalize stale detail on static surfaces and broken structure. Enabled for 32-frame banks.",
    )
    p.add_argument("--attention", action="store_true")
    p.add_argument(
        "--tide", action="store_true", help="Learn short and long RGB memories"
    )
    p.add_argument(
        "--pulse",
        action="store_true",
        help="Causal supervision of broad lighting changes",
    )
    p.add_argument(
        "--chroma", type=float, default=0.0, help="Aligned chroma stability weight"
    )
    p.add_argument(
        "--cubic",
        action="store_true",
        help="Reproject history using cubic interpolation",
    )
    p.add_argument(
        "--overlap", action="store_true", help="Train overlapping context predictions"
    )
    p.add_argument("--energy", action="store_true")
    p.add_argument(
        "--flutes",
        action="store_true",
        help="Include grooved reflectors in --materials batches",
    )
    p.add_argument(
        "--span",
        action="store_true",
        help="Shift the second attention grid by three tokens",
    )
    p.add_argument(
        "--sparse",
        action="store_true",
        help="Include relit training patches with rare path hits",
    )
    p.add_argument(
        "--boundaries",
        action="store_true",
        help="Supervise paired boundary detail and noise",
    )
    p.add_argument(
        "--facet", action="store_true", help="Nonlinear native fusion from Recall"
    )
    p.add_argument(
        "--materials",
        action="store_true",
        help="Include procedural visibility and lighting pairs",
    )
    p.add_argument("--color-loss", action="store_true")
    p.add_argument("--glide", action="store_true", help="Track moving contour error")
    p.add_argument(
        "--rim", action="store_true", help="Separate recurrent detail and lighting"
    )
    p.add_argument("--silk", action="store_true", help="Suppress transient sparkle")
    p.add_argument("--sparkle-weight", type=float, default=2.3)
    p.add_argument(
        "--medium", type=float, default=0.0, help="Paired medium-scale contrast weight"
    )
    p.add_argument(
        "--bevel", action="store_true", help="Mix in translucent bevels with --layered"
    )
    p.add_argument(
        "--arc", action="store_true", help="Expose velocity and interpolation phase"
    )
    p.add_argument(
        "--layered", action="store_true", help="Add moving transmissive surfaces"
    )
    p.add_argument("--quiet", action="store_true")
    p.add_argument(
        "--stable", action="store_true", help="Emphasize paired noise and stability"
    )
    p.add_argument("--batch", type=int, default=6)
    p.add_argument("--length", type=int, default=12)
    p.add_argument("--size", type=int, default=96)
    p.add_argument("--steps", type=int, default=2400)
    p.add_argument("--interval", type=int, default=400)
    p.add_argument("--lr", type=float, default=0.0016)
    p.add_argument("--seed", type=int, default=1212)
    p.add_argument("--limit", type=int, help="Use a prefix of training IDs for a pilot")
    p.add_argument("--resume", type=Path)
    main(p.parse_args())
