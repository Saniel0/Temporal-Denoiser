"""Cross-sections through isolated moving material boundaries in Mirror Gallery."""

import argparse
from pathlib import Path

import numpy as np
import torch

from rill.studies.regions import save
from rill.studies.rings import (
    DLSSRayReconstruction,
    NRDRelaxDenoiser,
    frame_scale,
    load,
    predict,
    tensor,
)
from src.data.dataset import load_sequence_npz


def shape(profile, sign):
    gradient = np.diff(profile, axis=1) * sign[:, None]
    start = gradient.clip(min=0)
    size = start.sum(1)
    weights = start / np.maximum(size[:, None], 1e-7)
    offsets = np.arange(-3, 4)
    center = weights @ offsets
    width = np.sqrt((weights * (offsets - center[:, None]) ** 2).sum(1))
    return center, width, gradient[:, 2:5].sum(1), gradient[:, 3], size


def tracks(rough, motion, truth):
    # Gather both horizontal and vertical steps, from outside toward the material.
    ring = np.abs(rough - 0.24) < 0.0006
    sections = []
    for axis in (1, 2):
        switch = np.diff(ring, axis=axis)
        t, y, x = np.where(switch)
        good = (
            (t >= 72)
            & (t <= 85)
            & (x >= 4)
            & (y >= 4)
            & (x < ring.shape[2] - 5)
            & (y < ring.shape[1] - 5)
        )
        t, y, x = [k[good] for k in (t, y, x)]
        direction = np.where(ring[t, y, x], -1, 1)
        y += (direction > 0) * (axis == 1)
        x += (direction > 0) * (axis == 2)
        step = direction[:, None] * np.arange(-4, 4)
        yi = y[:, None] + (axis == 1) * step
        xi = x[:, None] + (axis == 2) * step
        samples = t[:, None], yi, xi
        mono = truth[samples]
        d = mono[:, 4:].mean(1) - mono[:, :4].mean(1)
        sign = np.sign(d)
        center, width, step3, step1, _ = shape(mono, sign)
        clean = (ring[samples] == (np.arange(8) >= 4)).all(1)
        good = (
            clean
            & (abs(d) > 0.20)
            & (step1 > 0.32 * abs(d))
            & (step3 > 0.70 * abs(d))
            & (abs(center) < 0.60)
            & (width < 1.42)
        )
        good &= abs(motion[t, y, x]).max(1) > 0.05
        t, y, x, direction, yi, xi, center, width, step3, step1, sign = [
            k[good]
            for k in (t, y, x, direction, yi, xi, center, width, step3, step1, sign)
        ]
        # Match the first inside pixel to the nearest previous boundary of
        # the same orientation. Require the previous step to be visible too.
        indices = np.full(ring.shape, -1, dtype=np.int32)
        indices[t, y, x] = np.arange(len(t))
        prev = motion[t, y, x] + np.stack([x, y], 1)
        best = np.full_like(t, -1)
        threshold = np.full(len(t), 1.5**2)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                xx, yy = (np.rint(prev).astype(int) + (dx, dy)).T
                ix = indices[
                    t - 1, yy.clip(0, ring.shape[1] - 1), xx.clip(0, ring.shape[2] - 1)
                ]
                dist = (prev[:, 0] - xx) ** 2 + (prev[:, 1] - yy) ** 2
                ok = (
                    (ix >= 0)
                    & (sign[ix] == sign)
                    & (direction[ix] == direction)
                    & (dist < threshold)
                )
                best[ok], threshold[ok] = ix[ok], dist[ok]
        sections.append(
            ((t[:, None], yi, xi), sign, center, width, step3, step1, best, t >= 73)
        )
    return sections


def profile_scores(sections, image):
    measure = []
    for samples, sign, target, ref_width, ref_step, ref1, best, use in sections:
        center, width, d, one, size = shape(image[samples], sign)
        error = center - target
        # Count missing or reversed edges even though position is undefined.
        seen = (d > 0.2 * ref_step) & (size > 1e-6)
        valid = use & seen
        paired = (best >= 0) & valid & seen[best]
        measure.append(
            (
                seen[use],
                abs(error[valid]),
                width[valid],
                ref_width[valid],
                d[use],
                ref_step[use],
                one[use],
                ref1[use],
                abs(error[paired] - error[best[paired]]),
            )
        )
    return measure


def aggregate(records):
    ok, offset, width, ref_width, d, ref, one, ref1, move = [
        np.concatenate(values) for values in zip(*records)
    ]
    if min(len(offset), len(move)) < 100:
        raise ValueError("Insufficient supported edge profiles")
    return {
        "profiles_per_draw": len(ok) // 2,
        "lost": 1 - ok.mean(),
        "offset_px": offset.mean(),
        "width_px": width.mean(),
        "reference_width_px": ref_width.mean(),
        "step3": d.sum() / ref.sum(),
        "step1": one.sum() / ref1.sum(),
        "paired": len(move),
        "wander_px": move.mean(),
        "wander95_px": np.quantile(move, 0.95),
    }


@torch.inference_mode()
def measure(seq, second, weights, controls):
    r = tensor(seq["reference"], "cpu")
    scale = frame_scale(r[:1])

    def mono(x):
        return torch.log1p(x / scale).mean(1).numpy()

    target = mono(r)
    sections = tracks(seq["roughness"].astype("f4"), seq["motion_vectors"], target)
    methods = {}
    if controls:
        methods["reference"] = lambda s: target
        for key, model in [
            ("RR", DLSSRayReconstruction()),
            ("ReLAX", NRDRelaxDenoiser()),
        ]:
            methods[key] = lambda s, net=model: mono(
                tensor(net.denoise_sequence(s), "cpu")
            )
    for path in weights:
        methods[path.stem] = lambda s, p=path: mono(
            predict(load(p, "cuda", True), s).cpu()
        )
    for name, run in methods.items():
        records = []
        for color in (seq["color"], second):
            records.extend(profile_scores(sections, run({**seq, "color": color})))
        row = {"model": name, **aggregate(records)}
        print(name, *[round(float(v), 4) for v in list(row.values())[1:]], flush=True)
        yield row


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("weights", nargs="+", type=Path)
    p.add_argument("--controls", action="store_true")
    args = p.parse_args()
    raw = load_sequence_npz(next(Path("data/test").glob("13_*.npz")), spp=1)
    seq = {
        k: v[:86].copy()
        if isinstance(v, np.ndarray) and v.ndim and len(v) == 120
        else v
        for k, v in raw.items()
        if k != "samples_4spp"
    }
    second = raw["samples_4spp"][:86, 1].astype("f4")
    del raw
    save(args.out, measure(seq, second, args.weights, args.controls))
