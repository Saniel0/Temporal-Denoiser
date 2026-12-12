"""Evaluate motion transfer on the four recaptured validation clips after selection."""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from rill.datasets.rigid_clips import clips
from rill.evaluate import frame_scale, predict, reprojection, tensor, warp
from rill.model import load
from rill.studies.regions import save
from src.rendering.renderer import project_world_points


def active(seq):
    # Independent screen-space motion, determined from the corrected geometry.
    ids = seq["instance_id"]
    flow = seq["motion_vectors"]
    _, h, w = ids.shape
    yy, xx = np.indices((h, w)) + 0.5
    result = np.zeros_like(ids, dtype=bool)
    for t in range(8, len(ids)):
        world = seq["position"][t].reshape(-1, 3)
        inv = np.linalg.inv(seq["c2w"][t - 1].astype("f8"))
        x, y, _ = project_world_points(world, inv, seq["x_fov"].item(), w, h)
        camera = np.stack([x.reshape(h, w) - xx, y.reshape(h, w) - yy], -1)
        result[t] = (ids[t] != 0) & (abs(camera - flow[t]).max(-1) > 0.25)
    return torch.from_numpy(result)


def scores(target, draws, seq):
    ids = torch.from_numpy(seq["instance_id"].astype("i4"))
    moving = active(seq)

    def gradients(img):
        selected = []
        for axis in (1, 2):
            lo = [slice(None)] * 3
            hi = lo.copy()
            lo[axis], hi[axis] = slice(None, -1), slice(1, None)
            i, j = tuple(lo), tuple(hi)
            keep = (
                (ids[i] != ids[j])
                & (moving[i] | moving[j])
                & ((target[j] - target[i]).abs() > 0.15)
            )
            selected.append((img[j] - img[i])[keep])
        return torch.cat(selected)

    ref = gradients(target)
    pred = torch.stack([gradients(x) for x in draws])
    xy, valid = reprojection(tensor(seq["motion_vectors"][1:], "cpu"))
    z = ids.float()[:, None]
    edge = (F.max_pool2d(z, 5, 1, 2) != -F.max_pool2d(-z, 5, 1, 2))[:, 0]
    track = (
        edge[1:] & moving[1:] & valid[:, 0] & ~torch.from_numpy(seq["disocclusion"][1:])
    )

    def residual(x):
        e = x - target
        return (e[1:] - warp(e[:-1, None], xy)[:, 0])[track]

    a, b = map(residual, draws)
    result = {
        "cuts": ref.numel(),
        "tracks": a.numel(),
        "transfer": None,
        "lost": None,
        "step_mae": None,
        "track_mae": None,
        "random_rms": None,
    }
    if ref.numel():
        result.update(
            transfer=float((pred * ref).mean() / ref.square().mean()),
            lost=float(((pred / ref) < 0.25).float().mean()),
            step_mae=float((pred - ref).abs().mean()),
        )
    if a.numel():
        result.update(
            track_mae=float((a.abs() + b.abs()).mean() * 0.5),
            random_rms=float((0.5 * (a - b).square().mean()).sqrt()),
        )
    return result


@torch.inference_mode()
def measure(paths):
    models = {p.stem: load(p, "cuda", True) for p in paths}
    for path in clips("validation"):
        with np.load(path) as a:
            seq = {k: a[k] for k in a.files if k not in ("info", "color_4spp_qmc")}
        r = tensor(seq["reference"], "cpu")
        unit = frame_scale(r[:1])

        def mono(img, scale=unit):
            return torch.log1p(img / scale).mean(1)

        ref = mono(r)
        for name, model in models.items():
            draws = [
                mono(predict(model, {**seq, "color": seq["samples_8spp"][:, i]}).cpu())
                for i in [0, 1]
            ]
            yield {"clip": path.stem, "model": name, **scores(ref, draws, seq)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("weights", nargs="+", type=Path)
    args = p.parse_args()
    save(args.out, measure(args.weights))
