"""Signed contrast, residual and instability on the 22 validation windows."""

import argparse
import csv
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from rill.model import load
from rill.studies.regions import blur
from rill.train import ROOT, SPLIT, frame_scale, read, reprojection, rollout, views


def scores(target, draws, flow):
    """Log intensity T,H,W and 2,T,H,W. Omit four warm-up frames and crop borders."""

    def band(x):
        return blur(x, 3) - blur(x, 11)

    t = band(target)
    a, b = [band(x) for x in draws]
    avg = (a + b) * 0.5
    support = t.abs() >= 0.04
    support[:4] = False
    support[:, :6] = support[:, -6:] = False
    support[:, :, :6] = support[:, :, -6:] = False
    if not torch.isfinite(target).all() or not torch.isfinite(draws).all():
        raise ValueError("Nonfinite target or denoised frame")
    if not support.any():
        # An empty mask has no transfer ratio. Preserve the clip in the table.
        return {
            "pixels": 0,
            "gain": None,
            "error": None,
            "residual": None,
            "random": None,
            "jitter": None,
        }
    ref = t[support]
    gain = (ref * avg[support]).sum() / ref.square().sum()
    diff = avg - t
    grid, valid = reprojection(flow[1:])
    prev = F.grid_sample(diff[:-1, None], grid, align_corners=False)[:, 0]
    tracks = support[1:] & valid[:, 0]
    return {
        "pixels": int(support.sum()),
        "gain": float(gain),
        "error": float(diff[support].square().mean().sqrt()),
        "residual": float((avg[support] - gain * ref).square().mean().sqrt()),
        "random": float((0.5 * (a - b)[support].square().mean()).sqrt()),
        "jitter": float((diff[1:] - prev)[tracks].abs().mean())
        if tracks.any()
        else None,
    }


@torch.inference_mode()
def measure(weights):
    nets = {p.stem: load(p, "cuda", True) for p in weights}
    if len(nets) != len(weights):
        raise ValueError("Repeated model name")
    split = json.loads(SPLIT.read_text())
    for scene in split["validation"]:
        x, ref = views(read(ROOT / "validation" / f"{scene}_1.npz")[None].cuda(), False)
        scale = frame_scale(ref[:, 0]).clamp_min(1e-6)
        target = torch.log1p(ref[0] / scale).mean(1)
        for label, net in nets.items():
            draws = torch.log1p(rollout(net, x) / scale).mean(2)
            result = scores(target, draws, x[0, :, -2:])
            yield {"scene": scene, "model": label, **result}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("weights", nargs="+", type=Path)
    args = p.parse_args()
    rows = list(measure(args.weights))
    with args.out.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
