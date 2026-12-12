"""Measure edge contrast and sensitivity to independent inputs on the moving rings."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from rill.evaluate import frame_scale, predict, tensor
from rill.model import load
from rill.studies.regions import blur, dilate, save
from src.baselines.dlss_rr import DLSSRayReconstruction
from src.baselines.nrd_relax import NRDRelaxDenoiser
from src.data.dataset import load_sequence_npz
from temporal_denoiser.model.temporal_filter import reprojection


def ring_masks(roughness, motion, ref):
    ring = (roughness - 0.24).abs() < 0.0006
    mirror = (roughness > 0) & (roughness < 0.08)
    still = motion.abs().amax(1) < 0.01
    rim = dilate(ring, 2) & dilate(~ring, 2)
    # Use reference motion and geometry only. The first 40 frames hold the camera.
    change = (blur(ref, 3)[2:] - blur(ref, 3)[:-2]).abs()
    gradient = (ref - blur(ref, 5)).abs()
    internal = ~dilate(~(mirror & still), 3)
    moving = (gradient[1:-1] > 0.05) & (change > 0.08)
    return {
        "silhouette": rim[1:-1] & moving,
        "ring_inside": (~dilate(~ring, 2))[1:-1] & (change > 0.08),
        "reflection": internal[1:-1] & moving,
    }


def jitter(ref, a, b, flow, rough, active, trace=None):
    """Track only visible moving ring pixels, avoiding static background tracks."""
    grid, valid = reprojection(flow[1:-1])

    def previous(x):
        return F.grid_sample(x[:-2, None], grid, align_corners=False)[:, 0]

    ring = (rough - 0.24).abs() < 0.0006
    tracked = active & valid[:, 0] & ring[1:-1] & (previous(ring.float()) > 0.5)
    tracked &= flow[1:-1].abs().amax(1) > 0.05

    # Compute structural error before reprojection. This discounts actual
    # changes in subpixel coverage and highlights at a visible rim.
    def step(p):
        error = p - ref
        high = error - blur(error, 5)
        return (high[1:-1] - previous(high))[tracked]

    first, second = step(a), step(b)
    if first.numel() < 100:
        return {}
    values = torch.cat([first, second]).abs()
    if trace is not None:
        counts = tracked.flatten(1).sum(1).tolist()
        errors = (first.abs() + second.abs()) * 0.5
        trace.extend(
            round(float(x.mean()), 6) if x.numel() else None
            for x in errors.split(counts)
        )
    return {
        "tracks": first.numel(),
        "jitter": float(values.mean()),
        "jitter_p95": float(torch.quantile(values, 0.95)),
        "shared_rms": float((first * second).mean().clamp_min(0).sqrt()),
        "random_rms": float(((first - second).square().mean() * 0.5).sqrt()),
    }


@torch.inference_mode()
def measure(seq, second, weights, start=8, traces=None):
    r = tensor(seq["reference"], "cpu")
    scale = frame_scale(r[:1])

    def mono(x):
        return torch.log1p(x / scale).mean(1)

    target = mono(r)
    rough = torch.from_numpy(seq["roughness"]).float()
    flow = tensor(seq["motion_vectors"], "cpu")
    zones = ring_masks(rough, flow, target)

    def high(x):
        return (x - blur(x, 5))[1:-1]

    truth = high(target)
    for name in ["RR", "ReLAX", *weights]:
        if name in weights:
            model = load(weights[name], "cuda", True)

            def run(s, net=model):
                return mono(predict(net, s).cpu())
        else:
            denoiser = DLSSRayReconstruction() if name == "RR" else NRDRelaxDenoiser()

            def run(s, net=denoiser):
                return mono(tensor(net.denoise_sequence(s), "cpu"))

        a = run(seq)
        b = run(dict(seq, color=second))
        avg = (a + b) * 0.5
        pred = high(avg)
        err = avg - target
        for zone, m in zones.items():
            m[: start - 1] = False
            if int(m.sum()) < 100:
                # The moving-camera interval can have no stationary mirror.
                if zone == "reflection" and start > 8:
                    continue
                raise ValueError(zone)
            denom = truth[m].square().sum()
            gain = (pred[m] * truth[m]).sum() / denom
            residue = (pred[m] - gain * truth[m]).abs().mean()
            motion = {}
            if zone == "silhouette":
                trace = [] if traces is not None else None
                motion = jitter(target, a, b, flow, rough, m, trace)
                if traces is not None:
                    traces[name] = {"jitter": [None] + trace, "transfer": float(gain)}
            yield {
                "model": name,
                "region": zone,
                "pixels": int(m.sum()),
                "transfer": float(gain),
                "residual": float(residue),
                "seed_mae": float((a - b)[1:-1][m].abs().mean()),
                "seed_p95": float(torch.quantile((a - b)[1:-1][m].abs(), 0.95)),
                "change_error": float((err[1:-1] - err[:-2])[m].abs().mean()),
                **motion,
            }


def main(args):
    raw = load_sequence_npz(next(Path("data/test").glob("13_*.npz")), spp=1)
    start, stop = (73, 87) if args.pan else (8, 40)
    seq = {
        k: v[:stop].copy()
        if isinstance(v, np.ndarray) and v.ndim and len(v) == 120
        else v
        for k, v in raw.items()
        if k != "samples_4spp"
    }
    second = raw["samples_4spp"][:stop, 1].astype("f4")
    assert not np.array_equal(seq["color"], second)
    del raw
    traces = {} if args.pan else None
    save(
        args.out, measure(seq, second, {p.stem: p for p in args.weights}, start, traces)
    )
    if args.pan:
        args.out.with_suffix(".js").write_text(
            "window.ringStudy = " + json.dumps(traces, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("weights", nargs="+", type=Path)
    p.add_argument(
        "--pan", action="store_true", help="Score frames 73 to 85 after full warm-up"
    )
    main(p.parse_args())
