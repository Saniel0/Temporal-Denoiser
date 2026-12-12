"""Noise, detail, and motion ablations on the held-out 22 windows only."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from rill.model import load
from rill.train import (
    CHANNELS,
    ROOT,
    SPLIT,
    frame_scale,
    objectives,
    read,
    rollout,
    views,
)
from temporal_denoiser.runs.hybrid2ms01.evaluate import RUN
from temporal_denoiser.runs.hybrid2ms01.model import load_model
from temporal_denoiser.runs.hybrid2ms01.noise import NOISE_FIELDS, noise_terms
from temporal_denoiser.runs.hybrid2ms01.sharpness import edge_metrics


@torch.inference_mode()
def measure(net, frames, ref, mode):
    x = frames
    if mode == "reset":
        all_frames = x.flatten(0, 1)
        out = net(*all_frames.split(CHANNELS, 1), net.empty_state(all_frames))[0]
        y = out.view(2, 16, 3, 192, 192)
    elif mode in ("no_recall", "tie_slow"):
        state = net.empty_state(x[:, 0])
        out = []
        for frame in x.unbind(1):
            output, state = net(*frame.split(CHANNELS, 1), state)
            if mode == "tie_slow":
                state[:, 6:9].copy_(state[:, :3])
            elif (
                getattr(net, "config", {}).get("tide")
                or getattr(net, "tag", None) is not None
                or getattr(net, "correspondence", None) is not None
            ):
                state[:, 5:6].zero_()
            else:
                state[:, 5:].zero_()
            out.append(output)
        y = torch.stack(out, 1)
    else:
        if mode == "no_motion":
            x = x.clone()
            x[:, :, -2:].zero_()
        y = rollout(net, x)
    assert y.isfinite().all()
    scale = frame_scale(ref[:, 0]).clamp_min(1e-6)
    p = (y / scale).log1p()
    target = (ref[0] / scale).log1p()
    cost = objectives(y, ref, frames[:1, :, -2:])
    stats = dict(zip(NOISE_FIELDS, noise_terms(p, target).tolist()))
    stats.update(edge_metrics(p, target))
    stats.update(tracked=float(cost[-1]), photo=float(cost[0]))
    # Stride one has no interior points to compare with a tile boundary.
    if net.s == 1:
        stats["seam_ratio"] = None
        return stats
    # Periodic gradient error, at the architecture stride.
    err = p.mean(2) - target.mean(1)
    ratios = []
    for axis in (2, 3):
        g = err.diff(dim=axis).abs().movedim(axis, -1)
        at = torch.arange(1, g.shape[-1] + 1, device=g.device) % net.s == 0
        ratios.append(g[..., at].mean() / g[..., ~at].mean().clamp_min(1.0e-8))
    stats["seam_ratio"] = float(torch.stack(ratios).mean())
    return stats


def main(args):
    nets = {}
    for path in args.weights:
        name = path.parent.name if path.stem in ("best", "last") else path.stem
        if name in nets:
            raise ValueError(f"Duplicate validation label {name}")
        nets[name] = load(path, "cuda", True)
    if args.compact:
        net = load_model(RUN / "memory_phase4_compact_792.pt", half=True)
        net.s = net.tile
        nets["compact792"] = net
    rows = []
    for i in json.loads(SPLIT.read_text())["validation"]:
        x, ref = views(read(ROOT / "validation" / f"{i}_1.npz")[None].cuda(), False)
        for k, m in nets.items():
            modes = (
                ("normal", "reset", "no_motion")
                if args.ablate and k != "compact792"
                else ("normal",)
            )
            if args.ablate and getattr(m, "recall", False):
                modes = (*modes, "no_recall")
            if args.ablate and getattr(m, "config", {}).get("tide"):
                modes = (*modes, "tie_slow")
            for mode in modes:
                stats = measure(m, x, ref, mode)
                rows.append(dict(scene=i, model=k, mode=mode, **stats))
    with args.out.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for k, mode in sorted({(r["model"], r["mode"]) for r in rows}):
        matched = [r for r in rows if r["model"] == k and r["mode"] == mode]
        print(
            k,
            mode,
            {
                s: round(float(np.mean([r[s] for r in matched])), 5)
                if matched[0][s] is not None
                else None
                for s in stats
            },
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--ablate", action="store_true")
    p.add_argument("--compact", action="store_true")
    main(p.parse_args())
