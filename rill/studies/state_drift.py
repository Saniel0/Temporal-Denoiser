"""Audit long recurrent rollouts with isolated state interventions on Lightwell."""

import argparse
from pathlib import Path

import numpy as np
import torch

from rill.controls import checked_cache
from rill.evaluate import GUIDES, frame_scale, tensor
from rill.model import load
from rill.studies.regions import save


@torch.inference_mode()
def run(cache, weights):
    with checked_cache(next(cache.glob("14_*.npz"))) as f:
        inputs = [tensor(f[k], "cuda") for k in ("color", *GUIDES)]
        target = tensor(f["reference"], "cuda")
    scale = frame_scale(target[:1])
    mask = (inputs[4] - 0.105).abs() < 0.0006

    def glass(x):
        return (x.mean(1, keepdim=True) * mask).sum((1, 2, 3)) / mask.sum(
            (1, 2, 3)
        ).clamp_min(1)

    base = glass(torch.log1p(target / scale))
    for p in weights:
        if p.stem == "tide" or p.stem == "haven":
            modes = ("normal", "float", "tie_slow", "no_hint", "reset_24")
        else:
            modes = ("normal",)
        for mode in modes:
            net = load(p, "cuda", mode != "float")
            state = net.empty_state(inputs[0][:1])
            rows = []
            for t, fields in enumerate(zip(*(x.split(1) for x in inputs))):
                if mode == "reset_24" and t % 24 == 0:
                    state.zero_()
                y, state = net(*fields, state)
                layers = [
                    y,
                    state[:, :3],
                    state[:, -3:] if state.shape[1] == 9 else state[:, :3],
                ]
                area = mask[t].expand_as(y)
                light = (torch.log1p(torch.cat(layers) / scale) * area).sum(
                    (1, 2, 3)
                ) / area.sum().clamp_min(1)
                rows.append(torch.cat((light - base[t], y.amax().reshape(1))))
                if mode == "tie_slow":
                    state[:, 6:].copy_(state[:, :3])
                if mode == "no_hint":
                    state[:, 5:6].zero_()
            arr = torch.stack(rows).cpu().numpy()
            if not np.isfinite(arr).all():
                raise FloatingPointError(mode)
            print(
                p.stem, mode, np.round(arr[[18, 36, 54, 72, 90, 119], 0], 3), flush=True
            )
            for i, (output, recent, old, peak) in enumerate(arr):
                yield {
                    "model": p.stem,
                    "mode": mode,
                    "frame": i,
                    "display_bias": output,
                    "recent_bias": recent,
                    "slow_bias": old,
                    "peak": peak,
                }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("weights", type=Path, nargs="+")
    args = p.parse_args()
    save(args.out, run(args.cache, args.weights))
