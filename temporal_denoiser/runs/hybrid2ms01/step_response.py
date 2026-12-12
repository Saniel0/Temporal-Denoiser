"""Measure lag after inserting and removing a local light change on real test frames."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from temporal_denoiser.model.temporal_filter import frame_scale
from temporal_denoiser.runs.hybrid2ms01.evaluate import (
    EXTRA_LABELS,
    GUIDES,
    RUN,
    relax_sequence,
    tensor,
)
from temporal_denoiser.runs.hybrid2ms01.model import load_model


def prediction(model, rgb, guides, scene, interval):
    if model is None:
        return tensor(relax_sequence(scene, rgb, interval), "cuda")
    v = tensor(rgb, "cuda")
    h = model.empty_state(v[:1])
    seq = []
    for i in range(len(v)):
        out, h = model(v[i : i + 1], *(g[i : i + 1] for g in guides), h)
        seq.append(out)
    return torch.cat(seq)


@torch.inference_mode()
def measure(weights, output, alternate=None):
    rows = []
    interval = slice(48, 80)
    models = {
        "ReLAX": None,
        "hybrid-noise": load_model(RUN / "noise_core_528.pt", half=True),
        "hybrid-memory": load_model(weights, half=True),
        **{
            name: load_model(path, half=True)
            for name, path in zip(EXTRA_LABELS, alternate or ())
        },
    }
    for scene in sorted(Path("data/test").glob("1[34]_*.npz")):
        with np.load(scene) as f:
            ref = tensor(f["reference"][interval], "cuda")
            guides = [tensor(f[k][interval], "cuda") for k in GUIDES]
            rays = f["samples_4spp"][interval]
            surface = torch.as_tensor(f["instance_id"][interval] != 0, device="cuda")
        scale = frame_scale(ref[:1]).clamp_min(1e-8)
        x = torch.linspace(-1, 1, ref.shape[-1], device="cuda")[None, None, None, :]
        gain = torch.exp2(-torch.tanh(5 * x))
        gain_np = gain[0].permute(1, 2, 0).cpu().numpy()
        direction = torch.log1p(ref * gain / scale) - torch.log1p(ref / scale)
        for spp in (1, 4):
            base = rays[:, :spp].mean(1, dtype="f4")
            step = base.copy()
            step[8:20] *= gain_np
            for name, model in models.items():
                diff = torch.log1p(
                    prediction(model, step, guides, scene, interval) / scale
                ) - torch.log1p(
                    prediction(model, base, guides, scene, interval) / scale
                )
                if diff[:8].abs().max() > 0.0005:
                    raise RuntimeError(
                        f"Unmatched warmup histories for {scene.stem} {name}"
                    )
                for label, region in (("lit", gain > 1.8), ("dimmed", gain < 0.56)):
                    mask = (
                        region * surface[:, None] * (ref.mean(1, True) > 0.05 * scale)
                    )
                    energy = (direction.square() * mask).sum((1, 2, 3))
                    if (energy <= 0).any():
                        raise ValueError(
                            f"No measurable reference change in {scene.stem} {label}"
                        )
                    # Response 1 is the full requested change. After removal the target is 0.
                    response = (diff * direction * mask).sum((1, 2, 3)) / energy
                    for i, value in enumerate(response.tolist()):
                        rows.append(
                            {
                                "scene": scene.stem,
                                "spp": spp,
                                "model": name,
                                "region": label,
                                "frame": 48 + i,
                                "active": int(8 <= i < 20),
                                "response": value,
                            }
                        )
        print("measured light steps", scene.stem, flush=True)
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("--out", type=Path, default=RUN / "memory_response.csv")
    p.add_argument("--alternate", type=Path, nargs="+")
    args = p.parse_args()
    measure(args.weights, args.out, args.alternate)
