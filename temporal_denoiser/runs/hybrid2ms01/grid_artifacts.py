"""Measure reference-relative tile seams and sensitivity to a one-pixel image shift."""

import argparse
import csv
import json
from pathlib import Path

import torch

from temporal_denoiser.model.temporal_filter import frame_scale
from temporal_denoiser.runs.hybrid2ms01.model import load_model, luma
from temporal_denoiser.runs.hybrid2ms01.train import RUN, denoise
from temporal_denoiser.scripts.prepare_paired_clips import ROOT, SPLIT
from temporal_denoiser.scripts.train_paired_temporal import load_pair


def seam_error(image, reference, period):
    # The crop starts at 48, divisible by both candidate grid periods.
    sides = image.new_zeros(2)
    counts = torch.zeros_like(sides)
    for axis in (-1, -2):
        dr = reference.diff(dim=axis)
        error = (image.diff(dim=axis) - dr).abs()
        weight = 1 / (1 + (dr / 0.025).square())
        index = torch.arange(1, image.shape[axis], device=image.device)
        boundary = index.remainder(period) == 0
        if axis == -2:
            boundary = boundary[:, None]
        for j, mask in enumerate((boundary, ~boundary)):
            w = weight * mask
            sides[j] += (w * error).sum()
            counts[j] += w.sum()
    outer, inner = (sides / counts.clamp_min(1)).tolist()
    return outer, inner, outer / max(inner, 1.0e-10)


@torch.inference_mode()
def measure(weights, output):
    models = {p.stem: load_model(p, half=True) for p in weights}
    rows = []
    for name in json.loads(SPLIT.read_text())["validation"]:
        for spp in (1, 4):
            frames, ref = load_pair(ROOT / "validation" / (name + "_1.npz"), spp)
            v = frames[:1]
            shifted = torch.roll(v, (1, 1), (-2, -1))
            batch = torch.cat((v, shifted))
            scale = frame_scale(ref[:1])
            r = luma(torch.log1p(ref / scale))[4:, :, 48:-48, 48:-48]
            for label, model in models.items():
                a, b = torch.log1p(denoise(model, batch) / scale).unbind()
                aligned = torch.roll(b, (-1, -1), (-2, -1))
                gap = (a - aligned).abs()[4:, :, 48:-48, 48:-48].mean().item()
                p = luma(a)[4:, :, 48:-48, 48:-48]
                row = {"sequence": name, "spp": spp, "model": label, "shift_l1": gap}
                for period in (3, 4):
                    outer, inner, ratio = seam_error(p, r, period)
                    row.update(
                        {
                            f"seam_{period}": outer,
                            f"interior_{period}": inner,
                            f"ratio_{period}": ratio,
                        }
                    )
                rows.append(row)
    with output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path, nargs="+")
    p.add_argument("--out", type=Path, default=RUN / "memory_grid.csv")
    args = p.parse_args()
    measure(args.weights, args.out)
