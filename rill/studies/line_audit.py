"""Count coherent reference lines and available evidence on training and test clips."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from rill.evaluate import frame_scale
from rill.studies.resolution import samples


def count(reference, color, albedo, normal):
    """Same signed line selector as resolution.py. All inputs are THWC."""
    unit = frame_scale(reference[:1].movedim(-1, 1)).clamp_min(1e-8).item()
    ref, ray = (torch.log1p(x / unit).mean(-1) for x in (reference, color))
    ref, ray, albedo, normal = [x[1:] for x in (ref, ray, albedo, normal)]
    stats = {
        "pixels": ref.numel(),
        "sites": 0,
        "guided": 0,
        "visible": 0,
        "visible_alone": 0,
        "close": 0,
        "close_alone": 0,
    }
    for axis, _, (indices, _) in samples(ref):

        def peak(x, axis=axis, indices=indices):
            image = x.transpose(axis, 2)
            t, v, u = indices
            return image[t, v, u + 3] - 0.5 * (image[t, v, u + 1] + image[t, v, u + 5])

        prominence = peak(ref)
        ratio = peak(ray) / prominence
        guided = (peak(albedo).abs().amax(-1) > 0.05) | (
            peak(normal).norm(dim=-1) > 0.1
        )
        visible = ratio > 0.5
        close = visible & (ratio < 1.5)
        stats["sites"] += len(ratio)
        stats["guided"] += int(guided.sum())
        stats["visible"] += int(visible.sum())
        stats["visible_alone"] += int((visible & ~guided).sum())
        stats["close"] += int(close.sum())
        stats["close_alone"] += int((close & ~guided).sum())
    return stats


def measure(train, test):
    # Include frame zero only for scale normalization, as in resolution.py.
    for file in sorted(train.glob("*.npy")):
        clips = np.load(file, mmap_mode="r")
        for i, clip in enumerate(clips):
            y = torch.from_numpy(clip[[0, 7, 15, 23, 31]].astype("f4"))
            yield dict(
                split="train",
                clip=file.stem,
                crop=i,
                **count(y[..., 24:27], y[..., :3], y[..., 27:30], y[..., 30:33]),
            )
    for file in sorted(test.glob("*.npz")):
        with np.load(file) as s:
            data = [
                torch.from_numpy(s[k][[0, *range(7, 120, 8)]].astype("f4"))
                for k in ("reference", "color", "albedo", "normal")
            ]
        yield dict(split="test", clip=file.stem, crop=0, **count(*data))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("train", "test", "output"):
        p.add_argument(field, type=Path)
    args = p.parse_args()
    torch.set_num_threads(3)
    with args.output.open("w", newline="") as stream:
        for i, row in enumerate(measure(args.train, args.test)):
            if not i:
                writer = csv.DictWriter(stream, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            if (i + 1) % 64 == 0:
                stream.flush()
                print(i + 1, flush=True)
