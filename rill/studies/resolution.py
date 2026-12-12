"""Measure reference-aligned step widths and thin-line contrast in motion."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from rill.controls import checked_cache
from rill.evaluate import frame_scale, predict, tensor
from rill.model import load

# Frame 79, top left corner of each 192 px native crop.
CROPS = {13: (128, 124), 14: (54, 59), 15: (149, 320), 16: (244, 214)}


def samples(y):
    """Select coherent, isolated structures from reference log intensity alone."""
    for axis in (1, 2):
        a = y.movedim(axis, -1)

        def coherent(x):
            neighbor = x[:, 1:] * x[:, :-1] > 0
            return ((neighbor[:, 1:] | neighbor[:, :-1]) & (x[:, 1:-1] != 0)).nonzero(
                as_tuple=True
            )

        def gather(mask, n):
            t, v, u = coherent(mask)
            return (t, v + 1, u), n

        # A step falls between the two middle pixels in a 12-pixel row.
        r = a.unfold(-1, 12, 1)
        lo, hi = r[..., :4], r[..., -4:]
        delta = hi.mean(-1) - lo.mean(-1)
        d = delta.abs()
        isolated = (lo.amax(-1) - lo.amin(-1) < 0.16 * d) & (
            hi.amax(-1) - hi.amin(-1) < 0.16 * d
        )
        center = (r[..., 6] - r[..., 5]) * delta.sign()
        steps = gather(delta * (isolated & (center > 0.6 * d) & (d > 0.25)), 12)

        # A one-pixel ridge or valley, with similar levels on both sides.
        r = a.unfold(-1, 7, 1)
        delta = r[..., 3] - (r[..., 1] + r[..., 5]) / 2
        sides = r[..., [0, 1, 2, 4, 5, 6]]
        flat = sides.amax(-1) - sides.amin(-1) < 0.45 * delta.abs()
        lines = gather(delta * (flat & (delta.abs() > 0.2)), 7)
        yield axis, steps, lines


def width(profile):
    """10–90 rise distance in pixels on the mean oriented edge."""
    a, b = profile[:2].mean(), profile[-2:].mean()
    if b - a < 1e-6:
        return None
    curve = np.maximum.accumulate((profile - a) / (b - a))
    lo, hi = np.interp([0.1, 0.9], curve, np.arange(len(curve)))
    return float(hi - lo)


def resolution(ref, predictions, minimum=64):
    selectors = list(samples(ref))

    def gather(y, kind):
        data = []
        for axis, *masks in selectors:
            indices, size = masks[kind]
            data.append(y.movedim(axis, -1).unfold(-1, size, 1)[indices])
        return torch.cat(data)

    def peak(line):
        return line[:, 3] - (line[:, 1] + line[:, 5]) / 2

    step = gather(ref, 0)
    direction = (step[:, 6] - step[:, 5]).sign()
    prominence = peak(gather(ref, 1))

    # Compare only adjacent sites on the same reference ridge/valley.
    # Clipping each site at one prevents bright isolated spikes compensating
    # for neighboring holes. A perfect response has pair coverage one.
    def pairs():
        offset = 0
        left = []
        right = []
        for axis, _, (indices, n) in selectors:
            t, v, u = indices
            stride = ref.movedim(axis, -1).shape[-1] - n + 1
            key = (t * ref.movedim(axis, -1).shape[1] + v) * stride + u
            if len(key):
                other = torch.searchsorted(key, key + stride).clamp_max(len(key) - 1)
                ok = (key[other] == key + stride) & (
                    prominence[offset + other] * prominence[offset : offset + len(key)]
                    > 0
                )
                left.append(ok.nonzero().flatten() + offset)
                right.append(other[ok] + offset)
            offset += len(key)
        if not left:
            empty = ref.new_empty(0, dtype=torch.long)
            return empty, empty
        return torch.cat(left), torch.cat(right)

    left, right = pairs()
    for label, y in predictions.items():
        stats = {
            "model": label,
            "edges": len(step),
            "lines": len(prominence),
            "width_px": None,
            "step_transfer": None,
            "line_transfer": None,
            "line_pairs": len(left),
            "pair_coverage": None,
        }
        if len(step) >= minimum:
            profile = (gather(y, 0) * direction[:, None]).mean(0)
            stats.update(
                width_px=width(profile.cpu().numpy()),
                step_transfer=float(
                    (profile[6] - profile[5]) / (step[:, 6] - step[:, 5]).abs().mean()
                ),
            )
        if len(prominence) >= minimum:
            response = peak(gather(y, 1))
            stats["line_transfer"] = float(
                (response * prominence.sign()).sum() / prominence.abs().sum()
            )
            if len(left) >= minimum:
                ratio = (response / prominence).clamp(0, 1)
                stats["pair_coverage"] = float(
                    torch.minimum(ratio[left], ratio[right]).mean()
                )
        yield stats


def plate(crops, path):
    canvas = Image.new("RGB", (192 * len(crops), 216), "#142029")
    draw = ImageDraw.Draw(canvas)
    for i, (name, image) in enumerate(crops.items()):
        draw.text((i * 192 + 8, 5), name, fill="white")
        canvas.paste(Image.fromarray(image), (i * 192, 24))
    canvas.save(path)


@torch.inference_mode()
def inspect(path, nets, out):
    from src.metrics.evaluator import auto_exposure_for_reference, hdr_to_srgb

    i = int(path.name[:2])
    with checked_cache(path) as a:
        seq = {key: a[key] for key in a.files}
    exposure = auto_exposure_for_reference(seq["reference"].astype("f4"))
    unit = frame_scale(tensor(seq["reference"][:1], "cuda")).clamp_min(1e-8)
    values, crops = {}, {}

    def add(name, rgb):
        values[name] = torch.log1p(rgb[7::8] / unit).mean(1)
        if i in CROPS:
            x, y = CROPS[i]
            im = rgb[79, :, y : y + 192, x : x + 192].permute(1, 2, 0).cpu().numpy()
            crops[name] = np.rint(255 * hdr_to_srgb(im, exposure)).astype("u1")

    for name, net in nets.items():
        add(name, predict(net, seq))
    for name in ("ReLAX", "RR", "reference"):
        add(name, tensor(seq[name], "cuda"))
    if crops:
        plate(crops, out / f"crop{i}.png")
    for row in resolution(values["reference"], values):
        yield dict(scene=i, **row)


def main(args):
    nets = {path.stem: load(path, "cuda", True) for path in args.weights}
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / "resolution.csv").open("w", newline="") as stream:
        writer = None
        for path in sorted(args.cache.glob("*.npz")):
            if int(path.name[:2]) < args.start:
                continue
            for row in inspect(path, nets, args.out):
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
            print(path.stem, flush=True)
            stream.flush()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("weights", type=Path, nargs="+")
    p.add_argument("--start", type=int, default=1)
    main(p.parse_args())
