"""Look for signed ghosts and lag inside the stationary reflectors of Mirror Gallery."""

import argparse
import csv
from pathlib import Path

import torch
import torch.nn.functional as F

from rill.controls import checked_cache
from rill.evaluate import frame_scale, predict, tensor
from rill.model import load


def mean(x):
    return F.avg_pool2d(x, 3, 1, 1, count_include_pad=False)


def pool(x):
    return F.max_pool2d(x, 5, 1, 2)


def prompt_response(ref, pred, mask, k):
    """Lag projection is exact for a linearly changing signal delayed by k frames."""
    delta = (ref[: -2 * k] - ref[2 * k :]) * 0.5
    error = pred[k:-k] - ref[k:-k]
    active = mask[: -2 * k] & mask[k:-k] & mask[2 * k :] & (delta.abs() > 0.10)
    norm = (delta.square() * active).sum()
    return float(k * (error * delta * active).sum() / norm.clamp_min(1e-8)), int(
        active.sum()
    )


def residue(ref, pred, mask, k):
    # A previous reflected edge moved out of a patch of the mirror.
    # Require flatness at the new location and little further change up to t+2.
    old = ref[: -k - 2]
    current = ref[k:-2]
    difference = old - current
    spread = pool(ref) + pool(-ref)
    valid = (
        mask[: -k - 2]
        & mask[k:-2]
        & mask[k + 2 :]
        & (spread[: -k - 2] > 0.18)
        & (spread[k:-2] < 0.085)
        & (difference.abs() > 0.18)
        & ((ref[k + 2 :] - current).abs() < 0.065)
    )
    error = pred[k:-2] - current
    count = int(valid.sum())
    if count < 64:
        return None, count
    return float(
        (valid * error * difference).sum() / (valid * difference.square()).sum()
    ), count


@torch.inference_mode()
def measure(seq, nets):
    r = tensor(seq["reference"], "cuda")
    scale = frame_scale(r[:1]).clamp_min(1e-8)

    def mono(y):
        return mean(torch.log1p(y / scale).mean(1, True))

    ref = mono(r)
    rough = tensor(seq["roughness"], "cuda")
    assert rough.ndim == 4 and rough.shape[1] == 1
    motion = tensor(seq["motion_vectors"], "cuda")
    fixed = motion.abs().amax(1, True) < 0.01
    fixed[0] = True
    mirrors = torch.where(rough < 0.08, rough, torch.zeros_like(rough))
    # Keep only neighborhoods lying entirely inside the same panel.
    mask = (mirrors > 0) & fixed & (pool(mirrors) + pool(-mirrors) < 0.0001)
    for name in [*nets, "RR", "ReLAX", "reference"]:
        p = mono(
            predict(nets[name], seq) if name in nets else tensor(seq[name], "cuda")
        )
        for k in (2, 4, 8):
            lag, count = prompt_response(ref, p, mask, k)
            trail, n = residue(ref, p, mask, k)
            ahead, m = residue(ref.flip(0), p.flip(0), mask.flip(0), k)
            yield {
                "model": name,
                "offset": k,
                "lag_frames": lag,
                "changing": count,
                "trail": trail,
                "vacated": n,
                "pre_echo": ahead,
                "approaching": m,
            }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("weights", type=Path, nargs="+")
    args = p.parse_args()
    with checked_cache(next(args.cache.glob("13_*.npz"))) as a:
        seq = {key: a[key][:40].copy() for key in a.files}
    rows = list(
        measure(seq, {path.stem: load(path, "cuda", True) for path in args.weights})
    )
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        if row["offset"] == 4:
            print(row)
