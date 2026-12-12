"""Measure geometric exposure estimation on sparse noisy samples and equal-area clean means."""

import argparse
import csv
from pathlib import Path

import torch
import torch.nn.functional as F

from rill.controls import checked_cache
from rill.evaluate import frame_scale, tensor


@torch.inference_mode()
def measure(seq):
    x = tensor(seq["color"], "cuda")
    y = tensor(seq["reference"], "cuda")
    truth = frame_scale(y).flatten().clamp_min(1e-8)
    for k in (1, 2, 4, 8, 16):

        def level(a, k=k):
            b = F.avg_pool2d(a, k, k) if k > 1 else a
            return frame_scale(b).flatten().clamp_min(1e-8)

        now = level(x)
        ref = level(y)
        ratio = (now / truth).log2()
        yield {
            "side": k,
            "ratio_to_native_ref": float((now / truth).median()),
            "ratio_to_pooled_ref": float((now / ref).median()),
            "abs_stops": float(ratio.abs().mean()),
            "delta_stops": float(ratio.diff().abs().mean()),
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    with args.out.open("w", newline="") as f:
        writer = None
        for path in sorted(args.cache.glob("*.npz")):
            with checked_cache(path) as a:
                for values in measure(a):
                    row = {"scene": path.stem, **values}
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=row)
                        writer.writeheader()
                    writer.writerow(row)
            f.flush()
