"""Log-chroma error and exposure drift of coarse patches against clean HDR."""

import argparse
import csv
from pathlib import Path

import torch
import torch.nn.functional as F

from rill.controls import checked_cache
from rill.evaluate import predict, tensor
from rill.model import load
from rill.train import frame_scale


def chroma_stats(rgb, ref):
    scale = frame_scale(ref[:1]).clamp_min(1e-8)

    def patches(x):
        return torch.log1p(F.avg_pool2d(x, 32, 32) / scale)

    target = patches(ref)
    pred = patches(rgb)
    error = pred - target
    offset = error.mean(1, keepdim=True)
    chroma = error - offset

    def magnitude(x):
        return (x - x.mean(1, keepdim=True)).abs().mean()

    return {
        "chroma_l1": float(chroma.abs().mean()),
        "brightness_l1": float(offset.abs().mean()),
        "signed_brightness": float(offset.mean()),
        "saturation_ratio": float(magnitude(pred) / magnitude(target).clamp_min(1e-6)),
        "chroma_tail": float(chroma[-24:].abs().mean()),
    }


@torch.inference_mode()
def main(args):
    nets = {p.stem: load(p, "cuda", True) for p in args.weights}
    with args.out.open("w", newline="") as f:
        writer = None
        for path in sorted(args.cache.glob("*.npz")):
            if int(path.name[:2]) < args.start:
                continue
            with checked_cache(path) as a:
                seq = {k: a[k] for k in a.files}
            r = tensor(seq["reference"], "cuda")
            for name in [*nets, "RR", "ReLAX"]:
                p = (
                    predict(nets[name], seq)
                    if name in nets
                    else tensor(seq[name], "cuda")
                )
                stats = chroma_stats(p, r)
                row = {"scene": path.stem, "model": name, **stats}
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
            f.flush()
            print(path.stem, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("weights", type=Path, nargs="+")
    p.add_argument("--start", type=int, default=1)
    main(p.parse_args())
