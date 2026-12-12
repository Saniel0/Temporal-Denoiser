"""Measure output sensitivity to short lighting changes at several spatial scales."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from rill.evaluate import frame_scale, tensor
from rill.inference import RillDenoiser
from src.baselines.dlss_rr import DLSSRayReconstruction
from src.baselines.nrd_relax import NRDRelaxDenoiser
from src.data.dataset import load_sequence_npz


def supports(side):
    # Sixteen non-overlapping squares. The mask is identical at all times.
    y, x = np.mgrid[0:512, 0:512]
    dist = np.maximum(np.abs((x % 128) - 63.5), np.abs((y % 128) - 63.5))
    return dist < side / 2, dist > side / 2 + 12


def series(method, seq, scale):
    y = method.denoise_sequence(seq)
    base = np.log1p(y / scale)
    for side in (2, 8, 32, 64):
        mask, far = supports(side)
        rgb = seq["color"].copy()
        rgb[12:20, mask] *= 2
        test = method.denoise_sequence(dict(seq, color=rgb))
        delta = np.log1p(test / scale) - base
        ideal = np.log1p(2 * y / scale) - base
        assert np.max(np.abs(delta[:12])) < 0.001
        response = (delta[:, mask] * ideal[:, mask]).sum((1, 2)) / (
            ideal[:, mask] ** 2
        ).sum((1, 2)).clip(1.0e-8)
        for t in (12, 13, 15, 19, 20, 21, 23, 27, 31):
            norm = np.abs(delta[t]).sum().clip(1.0e-8)
            yield {
                "side": side,
                "frame": t,
                "on": int(t < 20),
                "response": float(response[t]),
                "outside_fraction": float(np.abs(delta[t, ~mask]).sum() / norm),
                "far_fraction": float(np.abs(delta[t, far]).sum() / norm),
                "mean_abs": float(np.abs(delta[t]).mean()),
            }


def main(args):
    torch.set_num_threads(3)
    raw = load_sequence_npz(next(Path("data/test").glob("13_*.npz")), spp=1)
    seq = {
        k: v[:32].copy()
        if isinstance(v, np.ndarray) and v.ndim and len(v) == 120
        else v
        for k, v in raw.items()
        if k != "samples_4spp"
    }
    del raw
    scale = float(frame_scale(tensor(seq["reference"][:1], "cpu")))
    methods = {"RR": DLSSRayReconstruction(), "ReLAX": NRDRelaxDenoiser()}
    methods.update(
        {
            path.stem: RillDenoiser(path, device="cuda", half=True)
            for path in args.weights
        }
    )
    with args.out.open("w", newline="") as f:
        writer = None
        for name, method in methods.items():
            for sample in series(method, seq, scale):
                row = {"model": name, **sample}
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
            f.flush()
            print(name, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("weights", type=Path, nargs="+")
    main(p.parse_args())
