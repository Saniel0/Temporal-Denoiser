"""Measure lag without assuming a low temporal error rules out ghosting."""

import argparse
import csv
from pathlib import Path

import numpy as np

from rill.inference import RillDenoiser
from src.baselines.dlss_rr import DLSSRayReconstruction
from src.baselines.nrd_relax import NRDRelaxDenoiser
from src.data.dataset import load_sequence_npz


def measure(path, methods):
    seq = load_sequence_npz(path, spp=1)
    seq = {
        k: a[:48] if isinstance(a, np.ndarray) else a
        for k, a in seq.items()
        if k not in ("samples_4spp", "reference")
    }
    gain = np.where(np.arange(512) < 256, 1.7, 0.45).astype("f4")[None, :, None]
    step = seq["color"].copy()
    step[16:32] *= gain
    rows = []
    for name, method in methods.items():
        y = method.denoise_sequence(seq)
        z = method.denoise_sequence(dict(seq, color=step))
        delta = np.log1p(y * gain) - np.log1p(y)
        r = ((np.log1p(z) - np.log1p(y)) * delta).sum((1, 2, 3)) / (delta**2).sum(
            (1, 2, 3)
        )
        assert np.max(np.abs(r[:16])) < 0.001
        print(name, r[[16, 19, 23, 31, 32, 35, 39, 47]].tolist(), flush=True)
        for t, response in enumerate(r):
            rows.append(
                {
                    "scene": path.stem,
                    "method": name,
                    "frame": t,
                    "active": int(16 <= t < 32),
                    "projected_response": float(response),
                }
            )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    methods = {
        "RR": DLSSRayReconstruction(),
        "ReLAX": NRDRelaxDenoiser(),
        "Rill": RillDenoiser(args.weights, "cuda", half=True),
    }
    rows = measure(next(Path("data/test").glob("14_*.npz")), methods)
    with args.out.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
