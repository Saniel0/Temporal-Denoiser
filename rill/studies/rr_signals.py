"""Black-box guide alignment and local light response through the existing RR adapter."""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from rill.evaluate import frame_scale, tensor
from rill.studies.resolution import resolution
from src.baselines.dlss_rr import DLSSRayReconstruction, _archive_frame, _projection
from src.data.dataset import load_sequence_npz


def probe(i):
    path = next(Path("data/test").glob(f"{i:02d}_*.npz"))
    raw = load_sequence_npz(path, spp=1)
    n = 24
    s = {
        k: v[56:80].copy()
        if isinstance(v, np.ndarray) and v.ndim and len(v) == 120
        else v
        for k, v in raw.items()
        if k != "samples_4spp"
    }
    del raw
    p = _projection(s["x_fov"], 512, 512)
    frames = [_archive_frame(s, t, p) for t in range(n)]
    rr = DLSSRayReconstruction()

    def run(f):
        with TemporaryDirectory() as logs:
            y = rr._native.reconstruct(len(f), 512, 512, f.__getitem__, logs)
        assert np.isfinite(y).all()
        return np.maximum(y, 0)

    target = tensor(s["reference"], "cpu")
    scale = frame_scale(target[:1]).clamp_min(1e-8)

    def bright(x):
        return torch.log1p(tensor(x, "cpu") / scale).mean(1)

    # Keep specular constant when perturbing normals or roughness.
    baseline = run(frames)
    base = bright(baseline)
    preds = {"aligned": base[16:]}
    errors = {"aligned": 0.0}
    for key in [
        "normal",
        "depth",
        "diffuse",
        "specular",
        "roughness",
        "color",
        "all_guides",
        "zero_flow",
        "reset",
    ]:
        if key == "reset":
            result = np.concatenate([run([f]) for f in frames[16:]])
        elif key == "zero_flow":
            result = run([dict(f, motion=np.zeros_like(f["motion"])) for f in frames])[
                16:
            ]
        else:
            fields = (
                ("normal", "depth", "diffuse", "specular", "roughness")
                if key == "all_guides"
                else (key,)
            )
            changed = [
                dict(f, **{k: np.roll(f[k], (2, 2), axis=(0, 1)) for k in fields})
                for f in frames
            ]
            result = run(changed)[16:]
        preds[key] = bright(result)
        errors[key] = float((preds[key] - base[16:]).abs()[:, 8:-8, 8:-8].mean())
    ref = torch.log1p(target[16:] / scale).mean(1)
    # Exclude image boundaries affected by wrap-around.
    for row in resolution(
        ref[:, 8:-8, 8:-8], {k: v[:, 8:-8, 8:-8] for k, v in preds.items()}, minimum=32
    ):
        yield dict(scene=i, delta=errors[row["model"]], **row)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--scenes", nargs="+", type=int, default=[15, 16, 13])
    args = p.parse_args()
    with args.out.open("w", newline="") as f:
        writer = None
        for i in args.scenes:
            for row in probe(i):
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
            f.flush()
            print(i, flush=True)
