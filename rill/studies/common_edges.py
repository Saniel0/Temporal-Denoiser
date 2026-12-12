"""Compare moving contour width and motion on exactly the same samples."""

import argparse
from pathlib import Path

import numpy as np
import torch

from rill.studies.edge_profiles import (
    frame_scale,
    load,
    predict,
    save,
    shape,
    tensor,
    tracks,
)
from rill.studies.rings import DLSSRayReconstruction, NRDRelaxDenoiser
from src.data.dataset import load_sequence_npz


def observation(samples, image):
    cuts, sign, target, _, reference, _, previous, use = samples
    center, width, d, _, size = shape(image[cuts], sign)
    error = center - target
    seen = (d > 0.2 * reference) & (size > 1e-6)
    paired = (previous >= 0) & seen & seen[previous]
    return np.stack((seen, paired, width, abs(error), abs(error - error[previous])), 1)[
        use
    ]


def summarize(results):
    names = list(results)
    shared = np.logical_and.reduce([d[:, 0] for d in results.values()])
    linked = np.logical_and.reduce([d[:, 1] for d in results.values()])
    if linked.sum() < 100 or shared.sum() < 100:
        raise ValueError("Insufficient common support")
    baseline = results[names[0]][:, 0].astype(bool)
    for name, d in results.items():
        seen = d[:, 0].astype(bool)
        linked_self = d[:, 1].astype(bool)
        yield {
            "model": name,
            "profiles": len(seen),
            "missing": int((~seen).sum()),
            "lost_vs_first": int((baseline & ~seen).sum()),
            "gained_vs_first": int((~baseline & seen).sum()),
            "shared_visible": int(shared.sum()),
            "shared_paired": int(linked.sum()),
            "width": float(d[shared, 2].mean()),
            "offset": float(d[shared, 3].mean()),
            "wander": float(d[linked, 4].mean()),
            "wander95": float(np.quantile(d[linked, 4], 0.95)),
            "self_width": float(d[seen, 2].mean()),
            "self_wander": float(d[linked_self, 4].mean()),
        }


@torch.inference_mode()
def measure(weights, controls):
    raw = load_sequence_npz(next(Path("data/test").glob("13_*.npz")), spp=1)
    seq = {
        k: v[:86].copy()
        if isinstance(v, np.ndarray) and v.ndim and len(v) == 120
        else v
        for k, v in raw.items()
        if k != "samples_4spp"
    }
    second = raw["samples_4spp"][:86, 1].astype("f4")
    del raw
    ref = tensor(seq["reference"], "cpu")
    scale = frame_scale(ref[:1])

    def mono(x):
        return torch.log1p(x / scale).mean(1).numpy()

    sections = tracks(seq["roughness"].astype("f4"), seq["motion_vectors"], mono(ref))
    methods = {
        p.stem: lambda s, p=p: predict(load(p, "cuda", True), s).cpu() for p in weights
    }
    if len(methods) != len(weights):
        raise ValueError("Duplicate method")
    if controls:
        for name, model in [
            ("RR", DLSSRayReconstruction()),
            ("ReLAX", NRDRelaxDenoiser()),
        ]:
            methods[name] = lambda s, m=model: tensor(m.denoise_sequence(s), "cpu")
    results = {}
    for name, run in methods.items():
        rows = []
        for color in (seq["color"], second):
            image = mono(run({**seq, "color": color}))
            rows.extend(observation(s, image) for s in sections)
        results[name] = np.concatenate(rows)
        print(name, len(results[name]), flush=True)
    return list(summarize(results))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("weights", type=Path, nargs="+")
    p.add_argument("--controls", action="store_true")
    args = p.parse_args()
    save(args.out, measure(args.weights, args.controls))
