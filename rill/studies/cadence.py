"""Look for phase-dependent reconstruction on repeated, motionless evidence.

This probe uses only the existing optional benchmark adapter on the 3090.
"""

import argparse
import importlib.util
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from rill.studies.regions import save
from src.baselines.dlss_rr import _archive_frame, _projection
from src.data.dataset import load_sequence_npz


def probe(scene):
    raw = load_sequence_npz(next(Path("data/test").glob(f"{scene}_*.npz")), spp=1)
    frame = _archive_frame(raw, 79, _projection(raw["x_fov"], 512, 512))
    frame["motion"].fill(0)
    del raw
    lib = Path("results/cache/rr_profile/_dlss_rr.so")
    spec = importlib.util.spec_from_file_location("_dlss_rr", lib)
    rr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rr)
    # Freeze all evidence including the noisy color. Then repeat with a
    # one-pixel origin change on the image buffers, excluding borders.
    for hint in [0, 4, 5, 6]:
        os.environ["RR_TEST_HINT"] = str(hint)
        for dx in [0, 1]:
            data = {
                k: np.roll(v, dx, axis=1)
                if isinstance(v, np.ndarray) and v.shape[:2] == (512, 512)
                else v
                for k, v in frame.items()
            }
            with TemporaryDirectory() as logs:
                out = rr.reconstruct(80, 512, 512, lambda t, d=data: d, logs)
            v = np.log1p(out[-32:, 64:-64, 64 + dx : 448 + dx].clip(0)).mean(-1)
            assert np.isfinite(v).all()
            for lag in (1, 2, 3, 4, 8):
                delta = v[lag:] - v[:-lag]
                yield {
                    "scene": scene,
                    "hint": hint,
                    "dx": dx,
                    "lag": lag,
                    "mae": float(np.abs(delta).mean()),
                    "p95": float(np.quantile(np.abs(delta), 0.95)),
                }
        del os.environ["RR_TEST_HINT"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    save(args.out, (r for i in [15, 16] for r in probe(i)))
