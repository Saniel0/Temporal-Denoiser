"""Read every training member to verify its ZIP CRC, schema and numeric range."""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np


def audit(path):
    meta = json.loads(path.with_suffix(".json").read_text())
    t, h, w = (meta[k] for k in ("num_frames", "height", "width"))
    if (t, h, w, meta["reference_spp"]) != (32, 384, 384, 1024):
        raise ValueError(f"{path}: unexpected render configuration")
    shape = (t, h, w)
    specs = {
        "samples_8spp": ((t, 8, h, w, 3), "float16"),
        "c2w": ((t, 4, 4), "float32"),
        "x_fov": ((1,), "float32"),
        "reference": (shape + (3,), "float16"),
        "color_4spp_qmc": (shape + (3,), "float16"),
        "albedo": (shape + (3,), "float16"),
        "normal": (shape + (3,), "float16"),
        "depth": (shape, "float32"),
        "position": (shape + (3,), "float32"),
        "roughness": (shape, "float16"),
        "instance_id": (shape, "uint16"),
        "motion_vectors": (shape + (2,), "float32"),
        "disocclusion": (shape, "bool"),
    }
    with np.load(path, allow_pickle=False) as archive:
        row = dict(name=path.stem, archetype=meta["archetype"], seed=meta["seed"])
        for key, (dims, dtype) in specs.items():
            a = archive[key]
            if a.shape != dims or a.dtype != dtype or not np.isfinite(a).all():
                raise ValueError(f"{path}:{key}: shape, dtype or finiteness failure")
            if key in (
                "reference",
                "color_4spp_qmc",
                "samples_8spp",
                "depth",
                "albedo",
                "roughness",
            ):
                if (a < 0).any():
                    raise ValueError(f"{path}:{key}: negative value")
            if key in ("albedo", "roughness") and (a > 1).any():
                raise ValueError(f"{path}:{key}: value above 1")
            if key == "samples_8spp":
                sample = a[::4, :, ::8, ::8].astype("f4")
                row["sample0_mean"] = float(sample[:, 0].mean())
                row["independent_samples_differ"] = bool(
                    (sample[:, 0] != sample[:, 1]).any()
                )
            if key == "reference":
                sample = a[::4, ::8, ::8].astype("f4")
                row["reference_mean"] = float(sample.mean())
                row["reference_q99"] = float(np.quantile(sample, 0.99))
            if key == "motion_vectors":
                row["flow_q99"] = float(
                    np.quantile(np.linalg.norm(a[1:, ::8, ::8], axis=-1), 0.99)
                )
                if a[0].any():
                    raise ValueError(f"{path}: nonzero first frame flow")
            if key == "disocclusion":
                row["disocclusion_fraction"] = float(a[1:].mean())
            del a
        return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/train_rtx3090"))
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paths = sorted(args.data.glob("*.npz"))
    rows = []
    with ThreadPoolExecutor(args.workers) as pool:
        for i, row in enumerate(pool.map(audit, paths), 1):
            rows.append(row)
            if i % 22 == 0:
                print(i, "archives verified", flush=True)
    if len({r["seed"] for r in rows}) != len(rows) or not rows:
        raise ValueError("Empty dataset or duplicate seeds")
    args.output.write_text(json.dumps(rows, indent=2))
    print(Counter(r["archetype"] for r in rows), flush=True)
