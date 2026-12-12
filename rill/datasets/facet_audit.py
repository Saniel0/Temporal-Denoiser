"""Audit only the new glass clips. No benchmark inputs or labels."""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np

from rill.datasets.facets import COUNTS, LENGTH, SIZE, clips


def verify(path, info):
    with np.load(path) as a:
        data = {k: a[k] for k in a.files if k != "info"}
    sh = (LENGTH, SIZE, SIZE)
    schema = {
        "reference": (*sh, 3),
        "samples_8spp": (LENGTH, 8, SIZE, SIZE, 3),
        "motion_vectors": (*sh, 2),
        "albedo": (*sh, 3),
        "normal": (*sh, 3),
        "roughness": sh,
        "depth": sh,
        "replicate": (SIZE, SIZE, 3),
        "albedo_guide_version": (),
    }
    for key, dim in schema.items():
        x = data[key]
        if x.shape != dim or not np.isfinite(x).all():
            raise ValueError(f"{path} invalid {key}")
    for key in ["reference", "samples_8spp", "replicate", "depth"]:
        if data[key].min() < 0 or data[key].max() >= 65504:
            raise ValueError(f"{path} bad range {key}")
    rough = data["roughness"].astype("f4")
    glass = abs(rough - info["roughness"]) < 0.0005
    if (
        abs(float(glass.mean()) - info["coverage"]) > 1e-6
        or int(data["albedo_guide_version"]) != 2
        or np.any(data["albedo"][glass])
    ):
        raise ValueError(f"{path} glass coverage or guide mismatch")
    rays = data["samples_8spp"].astype("f4")
    clean = data["reference"].astype("f4")
    rep = data["replicate"].astype("f4")
    if any(np.array_equal(rays[:, i], rays[:, j]) for i in range(8) for j in range(i)):
        raise ValueError(f"{path} repeated path")
    if np.array_equal(rep, clean[-1]):
        raise ValueError(f"{path} repeated target")
    v = data["motion_vectors"]
    speed = np.linalg.norm(v, axis=-1)
    if np.any(v[0]) or (info["mode"] == "fixed" and speed[glass].max() > 0.001):
        raise ValueError(f"{path} unexpected flow")
    # Nearest-neighbor check. Occlusions and subpixel boundaries still count.
    yy, xx = np.indices((SIZE, SIZE))
    x = np.rint(xx + v[1:, :, :, 0]).astype(int)
    y = np.rint(yy + v[1:, :, :, 1]).astype(int)
    valid = (x >= 0) & (y >= 0) & (x < SIZE) & (y < SIZE)
    prev = glass[:-1][
        np.arange(LENGTH - 1)[:, None, None], y.clip(0, SIZE - 1), x.clip(0, SIZE - 1)
    ]
    active = valid & glass[1:]
    er = lambda p: float((~p[active]).mean())
    path_mean = float(rays.mean(dtype="f8"))
    target_mean = float(clean.mean(dtype="f8"))
    on_glass = rays[:, 0][glass]
    return {
        **info,
        "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "mib": path.stat().st_size / 2**20,
        "mean_rays": path_mean,
        "mean_target": target_mean,
        "relative_bias": path_mean / target_mean - 1,
        "glass_ray_median": float(np.median(on_glass)),
        "glass_target_median": float(np.median(clean[glass])),
        "glass_motion_p95": float(np.quantile(speed[glass], 0.95)),
        "glass_change": float(abs(np.diff(np.log1p(clean), axis=0))[active].mean()),
        "miss_static": er(glass[:-1]),
        "miss_warped": er(prev),
        "replicate_log_mae": float(abs(np.log1p(rep) - np.log1p(clean[-1])).mean()),
    }


def main(args):
    records = [
        verify(path, meta)
        for split in (COUNTS if args.both else ("train",))
        for path, meta in clips(split)
    ]
    for key in ["ray_seed", "geometry_seed", "mesh_sha256", "file_sha256"]:
        if len({r[key] for r in records}) != len(records):
            raise ValueError(f"Duplicate {key}")
    with args.out.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    for split in COUNTS:
        subset = [r for r in records if r["split"] == split]
        if not subset:
            continue
        print(split, len(subset), "MiB", round(sum(r["mib"] for r in subset), 2))
        for key in (
            "coverage",
            "relative_bias",
            "glass_motion_p95",
            "glass_change",
            "miss_static",
            "miss_warped",
            "replicate_log_mae",
        ):
            x = [r[key] for r in subset]
            print(key, np.round([np.min(x), np.mean(x), np.max(x)], 6))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--both", action="store_true", help="Include the held-out split in the report"
    )
    main(p.parse_args())
