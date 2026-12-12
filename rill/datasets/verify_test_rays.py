"""Cross-check each first hit against its own pixel for the installed test set."""

import argparse
import csv
from pathlib import Path

import numpy as np

from rill.datasets.check_rays import projection


def check(path):
    with np.load(path) as a:
        ids = a["instance_id"]
        xy, z = projection(a["c2w"], a["position"], ids, a["x_fov"].item())
        diff = abs(z - a["depth"])
    hit = ids != 0
    return {
        "scene": path.stem,
        "hits": int(hit.sum()),
        "max_px": float(xy.max()),
        "bad_pixels": int((xy > 0.01).sum()),
        "max_z": float(diff[hit].max()),
    }


def verify(root, target):
    files = sorted(root.glob("[01][0-9]_*.npz"))
    if [int(p.name[:2]) for p in files] != list(range(1, 17)):
        raise ValueError(root)
    rows = []
    for p in files:
        row = check(p)
        print(row, flush=True)
        rows.append(row)
    with target.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    if any(r["bad_pixels"] or not np.isfinite(r["max_px"] + r["max_z"]) for r in rows):
        raise ValueError("Investigate off-ray primary hits")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("data/test"))
    p.add_argument(
        "--out", type=Path, default=Path("rill/results/repaired/projections.csv")
    )
    args = p.parse_args()
    verify(args.root, args.out)
