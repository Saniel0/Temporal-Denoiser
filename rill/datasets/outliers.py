"""Recheck the highest absolute sampled mean errors on complete, original archives."""

import argparse
import json
from pathlib import Path

import numpy as np

from rill.datasets.audit import DATA


def inspect(name):
    with np.load(DATA / (name + ".npz")) as z:
        row = {}
        for key in ("samples_8spp", "reference", "color_4spp_qmc"):
            x = z[key]
            row[key] = {
                "mean": float(x.mean(dtype="f8")),
                "peak": float(x.max()),
                "at_fp16_limit": int((x == 65504).sum()),
            }
        return row


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("audit", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    windows = json.loads(args.audit.read_text())["train"]["outliers"]
    results = {r["name"]: inspect(r["name"]) for r in windows}
    args.out.write_text(json.dumps(results, indent=2) + "\n")
