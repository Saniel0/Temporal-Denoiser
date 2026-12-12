"""Measure how much of a corrected lighting change the noisier paths reproduce."""

import argparse
import csv
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from rill.datasets.publish_tests import BACKUP
from rill.datasets.rebuild_tests import LEGACY, RENDER, REPORT, inspect_bundle


def descriptors(path):
    with ZipFile(path) as a:
        return {p.filename: (p.file_size, p.CRC) for p in a.infolist()}


def blocks(path, key):
    with np.load(path) as a:
        radiance = a[key]
    return np.log1p(
        radiance.reshape(120, 32, 16, 32, 16, 3).mean(axis=(2, 4), dtype="f8")
    )


def compare(old, new):
    before, after = descriptors(old), descriptors(new)

    def differs(key):
        return int(before[key + ".npy"] != after[key + ".npy"])

    ref = blocks(new, "reference") - blocks(old, "reference")
    noisy = blocks(new, "color_8spp") - blocks(old, "color_8spp")
    energy = np.square(ref).sum()
    return {
        "scene": old.stem,
        **{
            key + "_changed": differs(key)
            for key in (
                "position",
                "depth",
                "motion_vectors",
                "normal",
                "albedo",
                "reference",
                "samples_4spp",
            )
        },
        "mae_first": float(abs(ref[0]).mean()),
        "mae_final": float(abs(ref[-1]).mean()),
        "mae_all": float(abs(ref).mean()),
        "p99": float(np.quantile(abs(ref), 0.99)),
        "noisy_delta_gain": float((ref * noisy).sum() / energy) if energy else None,
    }


def run(original, current, out, ids):
    rows = []
    for i, path in inspect_bundle().items():
        if i not in ids:
            continue
        old, new = original / path.name, current / path.name
        if i not in RENDER and not old.samefile(new):
            raise ValueError(f"Unchanged scene replaced: {path}")
        row = compare(old, new)
        rows.append(row)
        print(
            i,
            *(
                f"{v:.6f}" if isinstance(v, float) else v
                for v in list(row.values())[1:]
            ),
            flush=True,
        )
    with out.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--original", type=Path, default=BACKUP)
    p.add_argument("--current", type=Path, default=LEGACY)
    p.add_argument("--out", type=Path, default=REPORT / "changes.csv")
    p.add_argument("--ids", nargs="+", type=int, choices=range(1, 17), default=RENDER)
    args = p.parse_args()
    run(args.original, args.current, args.out, args.ids)
