"""Summarize paired Stage 4 and baseline results from the same server test suite."""

import argparse
import csv
from pathlib import Path
from statistics import mean

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline", type=Path, default=Path("results/baseline_benchmark.csv")
    )
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.baseline.open() as f:
        rows = list(csv.DictReader(f))
    with args.candidate.open() as f:
        candidate = list(csv.DictReader(f))
    metrics = [
        "HDR-FLIP",
        "FovVideoVDP",
        "tWarp_gt",
        "tFlicker",
        "SSIM",
        "ms_per_frame",
    ]
    key = lambda row: (row["scenario"], int(row["spp"]))
    keys = {key(r) for r in candidate}
    if len(keys) != 28 or len(candidate) != 28 or len({s for s, _ in keys}) != 14:
        raise ValueError("Expected 14 distinct test scenes at both 1 and 4 spp")
    if keys != {key(r) for r in rows} or {spp for _, spp in keys} != {1, 4}:
        raise ValueError("Candidate and baseline scenarios differ")
    by_method = {}
    for r in rows + candidate:
        method = by_method.setdefault(r["method"], {})
        if key(r) in method:
            raise ValueError(f"Duplicate row for {r['method']} at {key(r)}")
        method[key(r)] = r
    ours = by_method[candidate[0]["method"]]
    result = []
    for spp in (1, 4):
        pairs = sorted(pair for pair in keys if pair[1] == spp)
        for name, group in by_method.items():
            if group.keys() != keys:
                raise ValueError(f"Incomplete results for {name}")
            row = dict(method=name, spp=spp, scenes=len(pairs))
            for metric in metrics:
                vals = [float(group[pair][metric]) for pair in pairs]
                row[metric] = mean(vals)
                if metric in ("HDR-FLIP", "FovVideoVDP", "tWarp_gt", "tFlicker"):
                    delta = (
                        np.array([float(ours[pair][metric]) for pair in pairs]) - vals
                    )
                    row[f"candidate_wins_{metric}"] = int(
                        (delta > 0 if metric == "FovVideoVDP" else delta < 0).sum()
                    )
            result.append(row)
    with args.output.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=result[0])
        writer.writeheader()
        writer.writerows(result)


if __name__ == "__main__":
    main()
