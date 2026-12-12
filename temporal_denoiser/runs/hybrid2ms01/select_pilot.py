"""Select using native latency and held-out training-family crops, before test evaluation."""

import csv
import json
from pathlib import Path

import numpy as np

from temporal_denoiser.runs.hybrid2ms01.model import HybridFilter

RUN = Path(__file__).parent


def select():
    timings = {}
    for file in ("initial_latency.json", "dense_latency.json", "two_rate_latency.json"):
        data = json.loads((RUN / file).read_text())
        by_clip = data.get("timings_by_clip", {"lightwell-4": data.get("times")})
        for clip, cases in by_clip.items():
            for case, row in cases.items():
                name, backend = case.split(":")
                if backend == "trt":
                    timings.setdefault(name, {})[clip] = row
    rows = []
    for name, clips in timings.items():
        worst = max(max(v) for v in clips.values())
        row = {
            "setup": name,
            "parameters": sum(p.numel() for p in HybridFilter(name).parameters()),
            "clips": len(clips),
            "latency_p95_worst_clip": max(
                float(np.percentile(v, 95)) for v in clips.values()
            ),
            "latency_max": worst,
            "budget_pass": worst < 2,
        }
        file = RUN / f"pilot_{name}_264.json"
        if row["budget_pass"] and not file.is_file():
            raise ValueError(f"Missing qualification run for {name}")
        if file.is_file():
            results = json.loads(file.read_text())
            row.update(
                score=results["score"],
                hdr_flip_1=results["1"]["hdr_flip"],
                hdr_flip_4=results["4"]["hdr_flip"],
            )
        rows.append(row)
    with (RUN / "pilot_comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[*rows[0].keys()])
        writer.writeheader()
        writer.writerows(rows)
    best = min((r for r in rows if r["budget_pass"]), key=lambda r: r["score"])
    if best["score"] >= 1:
        raise ValueError("No qualified design improves on the analytical control")
    print(best["setup"])


if __name__ == "__main__":
    select()
