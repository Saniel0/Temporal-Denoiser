"""Join timing and quality for a human-reviewed shortlist. No model selection here."""

import csv
import math
from pathlib import Path

BUDGETS = (3, 3.5, 4, 5, 6, 8, 10)
ROOT = Path(__file__).resolve().parents[1] / "results"


def read(path):
    with path.open(newline="") as src:
        return list(csv.DictReader(src))


def timing(row):
    values = [
        [row[f"trt_{scene}_{level}_ms"] for scene in ("13", "14")]
        for level in ("p50", "p95")
    ]
    if any(not v for pair in values for v in pair):
        return "", "", "control" if row["model"] in ("RR", "ReLAX") else "unverified"
    medians, tails = ([float(v) for v in pair] for pair in values)
    if not all(0 < a <= b and math.isfinite(b) for a, b in zip(medians, tails)):
        raise ValueError(f"Bad timings for {row['model']}")
    return (
        max(medians),
        max(tails),
        next((b for b in BUDGETS if max(tails) <= b), ">10"),
    )


def collect(root):
    # Keep one shared 1080p render per scene, as the random draws in older
    # captures can differ even when the frame number and camera agree.
    methods = {}
    for row in read(root / "repaired/latest_means.csv"):
        n = row["model"]
        if n in methods or row["mid_contrast_n"] != "16":
            raise ValueError(n)
        median, tail, limit = timing(row)
        methods[n] = dict(
            model=n,
            first_budget_ms=limit,
            max_p50_ms=median,
            max_p95_ms=tail,
            **{
                k: row[k]
                for k in (
                    "mid_contrast",
                    "native_contrast",
                    "flat_grain",
                    "flat_mottle",
                    "quiet_drift",
                    "pulse95",
                )
            },
        )

    def join(paths, fields, prefix, **match):
        for path in paths:
            for row in read(path):
                name = row["model"]
                if name not in methods or any(row[k] != v for k, v in match.items()):
                    continue
                result = methods[name]
                for k in fields.split():
                    field = prefix + k
                    if (
                        field in result
                        and result[field] != row[k]
                        and not math.isclose(
                            float(result[field]), float(row[k]), abs_tol=1.0e-5
                        )
                    ):
                        raise ValueError((path, name, field, result[field], row[k]))
                    result[field] = row[k]

    for pattern in ("*/profiles.csv", "surface/*_profiles.csv"):
        join(
            sorted(root.glob(pattern)),
            "step1 lost wander_px",
            "rim512_",
            profiles_per_draw="10066",
        )
    join(
        sorted(root.glob("*/rings_pan.csv")),
        "transfer jitter random_rms",
        "rim512_",
        region="silhouette",
    )
    native = root / "native_larger"
    join([native / "native_rings.csv"], "random_rms", "rim1080_")
    join([native / "native14.csv"], "fine medium", "glass1080_", region="outline")
    join([native / "native15.csv"], "fine medium", "paving1080_", region="paving")
    for zone in ("bell", "thread_lace"):
        join([native / "native16.csv"], "fine bias", zone + "1080_", region=zone)
    for sign in ("near", "middle", "far"):
        join(
            [root / "wall_final/signs/signs.csv"],
            "contrast halo random",
            "sign512_" + sign + "_",
            period="pan",
            sign=sign,
        )
    return sorted(
        methods.values(), key=lambda r: (r["max_p95_ms"] or math.inf, r["model"])
    )


if __name__ == "__main__":
    rows = collect(ROOT)
    with (ROOT / "by_budget.csv").open("w", newline="") as target:
        writer = csv.DictWriter(
            target, dict.fromkeys(k for row in rows for k in row), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
    print("Budget table", len(rows), "methods")
