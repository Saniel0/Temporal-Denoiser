"""Join the finished 1-spp measurements without needing renders, engines or weights."""

import csv
import json
import math
import sys
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1] / "results"


def read(path):
    with path.open(newline="") as src:
        return list(csv.DictReader(src))


def compare(root):
    scores = {}
    controls = {}
    # Keep the original rebuild's 35-model roster fixed while new timing
    # reports are produced. Each checkpoint may have just one report.
    for path in sorted([*root.rglob("latency.json"), *root.rglob("speed.json")]):
        timing = json.loads(path.read_text())
        name = Path(timing["model"]).stem
        if name in scores:
            raise ValueError(f"Duplicate measurement for {name}")
        scores[name] = {"parameters": timing["parameters"]}
        for scene, clip in timing["clips"].items():
            for backend, quantile in (("trt", "p50"), ("trt", "p95"), ("eager", "p50")):
                if backend == "trt" and backend not in clip:
                    continue
                field = f"{backend}_{scene[:2]}_{quantile}_ms"
                scores[name][field] = clip[backend][quantile]

        rows = read(path.parent / "test.csv")
        for key in ("Rill", "ReLAX", "RR"):
            group = {r["scene"]: r for r in rows if r["model"] == key}
            if len(group) != 16 or len(rows) != 48:
                raise ValueError(f"Incomplete stress suite in {path.parent}")
            if key != "Rill" and group != controls.setdefault(key, group):
                raise ValueError(f"Different {key} control in {path.parent}")
            result = scores.setdefault(name if key == "Rill" else key, {})
            for col in (
                "contrast_transfer",
                "native_contrast",
                "mid_contrast",
                "flat_grain",
                "flat_mottle",
                "pulse95",
                "tWarp_gt",
                "tFlicker",
                "trail",
            ):
                values = [float(r[col]) for r in group.values() if r[col]]
                if len(values) != (8 if col == "trail" else 16):
                    raise ValueError(f"Unexpected {col} mask in {path.parent}")
                result[col] = mean(values)
                if col in ("mid_contrast", "native_contrast", "flat_grain", "tWarp_gt"):
                    focus = [
                        float(r[col])
                        for s, r in group.items()
                        if 13 <= int(s[:2]) <= 16
                    ]
                    if len(focus) != 4:
                        raise ValueError(f"Incomplete focus set in {path.parent}")
                    result[col + "_13_16"] = mean(focus)

    def record(row, field, column):
        value = float(row[column])
        target = scores[row["model"]]
        if not math.isclose(target.setdefault(field, value), value, abs_tol=1e-5):
            raise ValueError(f"Conflicting {field} measurements for {row['model']}")

    for path in sorted(root.rglob("mirror.csv")):
        for row in read(path):
            if row["offset"] == "4" and row["model"] != "reference":
                record(row, "mirror_4", "trail")
    for path in sorted(root.rglob("color.csv")):
        for row in read(path):
            if row["scene"][:2] in ("15", "16"):
                record(row, "chroma_" + row["scene"][:2], "chroma_l1")
    for path in sorted(root.rglob("resolution.csv")):
        for row in read(path):
            if (
                row["model"] != "reference"
                and row["scene"] in ("15", "16")
                and row.get("pair_coverage")
            ):
                record(row, "pair_" + row["scene"], "pair_coverage")
    for path in sorted(root.glob("strokes*.csv")):
        for row in read(path):
            if row["frame"] == "19" or (
                row["frame"] == "20" and row["mode"] == "moving"
            ):
                record(row, row["mode"] + "_" + row["frame"], "contrast")
    return scores


def write(scores, output):
    columns = list(dict.fromkeys(k for row in scores.values() for k in row))
    writer = csv.DictWriter(output, ["model", *columns], lineterminator="\n")
    writer.writeheader()
    for name in sorted(scores, key=lambda k: scores[k].get("trt_13_p50_ms", math.inf)):
        writer.writerow(
            dict(model=name, **{k: round(v, 6) for k, v in scores[name].items()})
        )


if __name__ == "__main__":
    write(compare(ROOT), sys.stdout)
