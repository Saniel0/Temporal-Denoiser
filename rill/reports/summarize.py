"""Scene-balanced means, with explicit counts for sparse masks."""

import argparse
import csv
from pathlib import Path
from statistics import mean


def summarize(path, dest):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    metrics = [k for k in rows[0] if k not in ("scene", "model", "trail_samples")]
    labels = ["Rill", "RR", "ReLAX"]
    assert len(rows) == 48
    assert len({(r["scene"], r["model"]) for r in rows}) == 48
    with dest.open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["subset", "metric", "scenes", *labels])
        for low in (1, 14):
            group = [r for r in rows if int(r["scene"][:2]) >= low]
            for metric in metrics:
                scenes = {r["scene"] for r in group if r[metric]}
                values = []
                for name in labels:
                    selected = {
                        r["scene"]: float(r[metric])
                        for r in group
                        if r["model"] == name and r[metric]
                    }
                    assert set(selected) == scenes
                    values.append(
                        round(mean(selected.values()), 6) if selected else None
                    )
                writer.writerow([f"{low:02d}-16", metric, len(scenes), *values])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("test", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    summarize(args.test, args.dest)
