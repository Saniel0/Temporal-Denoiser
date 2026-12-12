"""Measure the moving blue reflection at the left of the Lantern Alley crop."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from rill.controls import checked_cache
from rill.evaluate import predict
from rill.model import load
from rill.studies.regions import save


def tiles(rgb):
    # Same relative position for native and stress crops. Average in linear
    # HDR before measuring B/R, avoiding a response to isolated blue specks.
    native = rgb.shape[-3] == 1080
    x, y, k = (740, 696, 32) if native else (149, 320, 16)
    patch = rgb[..., y + 4 * k : y + 12 * k, x : x + 6 * k, :].astype("f4")
    avg = patch.reshape(*patch.shape[:-3], 8, k, 6, k, 3).mean((-4, -2))
    return np.log2((avg[..., 2] + 0.0001) / (avg[..., 0] + 0.0001))


def summary(name, x, truth):
    # A positive fitted offset means the predicted color better matches an
    # older reference. Hold the prediction interval fixed across offsets.
    for label, lo, hi in [("hold", 16, 40), ("pan", 56, 114)]:
        now = x[lo:hi]
        dist = [float(abs(now - truth[lo - k : hi - k]).mean()) for k in range(17)]
        lag = int(np.argmin(dist))
        real = truth[lo:hi]

        def activity(q):
            return float(np.mean(np.abs(q[1:] - q[:-1])))

        yield {
            "model": name,
            "period": label,
            "lag": lag,
            "mae": dist[0],
            "best_mae": dist[lag],
            "mean": float(now.mean()),
            "swing": float(np.std(now, axis=0).mean()),
            "changes": activity(now),
            "blue_area": float((now > 0).mean()),
            "red_when_blue": float((now[real > 0.20] < 0).mean())
            if (real > 0.20).any()
            else None,
        }


def frame(name, t, q, truth):
    blue = truth > 0.20
    return {
        "model": name,
        "frame": t,
        "mean": float(q.mean()),
        "blue_area": float((q > 0).mean()),
        "mae": float(abs(q - truth).mean()),
        "blue_tiles": int(blue.sum()),
        "on_blue": float(q[blue].mean()) if blue.any() else None,
    }


def main(args):
    with checked_cache(next(args.cache.glob("15_*.npz"))) as z:
        seq = {k: z[k] for k in z.files}
    values = {k: tiles(seq[k]) for k in ["reference", "RR", "ReLAX", "color"]}
    for p in args.weights:
        y = predict(load(p, "cuda", True), seq)
        values[p.stem] = tiles(y.permute(0, 2, 3, 1).cpu().numpy())
    ref = values["reference"]
    save(
        args.out / "pavement.csv",
        (r for name, q in values.items() for r in summary(name, q, ref)),
    )
    save(
        args.out / "pavement_frames.csv",
        (
            frame(name, t, x, ref[t])
            for name, q in values.items()
            for t, x in enumerate(q)
        ),
    )
    export_plot(args.out)


def export_plot(folder):
    """Keep local file viewing independent of browser fetch restrictions."""
    data = {}
    with (folder / "pavement_frames.csv").open() as f:
        for r in csv.DictReader(f):
            curve = data.setdefault(r["model"], [])
            if len(curve) != int(r["frame"]):
                raise ValueError("Nonconsecutive color samples")
            curve.append(round(float(r["mean"]), 4))
    if not data or any(len(curve) != 120 for curve in data.values()):
        raise ValueError("Expected complete clips")
    (folder / "pavement.js").write_text("window.paving = " + json.dumps(data) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("weights", nargs="+", type=Path)
    main(p.parse_args())
