"""Fit one feedback intercept against the existing validation split. No test images."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import torch

from rill.evaluate import quiet_pulses
from rill.model import load
from rill.train import ROOT, SPLIT, frame_scale, read, rollout, views
from temporal_denoiser.runs.hybrid2ms01.noise import NOISE_FIELDS, noise_terms
from temporal_denoiser.runs.hybrid2ms01.sharpness import edge_metrics


@torch.inference_mode()
def calibrate(weights, output, report):
    net = load(weights, "cuda", True)
    assert net.feedback
    base = float(net.head.bias[-1])
    rows = []
    windows = [
        views(read(ROOT / "validation" / f"{i}_1.npz")[None].cuda(), False)
        for i in json.loads(SPLIT.read_text())["validation"]
    ]
    for bias in (0.0, 1.5, 3.0, 4.5, 6.0):
        net.head.bias[-1] = base + bias
        values = []
        for x, y in windows:
            scale = frame_scale(y[:, 0]).clamp_min(1e-6)
            pred = torch.log1p(rollout(net, x) / scale)
            ref = torch.log1p(y[0] / scale)
            stats = dict(zip(NOISE_FIELDS, noise_terms(pred, ref).tolist()))
            stats.update(edge_metrics(pred, ref))
            # The prepared crops omit disocclusion. Use only in-bounds quiet tracks.
            dis = torch.zeros_like(ref[:, :1], dtype=torch.bool)
            stats["pulse95"] = mean(
                quiet_pulses(v, ref, x[0, :, -2:], dis) for v in pred
            )
            stats["photo"] = float((pred - ref).abs().mean())
            values.append(stats)
        row = {"bias": bias, **{k: mean(r[k] for r in values) for k in values[0]}}
        refrow = rows[0] if rows else row
        row["eligible"] = (
            row["contrast_transfer"] >= 0.95 * refrow["contrast_transfer"]
            and row["strong_edge"] <= 1.10 * refrow["strong_edge"]
            and row["photo"] <= 1.15 * refrow["photo"]
        )
        row["score"] = (
            sum(
                w * row[k] / refrow[k]
                for k, w in (
                    ("pulse95", 0.4),
                    ("seed_noise", 0.1),
                    ("flat_mottle", 0.15),
                    ("strong_edge", 0.10),
                )
            )
            + 0.25 * refrow["contrast_transfer"] / row["contrast_transfer"]
        )
        rows.append(row)
        print(row, flush=True)
    with report.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    best = min((r for r in rows if r["eligible"]), key=lambda r: r["score"])
    d = torch.load(weights, map_location="cpu", weights_only=True)
    d["weights"]["head.bias"][-1] += best["bias"]
    d["calibration"] = best
    torch.save(d, output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("report", type=Path)
    calibrate(**vars(p.parse_args()))
