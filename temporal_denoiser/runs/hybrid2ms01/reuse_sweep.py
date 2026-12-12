"""Measure how much temporal reuse reduces mottling with fixed spatial weights."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from temporal_denoiser.runs.hybrid2ms01.boiling import measure_clips
from temporal_denoiser.runs.hybrid2ms01.model import load_model, make_model
from temporal_denoiser.runs.hybrid2ms01.noise import extra_metrics
from temporal_denoiser.runs.hybrid2ms01.temporal_detail import quality_score
from temporal_denoiser.runs.hybrid2ms01.train import RUN, SPLIT, snapshot

CASES = (("reuse12", 1.25, 0.0), ("reuse30", 3.0, 0.0), ("reuse30fb", 3.0, 1.5))


@torch.inference_mode()
def measure(weights, band=False):
    key = weights.stem.removeprefix("memory_")
    step = int(torch.load(weights, map_location="cpu", weights_only=True)["step"])
    models = {key: load_model(weights, half=True)}
    outkey = "band_" + key if band else key
    cases = (
        (("band50", 0.5, 0), ("band75", 0.75, 0), ("band92", 0.92, 0))
        if band
        else CASES
    )
    for label, bias, feedback in cases:
        m = load_model(weights, "cpu")
        if band:
            if m.setup != "phase4_compact":
                raise ValueError(
                    "The band-history ablation expects the compact decoder"
                )
            new = make_model("phase4_band")
            missing, extra = new.load_state_dict(m.state_dict(), strict=False)
            assert missing == ["band_strength"] and not extra
            m = new
            m.band_strength.fill_(bias)
        elif m.setup.startswith("full_native"):
            m.history_bias.add_(bias)
            m.head.bias[7].add_(feedback)
        else:
            m.head.bias[0].add_(bias)
            m.head.bias[17].add_(feedback)
        name = f"{key}_{label}"
        snapshot(m, RUN / f"memory_{name}.pt", step)
        models[name] = m.cuda().half().eval()
    split = json.loads(SPLIT.read_text())
    rows = measure_clips(models, split, extra_metrics)
    with (RUN / f"reuse_{outkey}_regions.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    parent = json.loads((RUN / "memory_validation.json").read_text())["parent"]
    for k in models:
        summary[k] = {}
        for s in (1, 4):
            group = [r for r in rows if r["spp"] == s and r["model"] == k]
            summary[k][str(s)] = {
                n: float(np.mean([r[n] for r in group if r[n] is not None]))
                for n in group[0]
                if n not in ("model", "sequence", "spp")
            }
        score, passes = quality_score(summary[k], parent)
        summary[k].update(score=score, passes=passes)
        relative = {
            n: np.asarray([summary[k][s][n] / summary[key][s][n] for s in ("1", "4")])
            for n in summary[k]["1"]
        }
        noise = (
            0.55 * relative["flat_mottle"]
            + 0.30 * relative["seed_noise"]
            + 0.15 * relative["quiet_drift"]
        )
        # Compare temporal-only settings with this same architecture at its original retention.
        detail_ok = bool(
            relative["contrast_transfer"].min() >= 0.98
            and relative["strong_edge"].max() <= 1.02
        )
        summary[k].update(
            noise_relative=float(noise.mean()),
            detail_preserved=detail_ok,
            improves_both_mottle=bool(relative["flat_mottle"].max() < 1),
        )
    candidates = [
        k
        for k in models
        if k != key
        and summary[k]["detail_preserved"]
        and summary[k]["improves_both_mottle"]
    ]
    selected = min(candidates, key=lambda k: summary[k]["noise_relative"], default=key)
    summary["selected"] = selected
    (RUN / f"reuse_{outkey}_validation.json").write_text(json.dumps(summary, indent=2))
    print("Temporal reuse selection", selected, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("--memory-fraction", type=float, default=0.12)
    p.add_argument(
        "--band",
        action="store_true",
        help="Limit extra temporal reuse to smooth lighting",
    )
    args = p.parse_args()
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    torch.set_num_threads(2)
    measure(args.weights, args.band)
