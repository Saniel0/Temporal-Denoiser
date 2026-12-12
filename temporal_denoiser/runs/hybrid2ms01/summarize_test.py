"""Summarize the matched test suite and batch-one native latency samples."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

RUN = Path(__file__).parent
MODELS = ("hybrid", "NRD-RELAX-Archive", "DaND")
METRICS = ("hdr_flip", "log_l1", "tWarp_gt", "tFlicker", "object_edge", "quiet_flash")


def save(name, rows):
    with (RUN / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def quality():
    with (RUN / "test_quality.csv").open() as f:
        records = list(csv.DictReader(f))
    scenes = sorted({r["scene"] for r in records})
    data = {(r["scene"], int(r["spp"]), r["model"]): r for r in records}
    if len(scenes) != 16 or len(data) != 96 or len(records) != 96:
        raise ValueError("Expected 16 scenes, 2 sample counts and 3 models")
    means = []
    for spp in (1, 4):
        for model in MODELS:
            row = {"spp": spp, "model": model, "scenes": len(scenes)}
            for metric in METRICS:
                v = [float(data[(s, spp, model)][metric]) for s in scenes]
                if not np.isfinite(v).all():
                    raise ValueError(f"{model}: nonfinite {metric}")
                row[metric] = float(np.mean(v))
            for metric in ("hdr_flip", "tWarp_gt", "tFlicker"):
                if model == "hybrid":
                    row["hybrid_wins_" + metric] = ""
                else:
                    row["hybrid_wins_" + metric] = sum(
                        float(data[(s, spp, "hybrid")][metric])
                        < float(data[(s, spp, model)][metric])
                        for s in scenes
                    )
            means.append(row)
    save("test_means.csv", means)


def latency(input_name="trained_latency.json", output_name="latency_summary.csv"):
    data = json.loads((RUN / input_name).read_text())
    rows = []
    for mode, key in (
        ("cuda_event", "timings_by_clip"),
        ("synchronized_wall", "synchronized_wall_by_clip"),
    ):
        groups = {}
        for clip, cases in data[key].items():
            for case, values in cases.items():
                backend = case.rsplit(":", 1)[1]
                groups[(clip, backend)] = values
                groups.setdefault(("all", backend), []).extend(values)
        for (clip, backend), raw in groups.items():
            v = np.asarray(raw)
            if not np.isfinite(v).all() or np.any(v <= 0):
                raise ValueError(f"Invalid timings for {clip}")
            p50, p95, p99, peak = np.percentile(v, [50, 95, 99, 100])
            rows.append(
                {
                    "mode": mode,
                    "clip": clip,
                    "backend": backend,
                    "frames": len(v),
                    "p50_ms": p50,
                    "p95_ms": p95,
                    "p99_ms": p99,
                    "max_ms": peak,
                    "frames_at_or_over_2ms": int(np.count_nonzero(v >= 2)),
                }
            )
    save(output_name, rows)
    print("Maximum frame-mean log-RGB discrepancy", data["parity"])


def refinement():
    with (RUN / "test_quality.csv").open() as f:
        original = list(csv.DictReader(f))
    with (RUN / "refinement_test.csv").open() as f:
        measured = list(csv.DictReader(f))
    extra = [r for r in measured if r["model"] == "hybrid-reflection"]
    scenes = sorted({r["scene"] for r in original})
    for model in ("hybrid", "hybrid-reflection"):
        keys = [(r["scene"], int(r["spp"])) for r in measured if r["model"] == model]
        if len(keys) != 32 or set(keys) != {(s, n) for s in scenes for n in (1, 4)}:
            raise ValueError(f"Incomplete or duplicated refined evaluation for {model}")
    pairs = {(r["scene"], int(r["spp"]), r["model"]): r for r in [*original, *extra]}
    results = []
    for spp in (1, 4):
        group = [r for r in extra if int(r["spp"]) == spp]
        row = {"spp": spp, "scenes": len(group)}
        for metric in METRICS:
            row[metric] = float(np.mean([float(r[metric]) for r in group]))
        for control in MODELS:
            for metric in ("hdr_flip", "tFlicker", "tWarp_gt"):
                row["wins_" + metric + "_vs_" + control] = sum(
                    float(r[metric]) < float(pairs[r["scene"], spp, control][metric])
                    for r in group
                )
        for model in ("hybrid", "hybrid-reflection"):
            glossy = [
                r
                for r in measured
                if r["model"] == model
                and int(r["spp"]) == spp
                and float(r["glossy_coverage"]) >= 0.01
            ]
            row[model + "_glossy_scenes"] = len(glossy)
            for metric in ("glossy_color", "glossy_gradient", "glossy_flicker"):
                row[model + "_" + metric] = np.mean([float(r[metric]) for r in glossy])
        if not np.isfinite(list(row.values())).all():
            raise ValueError("Nonfinite refined test results")
        results.append(row)
    save("refinement_means.csv", results)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        1, 2, figsize=(10, 7), sharex=True, sharey=True, layout="constrained"
    )
    palette = (
        ("DaND", "Full-size DaND", "#202632", "s"),
        ("NRD-RELAX-Archive", "ReLAX", "#976527", "^"),
        ("hybrid", "Original hybrid", "#9b9ba5", "o"),
        ("hybrid-reflection", "Refined hybrid", "#007c85", "D"),
    )
    for ax, spp in zip(axes, (1, 4), strict=True):
        for offset, (key, label, color, marker) in zip(
            (-0.24, -0.08, 0.08, 0.24), palette, strict=True
        ):
            scores = [float(pairs[s, spp, key]["hdr_flip"]) for s in scenes]
            ax.scatter(
                scores,
                np.arange(16) + offset,
                label=label,
                c=color,
                marker=marker,
                s=25,
                zorder=3,
            )
        ax.set_title(f"{spp} spp")
        ax.set_xlabel("Mean HDR-FLIP (lower is better)")
        ax.set_xlim(left=0)
        ax.grid(axis="x", alpha=0.22)
        ax.set_axisbelow(True)
        ax.axhspan(11.5, 13.5, color="#eaf4f5", zorder=0)
    axes[0].set_yticks(
        range(16),
        [s[:2] + "  " + s[3:].replace("_", " ").capitalize() for s in scenes],
        fontsize=9,
    )
    axes[0].invert_yaxis()
    fig.suptitle("Denoising quality across 16 test scenes", fontsize=15)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncols=4,
        frameon=False,
    )
    fig.savefig(RUN / "scene_quality.png", dpi=150)
    plt.close(fig)


def quality_followup(study):
    with (RUN / f"{study}_test.csv").open() as f:
        rows = list(csv.DictReader(f))
    prior, current = {
        "sharpness": ("hybrid-reflection", "hybrid-stability"),
        "noise": ("hybrid-stability", "hybrid-noise"),
        "memory": ("hybrid-noise", "hybrid-memory"),
    }[study]
    present = {r["model"] for r in rows}
    alternate = (
        [k for k in ("hybrid-alternate", "hybrid-native") if k in present]
        if study == "memory"
        else []
    )
    models = (prior, current, *alternate, "NRD-RELAX-Archive", "DaND")
    scenes = sorted({r["scene"] for r in rows})
    data = {(r["scene"], int(r["spp"]), r["model"]): r for r in rows}
    expected = {(s, n, m) for s in scenes for n in (1, 4) for m in models}
    if len(scenes) != 16 or len(data) != len(rows) or set(data) != expected:
        raise ValueError(f"Incomplete or duplicated {study} evaluation")
    metrics = (
        *METRICS,
        "strong_edge",
        "contrast_transfer",
        "quiet_drift",
        "changing_drift",
        "reveal",
    )
    comparison = []
    if study in ("noise", "memory"):
        metrics += ("flat_grain", "flat_mottle", "flat_bias", "edge_loss")
    if study == "memory":
        metrics += ("native_contrast", "mid_contrast")
    for spp in (1, 4):
        for metric in metrics:
            # Geometry or reference masks may have no support on particular scenes.
            valid = [
                s for s in scenes if all(data[s, spp, m][metric] != "" for m in models)
            ]
            values = {
                m: np.asarray([float(data[s, spp, m][metric]) for s in valid])
                for m in models
            }
            if not valid or not all(np.isfinite(v).all() for v in values.values()):
                raise ValueError(f"No valid finite comparison for {spp} spp {metric}")
            row = {"spp": spp, "metric": metric, "scenes": len(valid)}
            row.update({m: float(v.mean()) for m, v in values.items()})
            error = (
                {m: abs(1 - v) for m, v in values.items()}
                if metric in ("contrast_transfer", "native_contrast", "mid_contrast")
                else values
            )
            for other in (prior, *alternate, "NRD-RELAX-Archive", "DaND"):
                row["wins_vs_" + other] = int((error[current] < error[other]).sum())
            comparison.append(row)
    if study in ("noise", "memory"):
        # Four rays per test pixel permit an independent 1-spp repeat. The two
        # hybrid checkpoints are both run on that repeat with a separate history.
        pair = {
            m: np.asarray([float(data[s, 1, m]["seed_noise"]) for s in scenes])
            for m in (
                (prior, current, *alternate, "NRD-RELAX-Archive")
                if study == "memory"
                else (prior, current)
            )
        }
        if not all(np.isfinite(v).all() for v in pair.values()):
            raise ValueError("Nonfinite independent-seed noise")
        comparison.append(
            {
                "spp": 1,
                "metric": "seed_noise",
                "scenes": len(scenes),
                **{m: float(v.mean()) for m, v in pair.items()},
                **{
                    "wins_vs_" + m: int((pair[current] < v).sum())
                    for m, v in pair.items()
                    if m != current
                },
            }
        )
    save(f"{study}_means.csv", comparison)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "parts",
        choices=["quality", "latency", "refinement", "sharpness", "noise", "memory"],
        nargs="+",
    )
    args = p.parse_args()
    if "quality" in args.parts:
        quality()
    if "latency" in args.parts:
        latency()
    if "refinement" in args.parts:
        refinement()
    if "sharpness" in args.parts:
        quality_followup("sharpness")
    if "noise" in args.parts:
        quality_followup("noise")
    if "memory" in args.parts:
        quality_followup("memory")
