"""Join the final corrected measurements to the individual experiment records."""

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
RESULTS = HERE / "results"
NOTES = {
    "findings": "rill steady reveal fine pixel dense trace",
    "overnight": "surf hybrid compact fastlong long swift swiftcontrol swiftlines split lag streak recall",
    "optics": "prism facet relit span relief glide veil arc silk glaze",
    "motion": "glazeflow lustre rim",
    "contrast": "crest crestcontrol chisel",
    "lighting": "calm tide weft haven brook still amber mesa topaz ripple",
    "edges": "ledge cove cliff pigment inlay etch tint flint keel anchor splice strand shoal bezel",
    "motion_inputs": "pace orbit shear",
    "capacity": "glint ochre lattice mosaic vault sieve linen atrium forge kiln fresco",
    "walls": "gauze wick",
}
TITLES = {
    "findings": "First architectures",
    "overnight": "Native RGB",
    "optics": "Optical detail",
    "motion": "Glass and geometry",
    "contrast": "Contrast",
    "lighting": "Memory and lag",
    "edges": "Edges",
    "motion_inputs": "Flow",
    "capacity": "Capacity",
    "walls": "Light sources",
}


def table():
    with (RESULTS / "by_budget.csv").open() as f:
        rows = {r["model"]: r for r in csv.DictReader(f)}
    with (RESULTS / "repaired/latest_means.csv").open() as f:
        means = {r["model"]: r for r in csv.DictReader(f)}
    links = {n: note for note, run in NOTES.items() for n in run.split()}
    if (
        set(rows) != set(means)
        or set(links) != (set(rows) - {"RR", "ReLAX"})
        or len(links) != 75
    ):
        raise ValueError(f"Check experiment coverage {set(rows) ^ set(links)}")
    yield "# Experiment register"
    yield ""
    yield "Every trained Rill candidate in the [corrected 16-scene comparison](results/repaired/latest.csv) is included, including both failed engine exports. Read the [lessons and negative results](lessons.md) before comparing the numbers. The [budget table](results/by_budget.csv) adds tracked edges, lighting bias and glass detail. The [shortlist](shortlist.md) explains the choices."
    yield ""
    yield "Each model name opens its validation history. Steady used a separate calibration sweep. The first column of numbers is the update with the lowest recorded objective, followed by the last update. Objectives and parents changed throughout the study. Use these steps within a run. Timing uses the larger of two 1080p FP16 engine p95 measurements. Blank timing on a control means there was no matched engine run. Contrast is the signed strong-edge transfer on the corrected 1-spp suite. Grain, mottle and pulse are lower-is-better diagnostics. Low pulse can coexist with motion trails."
    yield ""
    yield "| Model | Study | Best / last | p95 ms | Contrast | Grain | Mottle | Pulse p95 |"
    yield "|---|---|---:|---:|---:|---:|---:|---:|"
    for name in ("ReLAX", "RR", *links):
        scores = means[name]
        r = rows[name]
        timing = (
            f"{float(r['max_p95_ms']):.3f}"
            if r["max_p95_ms"]
            else ("failed" if name in links else "—")
        )
        label = name
        note = "Control"
        steps = "—"
        if name in links:
            doc = links[name]
            note = f"[{TITLES[doc]}](docs/{doc}.md)"
            history = "training.jsonl" if name == "rill" else f"{name}/training.jsonl"
            if name == "steady":
                history = "feedback/calibration.csv"
            else:
                log = list(
                    map(json.loads, (RESULTS / history).read_text().splitlines())
                )
                best = min(log, key=lambda row: row["score"])
                steps = f"{best['step']} / {log[-1]['step']}"
            label = f"[{name}](results/{history})"
        values = " | ".join(
            f"{float(scores[k]):.5f}"
            for k in ("contrast_transfer", "flat_grain", "flat_mottle", "pulse95")
        )
        yield f"| {label} | {note} | {steps} | {timing} | {values} |"


if __name__ == "__main__":
    (HERE / "experiments.md").write_text("\n".join(table()) + "\n")
