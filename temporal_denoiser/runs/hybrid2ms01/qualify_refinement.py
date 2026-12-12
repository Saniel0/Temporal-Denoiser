"""Verify trained candidates in validation order on the four native 1080p clips."""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

from temporal_denoiser.runs.hybrid2ms01.summarize_test import RUN, latency


def main(args):
    study = args.study
    decision, checkpoint_prefix, engine_prefix = {
        "loss": ("selected_refinement", "reflection", "refined_"),
        "boiling": ("selected_boiling", "boiling", "stability_"),
        "sharpness": ("selected_sharpness", "sharpness", "sharp_"),
        "noise": ("selected_noise", "noise", "noise_"),
        "memory": ("selected_memory", "memory", "memory_"),
    }[study]
    results = json.loads((RUN / (study + "_validation.json")).read_text())
    record = {"validation_order": results["ranking"], "timed": [], "selected": "parent"}
    suffix = ""
    extra = []
    trial_key = "timed"
    if study == "memory" and not args.planar_fallback:
        suffix = "_renderer"
        extra = ["--native-layout"]
    if args.planar_fallback and study != "memory":
        raise ValueError("Planar fallback expects the memory study")
    if args.native_layout and study == "memory":
        raise ValueError("The memory study already uses renderer layout by default")
    if args.native_layout or args.planar_fallback:
        record = json.loads((RUN / (decision + ".json")).read_text())
        previous = "_renderer.json" if args.planar_fallback else "_planar.json"
        (RUN / (decision + previous)).write_text(json.dumps(record, indent=2))
        trial_key = "planar_trials" if args.planar_fallback else "native_layout_trials"
        record[trial_key] = []
        if args.native_layout:
            suffix = "_renderer"
            extra = ["--native-layout"]
    candidates = args.candidates or results["ranking"]
    if args.candidates:
        if study == "memory":
            extra_records = [
                RUN / "full_native_validation.json",
                RUN / "blob_validation.json",
                *RUN.glob("reuse_*_validation.json"),
            ]
            for extra_record in extra_records:
                if extra_record.is_file():
                    results.update(json.loads(extra_record.read_text()))
        if study != "memory" or args.native_layout or args.planar_fallback:
            raise ValueError("Named comparisons use the renderer-layout memory study")
        if any(k not in results or k in ("parent", "ranking") for k in candidates):
            raise ValueError("Named candidate has no validation run")
        # A joint comparison measures every candidate under one idle-GPU protocol.
        # Keep individual pilot timings (including during CPU preloading) separately.
        if len(candidates) > 1:
            suffix = "_comparison_renderer"
        comparisons_path = RUN / "memory_timing_candidates.json"
        comparisons = (
            json.loads(comparisons_path.read_text())
            if comparisons_path.is_file()
            else {}
        )
    for k in candidates:
        if (args.native_layout or args.planar_fallback) and k == record["selected"]:
            break
        prefix = engine_prefix + k + suffix
        raw = prefix + "_latency.json"
        summary = prefix + "_latency.csv"
        plan = RUN / (prefix + "_1080p.plan")
        # A completed trial may be resumed after a server interruption.
        if not (RUN / raw).is_file() or not plan.is_file():
            subprocess.run(
                [
                    sys.executable,
                    "-u",
                    str(RUN / "benchmark.py"),
                    str(RUN / f"{checkpoint_prefix}_{k}.pt"),
                    "--extra",
                    str(args.gallery),
                    "--lightwell-rays",
                    str(args.lightwell),
                    "--save-engine",
                    str(plan),
                    "--repeats",
                    "80",
                    "--synchronized",
                    *extra,
                    "--out",
                    str(RUN / raw),
                ],
                check=True,
            )
        latency(raw, summary)
        with (RUN / summary).open() as f:
            rows = [
                r
                for r in csv.DictReader(f)
                if r["clip"] == "all" and r["backend"] == "trt"
            ]
        if len(rows) != 2 or any(int(r["frames"]) != 3840 for r in rows):
            raise RuntimeError(f"Incomplete native timing {k}")
        if args.candidates:
            comparisons[k] = {"engine_prefix": prefix, "timings": rows}
            comparisons_path.write_text(json.dumps(comparisons, indent=2))
            continue
        record[trial_key].append(k)
        if all(int(r["frames_at_or_over_2ms"]) == 0 for r in rows):
            record["selected"] = k
            record["engine_prefix"] = prefix
            break
    if args.candidates:
        return
    (RUN / (decision + ".json")).write_text(json.dumps(record, indent=2))
    print("Selected refinement", record, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gallery", type=Path, required=True)
    p.add_argument("--lightwell", type=Path, required=True)
    p.add_argument(
        "--candidates",
        nargs="+",
        help="Time every named memory checkpoint as a quality/latency comparison",
    )
    layout = p.add_mutually_exclusive_group()
    layout.add_argument("--native-layout", action="store_true")
    layout.add_argument("--planar-fallback", action="store_true")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--boiling", dest="study", action="store_const", const="boiling")
    group.add_argument(
        "--sharpness", dest="study", action="store_const", const="sharpness"
    )
    group.add_argument("--noise", dest="study", action="store_const", const="noise")
    group.add_argument("--memory", dest="study", action="store_const", const="memory")
    p.set_defaults(study="loss")
    main(p.parse_args())
