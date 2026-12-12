"""Bounded single-GPU Surf training and evaluation. Run after the hybrid pilot."""

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

WORK = Path("rill/work")
RESULTS = Path("rill/results")
VIDEO = Path("results/videos/rill")
PAIRED_RUNS = ("swiftcontrol", "swiftlines", "recall", "lag")


def snapshot(job, root):
    # Matched ablations compare equal training time even if validation optima differ.
    return root / job / ("last.pt" if job in PAIRED_RUNS else "best.pt")


def log(message):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), message, flush=True)


def invoke(name, *args):
    if shutil.disk_usage(".").free < 10 * 2**30:
        raise OSError("Under 10 GiB of scratch disk remaining")
    cmd = [sys.executable, "-u", "-m", "rill." + name, *map(str, args)]
    log(" ".join(cmd))
    subprocess.run(cmd, check=True)


def train(job, root, bank):
    common = ["--palette", "--color-loss", "--relight", "--interval", "1000"]
    if job == "swift":
        flags = [
            "--resume",
            WORK / "compact.pt",
            "--fast-context",
            "--seed",
            4881,
            "--lr",
            0.0008,
            "--length",
            16,
            "--batch",
            6,
            "--steps",
            8000,
            "--reflection",
        ]
    elif job == "compact":
        flags = [
            "--compact",
            "--energy",
            "--seed",
            "7649",
            "--lr",
            ".0014",
            "--length",
            "16",
            "--batch",
            "6",
            "--steps",
            "10000",
        ]
    else:
        if not (bank / "ready.json").is_file():
            raise RuntimeError("32-frame windows have not finished packing")
        parent, steps, seed = {
            "long": ("hybrid", 20000, 8131),
            "fastlong": ("compact", 16000, 7717),
            "swiftcontrol": ("swift", 4000, 3841),
            "swiftlines": ("swift", 4000, 3841),
            "recall": ("swift", 4000, 3841),
            "lag": ("swift", 4000, 3841),
            "split": ("swift", 4000, 3841),
            "streak": ("split", 6000, 8195),
        }[job]
        flags = [
            "--resume",
            WORK / (parent + ".pt"),
            "--steps",
            steps,
            "--seed",
            seed,
            "--bank",
            bank,
            "--rotate",
            2000,
            "--lr",
            0.00055 if job in ("long", "fastlong") else 0.00035,
            "--length",
            24,
            "--batch",
            4,
        ]
        if job in ("swiftlines", "split", "streak", "recall", "lag"):
            flags.append("--lines")
        if job == "lag":
            flags.append("--lag")
        if job == "recall":
            flags.append("--recall")
        if job == "split":
            flags.append("--split-display")
        if job == "streak":
            flags.append("--streaks")
    run = root / job
    if run.exists() or (WORK / (job + ".pt")).exists():
        raise FileExistsError(f"Refusing to overwrite {job}")
    invoke("train", "--out", run, *flags, *common)
    shutil.copyfile(snapshot(job, root), WORK / (job + ".pt"))
    shutil.copyfile(run / "validation.jsonl", RESULTS / job / "training.jsonl")


def evaluate(job, root, cache, failures):
    weights = WORK / (job + ".pt")
    dst = RESULTS / job
    clips = [
        root / f
        for f in ("13_kinetic_mirror_gallery.npz", "14_chromatic_lightwell.npz")
    ]
    if not (dst / "validation.csv").exists():
        invoke(
            "validation",
            snapshot(job, root),
            "--ablate",
            "--out",
            dst / "validation.csv",
        )
    if not (dst / "latency.json").exists():
        try:
            invoke(
                "benchmark", weights, "--clips", *clips, "--out", WORK, "--repeat", 40
            )
            shutil.copyfile(WORK / (job + ".json"), dst / "latency.json")
        except subprocess.CalledProcessError:
            failures.append([job, "benchmark"])
    if not (dst / "means.csv").exists():
        invoke("evaluate", weights, cache, dst / "test.csv")
        invoke("summarize", dst / "test.csv", dst / "means.csv")
    if not (dst / "resolution.csv").exists():
        invoke(
            "resolution",
            cache,
            dst,
            WORK / "trace.pt",
            WORK / "surf.pt",
            weights,
            "--start",
            13,
        )
    for name, args in [
        ("mirror", [cache, dst / "mirror.csv", weights]),
        ("color", [cache, dst / "color.csv", weights, "--start", 13]),
        ("step", [weights, dst / "step.csv"]),
        ("check", [weights, "--device", "cuda"]),
        (
            "check",
            [
                weights,
                "--height",
                1080,
                "--width",
                1920,
                "--export",
                WORK / (job + "_1080p.onnx"),
            ],
        ),
        ("preview", [weights, cache, VIDEO / job]),
    ]:
        try:
            invoke(name, *args)
        except subprocess.CalledProcessError:
            log(f"{job} {name} failed")
            failures.append([job, name])


def main(args):
    failures = []
    for job in args.jobs:
        log(f"Begin {job}")
        (RESULTS / job).mkdir(exist_ok=True, parents=True)
        try:
            if job not in ("surf", "hybrid") and not args.eval_only:
                train(job, args.root, args.bank)
            evaluate(job, args.root, args.cache, failures)
        except (subprocess.CalledProcessError, RuntimeError, FileExistsError) as error:
            log(str(error))
            failures.append([job, str(error)])
        log(f"Finished {job} so far {json.dumps(failures)}")
    log(f"Series complete with {len(failures)} failed stages")
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("bank", type=Path)
    p.add_argument(
        "jobs",
        nargs="+",
        choices=(
            "surf",
            "hybrid",
            "compact",
            "long",
            "fastlong",
            "swift",
            *PAIRED_RUNS,
            "split",
            "streak",
        ),
    )
    p.add_argument("--eval-only", action="store_true")
    main(p.parse_args())
