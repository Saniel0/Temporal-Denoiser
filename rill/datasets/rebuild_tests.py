"""Build the corrected test set beside the old captures, with fresh 1-spp baselines."""

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

LEGACY = Path("data/test")
TARGET = Path("data/test_motion_v2")
REPORT = Path("rill/results/repaired")
STAGE = Path("data/.test_motion_v2_build")
# Rebuild only scenes whose motion callback used a second traversal.
RENDER = (3, 4, 9, 10, 8, 11, 12)


def record(path, data):
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def score(path):
    """Same precision and same ray as the first Rill test. No stale vendor cache."""
    import torch

    from rill.evaluate import predict, stats, tensor
    from rill.model import load
    from src.baselines.dlss_rr import DLSSRayReconstruction
    from src.baselines.nrd_relax import NRDRelaxDenoiser
    from src.data.dataset import load_sequence_npz

    seq = load_sequence_npz(path, spp=1)
    del seq["samples_4spp"]
    with torch.inference_mode():
        clean = tensor(seq["reference"], "cuda")
        flow = tensor(seq["motion_vectors"], "cuda")
        dis = torch.as_tensor(seq["disocclusion"], device="cuda")[:, None]
        rows = []
        for name, model in [
            ("RR", DLSSRayReconstruction()),
            ("ReLAX", NRDRelaxDenoiser()),
        ]:
            out = model.denoise_sequence(seq)
            p = tensor(out.clip(0, 65504).astype("f2"), "cuda").float()
            if not torch.isfinite(p).all():
                raise ValueError(name)
            rows.append(
                {"scene": path.stem, "model": name, **stats(p, clean, flow, dis)}
            )
        for timing in sorted(Path("rill/results").glob("**/latency.json")):
            weights = Path(json.loads(timing.read_text())["model"])
            p = predict(load(weights, "cuda", True), seq)
            rows.append(
                {
                    "scene": path.stem,
                    "model": weights.stem,
                    **stats(p, clean, flow, dis),
                }
            )
    print("New comparisons", path.name, len(rows), flush=True)
    table = REPORT / (path.stem + ".csv")
    with table.with_suffix(".partial").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    table.with_suffix(".partial").replace(table)


def validate(path):
    from rill.datasets.check_archives import audit

    info = json.loads(path.with_suffix(".json").read_text())
    old = json.loads((LEGACY / (path.stem + ".json")).read_text())
    if info.get("motion_version") != 2 or info["base_seed"] != old["base_seed"]:
        raise ValueError(f"Bad replay provenance for {path}")
    if info.get("albedo_guide_version") != 2 or info.get("reference_chunk_spp") != 256:
        raise ValueError("Invalid guide or reference sampling")
    row = audit(path)
    if (
        any(
            row[k]
            for k in (
                "ref_identical",
                "duplicates",
                "albedo_on_miss",
                "bad_depth",
                "bad_normals",
                "identical_miss",
            )
        )
        or abs(row["mean8_over_ref"] - 1) > 0.05
    ):
        raise ValueError(row)
    if path.name.startswith("03_") and row["change_ref"] < 0.05:
        raise ValueError("Light did not move")
    record(REPORT / (path.stem + ".json"), row)


def inspect_bundle():
    files = sorted(LEGACY.glob("[01][0-9]_*.npz"))
    if [int(p.name[:2]) for p in files] != list(range(1, 17)):
        raise ValueError("Original archive inventory changed")
    return {int(p.name[:2]): p for p in files}


def run():
    from src.rendering.scenarios import RIGID_MOTION_SCENES, SCENARIOS

    if {int(n[:2]) for n, m in SCENARIOS.items() if m in RIGID_MOTION_SCENES} != set(
        RENDER
    ):
        raise ValueError("Rigid-motion scenario list changed")
    bundle = inspect_bundle()
    if TARGET.exists():
        raise FileExistsError(TARGET)
    REPORT.mkdir(exist_ok=True, parents=True)
    STAGE.mkdir(exist_ok=True)
    if STAGE.is_symlink():
        raise ValueError("Invalid staging directory")
    for number, src in bundle.items():
        if number in RENDER:
            continue
        for path in (src, src.with_suffix(".json")):
            link = STAGE / path.name
            if not link.exists():
                link.symlink_to(os.path.relpath(path, STAGE))
            if link.resolve() != path.resolve():
                raise ValueError(link)
    for i in RENDER:
        path = STAGE / bundle[i].name
        if path.is_symlink():
            raise ValueError(path)
        if not path.exists():
            if shutil.disk_usage(STAGE).free < 12 * 2**30:
                raise RuntimeError(
                    "Storage headroom too low. Resume after checking free space."
                )
            print("Rendering", path.stem, time.ctime(), flush=True)
            subprocess.run(
                [
                    sys.executable,
                    "-u",
                    "scripts/generate_test_suite.py",
                    "--out-dir",
                    str(STAGE),
                    "--only",
                    path.stem,
                ],
                check=True,
            )
        validate(path)
        subprocess.run(
            [sys.executable, "-m", "rill.datasets.rebuild_tests", "--score", str(i)],
            check=True,
        )
        print("Verified", path.stem, time.ctime(), flush=True)
    if len(list(STAGE.glob("*.npz"))) != 16:
        raise ValueError("Incomplete bundle")
    if TARGET.exists():
        raise FileExistsError(TARGET)
    STAGE.rename(TARGET)
    print("Complete", TARGET, time.ctime(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--score", type=int, choices=RENDER)
    args = p.parse_args()
    if args.score:
        score(STAGE / inspect_bundle()[args.score].name)
    else:
        run()
