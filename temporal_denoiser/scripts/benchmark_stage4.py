"""Evaluate a frozen checkpoint with the same sequence protocol as run_benchmarks."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from temporal_denoiser.inference import Stage4Denoiser
from src.metrics.evaluator import SequenceEvaluator, auto_exposure_for_reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/test"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scenes", nargs="*")
    parser.add_argument("--spps", type=int, nargs="+", choices=(1, 4), default=[1, 4])
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue a benchmark of the same frozen checkpoint",
    )
    args = parser.parse_args()
    files = sorted(args.data.glob("*.npz"))
    if args.scenes:
        files = [p for p in files if p.stem in args.scenes]
    if not files:
        raise ValueError("No matching test scenes")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Stage4Denoiser(args.weights, device)
    evaluator = SequenceEvaluator(fvvdp_device=device, fps=24)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    fingerprint = dict(
        weights_sha256=hashlib.sha256(args.weights.read_bytes()).hexdigest(),
        data=str(args.data.resolve()),
        files=[p.stem for p in files],
        spps=args.spps,
    )
    metadata = args.output.with_suffix(".manifest.json")
    done = set()
    if args.resume and args.output.exists():
        if json.loads(metadata.read_text()) != fingerprint:
            raise ValueError("Checkpoint or evaluation set differs from existing rows")
        with args.output.open() as previous:
            rows = list(csv.DictReader(previous))
            for row in rows:
                if not all(
                    np.isfinite(float(row[k]))
                    for k in ("HDR-FLIP", "FovVideoVDP", "tWarp_gt", "tFlicker")
                ):
                    raise ValueError(f"Incomplete row {row}")
                done.add((row["scenario"], int(row["spp"])))
        mode = "a"
    else:
        mode = "x"
    with args.output.open(mode, newline="") as out:
        if mode == "x":
            metadata.write_text(json.dumps(fingerprint, indent=2))
        writer = None
        for path in files:
            todo = [spp for spp in args.spps if (path.stem, spp) not in done]
            if not todo:
                continue
            with np.load(path, allow_pickle=False) as archive:
                seq = {
                    key: archive[key]
                    for key in (
                        "albedo",
                        "normal",
                        "depth",
                        "roughness",
                        "motion_vectors",
                    )
                }
                samples = archive["samples_4spp"].astype("f4")
                ref = archive["reference"].astype("f4")
                disocc = archive["disocclusion"]
            exposure = auto_exposure_for_reference(ref)
            for spp in todo:
                seq["color"] = samples[:, :spp].mean(axis=1)
                pred, ms = model.denoise_timed(seq)
                metrics = evaluator.evaluate(
                    pred,
                    ref,
                    seq["motion_vectors"],
                    disocc,
                    exposure=exposure,
                    flip_stride=4 if len(ref) >= 64 else 2,
                )
                if not all(np.isfinite(list(metrics.values()))):
                    raise ValueError(f"{path.stem}: non-finite benchmark metrics")
                row = dict(
                    scenario=path.stem,
                    spp=spp,
                    method=model.name,
                    ms_per_frame=ms,
                    exposure=exposure,
                    **metrics,
                )
                if writer is None:
                    writer = csv.DictWriter(out, fieldnames=row)
                    if out.tell() == 0:
                        writer.writeheader()
                writer.writerow(row)
                out.flush()
                print(path.stem, spp, metrics, flush=True)


if __name__ == "__main__":
    main()
