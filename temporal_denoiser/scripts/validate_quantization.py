"""Screen explicit quantization profiles on the fixed 22-sequence validation split."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from temporal_denoiser.scripts.prepare_paired_clips import ROOT, SPLIT


def validate(control, candidates, output):
    models = [control, *candidates]
    if len({p.stem for p in models}) != len(models):
        raise ValueError("Model stems must identify the profiles uniquely")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    opts.log_severity_level = 3
    sessions = [
        ort.InferenceSession(str(p), opts, providers=["CPUExecutionProvider"])
        for p in models
    ]
    with output.open("x", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "sequence",
                "spp",
                "model",
                "Log-L1",
                "tGrad",
                "tFlicker",
                "log_to_control",
            ]
        )
        for n in json.loads(SPLIT.read_text())["validation"]:
            with np.load(
                ROOT / "validation" / f"{n}_1.npz", allow_pickle=False
            ) as data:
                rays = data["samples_8spp"]
                ref = np.log1p(data["reference"].astype("f4"))
                guides = [
                    data[k]
                    for k in (
                        "albedo",
                        "normal",
                        "depth",
                        "roughness",
                        "motion_vectors",
                    )
                ]
                guides = [x[..., None] if x.ndim == 3 else x for x in guides]
            for spp in (1, 4):
                rgb = rays[:, :spp].mean(1, dtype="f4")
                frames = np.concatenate([rgb, *guides], axis=-1, dtype="f4").transpose(
                    0, 3, 1, 2
                )
                for i, (p, session) in enumerate(zip(models, sessions, strict=True)):
                    state = np.zeros_like(frames[:1, :11])
                    predictions = []
                    for frame in frames:
                        y, state = session.run(
                            None, {"frame": frame[None], "history": state}
                        )
                        predictions.append(y[0])
                    log = np.log1p(np.stack(predictions).transpose(0, 2, 3, 1))
                    if not np.isfinite(log).all() or not np.isfinite(state).all():
                        raise FloatingPointError((n, spp, p))
                    if i == 0:
                        baseline = log
                    error = log - ref
                    writer.writerow(
                        [
                            n,
                            spp,
                            p.stem,
                            np.abs(error).mean(),
                            np.abs(np.diff(error, axis=0)).mean(),
                            np.abs(np.diff(error, n=2, axis=0)).mean(),
                            np.abs(log - baseline).mean(),
                        ]
                    )
            file.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, required=True, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    validate(args.control, args.candidates, args.output)
