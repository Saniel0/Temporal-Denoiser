"""Measure OptiX, NPPD and candidate checkpoints on the fixed seed-validation crops."""

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from temporal_denoiser.data.training_clips import split_sequences
from src.metrics.evaluator import SequenceEvaluator, auto_exposure_for_reference


def prepare(item):
    index, path, cache = item
    target = cache / path.name
    if target.exists():
        return target
    rng = np.random.default_rng(907 + index)
    with np.load(path, allow_pickle=False) as archive:
        t, y, x = [
            rng.integers(n - s + 1) for n, s in ((32, 8), (384, 128), (384, 128))
        ]
        clip = slice(t, t + 8), slice(y, y + 128), slice(x, x + 128)
        seq = {
            key: archive[key][clip].copy()
            for key in (
                "reference",
                "position",
                "albedo",
                "normal",
                "depth",
                "roughness",
                "motion_vectors",
                "disocclusion",
            )
        }
        seq["c2w"] = archive["c2w"][clip[0]]
        seq["samples_4spp"] = archive["samples_8spp"][
            clip[0], :4, clip[1], clip[2]
        ].copy()
        temp = target.with_suffix(".partial")
        with temp.open("wb") as out:
            np.savez(out, **seq)
        temp.replace(target)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/train_rtx3090"))
    parser.add_argument(
        "--cache", type=Path, default=Path("temporal_denoiser/cache/stage4_val_1729")
    )
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--baselines", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    _, val = split_sequences(args.data)
    with ThreadPoolExecutor(4) as pool:
        paths = list(pool.map(prepare, [(i, p, args.cache) for i, p in enumerate(val)]))
    methods = []
    if args.baselines:
        from src.baselines import NPPDDenoiser, OptiXTemporalDenoiser

        ox = OptiXTemporalDenoiser()
        nppd = {
            s: NPPDDenoiser(variant=name)
            for s, name in ((1, "small_2_spp"), (4, "small_4_spp"))
        }
        methods.extend(
            [
                ("OptiX-Temporal", lambda seq, s: ox.denoise_sequence(seq)),
                ("NPPD-Small", lambda seq, s: nppd[s].denoise_sequence(seq, spp=s)),
            ]
        )
    if args.weights:
        from temporal_denoiser.inference import Stage4Denoiser

        model = Stage4Denoiser(args.weights, "cuda")

        def spatial(seq, spp):
            return np.concatenate(
                [
                    model.denoise_sequence({k: v[t : t + 1] for k, v in seq.items()})
                    for t in range(len(seq["color"]))
                ]
            )

        methods.extend(
            [
                ("Stage4", lambda seq, s: model.denoise_sequence(seq)),
                ("Stage4-reset", spatial),
            ]
        )
    if not methods:
        parser.error("Choose --weights, --baselines, or both")
    ev = SequenceEvaluator(fvvdp_device="cuda")
    with args.output.open("x", newline="") as out:
        writer = None
        for p in paths:
            with np.load(p, allow_pickle=False) as a:
                seq = {
                    k: a[k].astype("f4") if k != "disocclusion" else a[k]
                    for k in a.files
                }
            exp = auto_exposure_for_reference(seq["reference"])
            for spp in (1, 4):
                seq["color"] = seq["samples_4spp"][:, :spp].mean(1)
                for name, predict in methods:
                    pred = predict(seq, spp)
                    metrics = ev.evaluate(
                        pred,
                        seq["reference"],
                        seq["motion_vectors"],
                        seq["disocclusion"],
                        exposure=exp,
                        flip_stride=2,
                        compute_fvvdp=False,
                    )
                    metrics.pop("FovVideoVDP")
                    row = dict(sequence=p.stem, spp=spp, method=name, **metrics)
                    if writer is None:
                        writer = csv.DictWriter(out, fieldnames=row)
                        writer.writeheader()
                    writer.writerow(row)
            out.flush()
            print(p.stem, flush=True)


if __name__ == "__main__":
    main()
