"""Compare single-frame classical filters on fixed crops from held-out training scenes."""

import csv
import json
import sys
from pathlib import Path

import flip_evaluator
import numpy as np
from skimage.restoration import denoise_nl_means

from src.baselines import SpatialAtrousDenoiser
from src.metrics.evaluator import auto_exposure_for_reference
from temporal_denoiser.scripts.compare_stage4_validation import prepare


def nonlocal_means(color, strength):
    # Compress HDR range for patch distances and estimate bandwidth from this frame.
    scale = max(float(color.mean()), 1e-6)
    encoded = np.log1p(color / scale)
    h, w = encoded.shape[:2]
    crop = encoded[:h // 2 * 2, :w // 2 * 2]
    detail = (crop[::2, ::2] - crop[1::2, ::2] - crop[::2, 1::2] + crop[1::2, 1::2]) * 0.5
    sigma = max(float(np.median(np.abs(detail))) / 0.67449, 1e-3)
    filtered = denoise_nl_means(encoded, patch_size=5, patch_distance=6,
                                h=strength * sigma, sigma=sigma, channel_axis=-1)
    return scale * np.expm1(filtered)


def main():
    cache = Path("temporal_denoiser/cache/stage4_val_1729")
    audit = json.loads(Path("temporal_denoiser/runs/audit.json").read_text())
    family = {row["name"]: row["archetype"] for row in audit}
    split = json.loads(Path("temporal_denoiser/data/active_split.json").read_text())
    cache.mkdir(parents=True, exist_ok=True)
    paths = [prepare((i, Path("data/train_rtx3090") / f"{name}.npz", cache))
             for i, name in enumerate(split["validation"])]
    groups = {}
    for path in sorted(paths):
        groups.setdefault(family[path.stem], []).append(path)
    if len(groups) != 11 or any(len(paths) != 2 for paths in groups.values()):
        raise ValueError("Expected two held-out seeds for each of the 11 scene families")

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["split", "family", "scene", "spp", "filter", "HDR-FLIP", "Log-L1"])
    configs = [(1, 4), (2, 2), (2, 6), (3, 2), (3, 6), (4, 2), (4, 6),
               (4, 12), (4, 24), (5, 6), (5, 12), (5, 24)]
    for group, paths in sorted(groups.items()):
        for split, path in zip(("selection", "confirmation"), paths, strict=True):
            with np.load(path, allow_pickle=False) as archive:
                # Identical frames, guides, rays and reference exposure for every method.
                seq = {key: archive[key][[2, 6]].astype("f4") for key in ("albedo", "normal", "depth")}
                reference = archive["reference"].astype("f4")
                exposure = auto_exposure_for_reference(reference)
                ref = reference[[2, 6]]
                rays = archive["samples_4spp"][[2, 6]].astype("f4")
            for spp in (1, 4):
                seq["color"] = rays[:, :spp].mean(axis=1)
                outputs = {"Noisy": seq["color"]}
                for levels, sigma in configs:
                    model = SpatialAtrousDenoiser(levels, sigma, "cuda")
                    outputs[f"atrous-{levels}-{sigma}"] = model.denoise_sequence(seq)
                for strength in (0.8, 1.2):
                    outputs[f"NLM-{strength}"] = np.stack([nonlocal_means(c, strength) for c in seq["color"]])
                for label, pred in outputs.items():
                    flips = [flip_evaluator.evaluate(r * exposure, p * exposure, "HDR", inputsRGB=False,
                             applyMagma=False, computeMeanError=True)[1] for r, p in zip(ref, pred, strict=True)]
                    writer.writerow([split, group, path.stem, spp, label, np.mean(flips),
                                     np.abs(np.log1p(ref) - np.log1p(pred)).mean()])


if __name__ == "__main__":
    main()
