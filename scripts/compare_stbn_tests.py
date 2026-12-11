"""Score matched STBN and independent rays for Mirror Gallery and Lightwell and encode their STBN videos."""
import argparse
import csv
import json
from pathlib import Path

import flip_evaluator
import numpy as np

from scripts.generate_visuals import _panel_labels, comparison_images
from scripts.render_stbn_tests import CACHE, EVAL_DATA, SCENES
from src.data.dataset import load_sequence_npz
from src.metrics.evaluator import auto_exposure_for_reference, warp_sequence_frames
from temporal_denoiser.scripts.preview_stage4 import encode


def scores(image, seq, log_ref, exposure):
    ref = seq["reference"]
    errors = np.log1p(image.astype(np.float32)) - log_ref
    valid = ~seq["disocclusion"][1:]
    warped = warp_sequence_frames(errors, seq["motion_vectors"])
    temporal = np.abs(errors[1:] - warped[1:]) * valid[..., None]
    flip = [flip_evaluator.evaluate(ref[t] * exposure, image[t].astype(np.float32) * exposure,
                                    "HDR", inputsRGB=False, applyMagma=False, computeMeanError=True)[1]
            for t in range(0, len(ref), 16)]
    return dict(hdr_flip=float(np.mean(flip)), log_l1=float(np.abs(errors).mean()),
                tWarp_gt=float(temporal.sum(dtype=np.float64) / (3 * valid.sum())),
                tFlicker=float(np.abs(errors[2:] - 2 * errors[1:-1] + errors[:-2]).mean()),
                mean_rgb_ratio=float(image.mean(dtype=np.float64) / ref.mean(dtype=np.float64)))


def compare(name, spp):
    scene = Path("data/test") / f"{name}.npz"
    meta = json.loads(scene.with_suffix(".json").read_text())
    seq = load_sequence_npz(scene, spp=spp)
    with np.load(scene) as z:
        exposure = (float(z["comparison_exposure"].item()) if "comparison_exposure" in z
                    else auto_exposure_for_reference(seq["reference"]))
    log_ref = np.log1p(seq["reference"])
    rows = []
    labels = _panel_labels(spp, meta["reference_spp"], meta.get("reference_sampler"))
    with np.load(EVAL_DATA / f"{name}.npz", allow_pickle=False) as evaluation:
        stbn = evaluation["samples_4spp"]
        control = evaluation["matched_independent_4spp"]
    archived = seq["samples_4spp"]
    expected = (len(log_ref), 4, *log_ref.shape[1:])
    if control.shape != expected or stbn.shape != expected:
        raise ValueError(f"Incorrect ray array dimensions for {name}")
    same = all(np.array_equal(a[:spp], b[:spp]) for a, b in zip(control, archived, strict=True))
    for sampling, rays in (("archived_independent", archived), ("matched_independent", control), ("stbn", stbn)):
        if sampling == "matched_independent" and same:
            rows.extend([dict(r, sampling=sampling) for r in rows if r["sampling"] == "archived_independent"])
            continue
        seq["samples_4spp"] = rays
        seq["color"] = rays[:, :spp].mean(axis=1, dtype=np.float32)
        images = comparison_images(scene, spp, seq)
        for label, image in zip(labels[:-1], images[:-1], strict=True):
            metrics = scores(image, seq, log_ref, exposure)
            if not np.isfinite(list(metrics.values())).all():
                raise FloatingPointError(f"Invalid metrics: {name} {spp} {sampling} {label}")
            rows.append(dict(scene=name, spp=spp, sampling=sampling, method=label.split("  |")[0],
                             matched_rays_equal_archive=same, **metrics))
        if sampling == "stbn":
            dest = Path("results/videos/stbn")
            dest.mkdir(parents=True, exist_ok=True)
            stbn_labels = [labels[0] + " STBN", *labels[1:]]
            encode(dest / f"{name}_stbn_{spp}spp.mp4", list(zip(stbn_labels, images, strict=True)),
                   exposure, crf=13, columns=5)
        del images, image
        print(name, spp, sampling, "scored", flush=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    file = CACHE / f"{name}_{spp}spp.csv"
    with file.with_suffix(".tmp").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    file.with_suffix(".tmp").replace(file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", required=True, choices=SCENES)
    parser.add_argument("--spp", type=int, required=True, choices=(1, 4))
    args = parser.parse_args()
    compare(args.scene, args.spp)
