"""Measure detail preservation on additional true 64/128-spp renders of validation seeds."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from temporal_denoiser.data.training_clips import split_sequences


def render_inputs(path, dest):
    import mitsuba as mi

    from src.rendering.renderer import SequenceRenderer, ensure_mitsuba_variant
    from src.rendering.train_generator import build_random_training_scene

    ensure_mitsuba_variant()
    meta = json.loads(path.with_suffix(".json").read_text())
    scene, update, roughness, extra = build_random_training_scene(
        meta["seed"], 384, 384, 32, meta["archetype"],
        motion_version=meta.get("motion_version", 1),
    )
    inputs64, inputs128 = [], []

    def render_high_samples(scene, params, t):
        transforms = update(scene, params, t)
        params.update()
        seed = 12000000 + meta["seed"] + 3 * t
        a = np.asarray(mi.render(scene, spp=64, seed=seed)).copy()
        b = np.asarray(mi.render(scene, spp=64, seed=seed + 1)).copy()
        inputs64.append(a)
        inputs128.append((a + b) * 0.5)
        return transforms

    # Render the independent reference, motion and guides in the same scene instance.
    # A regenerated seed can produce a different mapping of random paths to emitters.
    renderer = SequenceRenderer(scene, 384, 384, roughness_overrides=roughness)
    rendered = renderer.render_sequence(
        num_frames=6,
        reference_spp=1024,
        update_fn=render_high_samples,
        custom_prev_pos_fn=extra.get("custom_prev_pos_fn"),
        base_seed=25000000 + meta["seed"],
        include_8spp=False,
        verbose=False,
    )
    if meta.get("motion_guide_version") == 2:
        # Keep the replayed paths and use the repaired geometry for the exact
        # same cameras. Refuse a different primary surface or camera path.
        with np.load(path, allow_pickle=False) as saved:
            for key in ("normal", "c2w"):
                np.testing.assert_array_equal(rendered[key], saved[key][:6])
            for key in ("depth", "motion_vectors", "disocclusion"):
                rendered[key] = saved[key][:6].copy()
    payload = {
        key: rendered[key]
        for key in (
            "reference",
            "albedo",
            "normal",
            "depth",
            "roughness",
            "motion_vectors",
            "disocclusion",
        )
    }
    payload.update(spp64=np.stack(inputs64), spp128=np.stack(inputs128))
    temp = dest.with_suffix(".partial")
    with temp.open("wb") as f:
        np.savez(f, **payload)
    temp.replace(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/train_rtx3090"))
    parser.add_argument(
        "--cache", type=Path, default=Path("temporal_denoiser/cache/stage4_high_spp_v2")
    )
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    from temporal_denoiser.inference import Stage4Denoiser
    from src.metrics.evaluator import SequenceEvaluator, auto_exposure_for_reference

    model = Stage4Denoiser(args.weights, "cuda")
    ev = SequenceEvaluator(fvvdp_device="cuda")
    val = split_sequences(args.data)[1]
    archs = ("baffled_gi", "glossy_parallax", "pbr_textured")
    with args.output.open("x", newline="") as out:
        writer = None
        for arch in archs:
            path = next(
                p
                for p in val
                if json.loads(p.with_suffix(".json").read_text())["archetype"] == arch
            )
            dest = args.cache / path.name
            if not dest.exists():
                render_inputs(path, dest)
            with np.load(dest) as z:
                seq = {key: z[key] for key in z.files}
            exp = auto_exposure_for_reference(seq["reference"])
            for spp in (64, 128):
                seq["color"] = seq[f"spp{spp}"]
                for method, prediction in (
                    ("Noisy", seq["color"]),
                    ("Stage4", model.denoise_sequence(seq)),
                ):
                    scores = ev.evaluate(
                        prediction,
                        seq["reference"],
                        seq["motion_vectors"],
                        seq["disocclusion"],
                        exposure=exp,
                        flip_stride=1,
                        compute_fvvdp=False,
                    )
                    scores.pop("FovVideoVDP")
                    row = dict(
                        sequence=path.stem,
                        archetype=arch,
                        spp=spp,
                        method=method,
                        **scores,
                    )
                    if writer is None:
                        writer = csv.DictWriter(out, fieldnames=row)
                        writer.writeheader()
                    writer.writerow(row)
            out.flush()
            print(arch, path.stem, flush=True)


if __name__ == "__main__":
    main()
