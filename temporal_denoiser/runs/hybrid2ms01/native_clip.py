"""Generate a short independent 1080p timing sequence under a server scratch path."""

import argparse
from pathlib import Path

import numpy as np

from src.rendering.renderer import SequenceRenderer
from temporal_denoiser.runs.fp16_speed01.compare_videos import widescreen_scene


def render(path, name="13_kinetic_mirror_gallery"):
    scene, update, roughness, meta = widescreen_scene(name)
    renderer = SequenceRenderer(scene, 1920, 1080, roughness_overrides=roughness)
    start = 48
    seq = renderer.render_sequence(
        12,
        reference_spp=1,
        include_8spp=False,
        base_seed=meta["base_seed"] + 1000 * start,
        update_fn=lambda sc, params, t: update(sc, params, t + start),
    )
    fields = (
        "samples_4spp",
        "albedo",
        "normal",
        "depth",
        "roughness",
        "motion_vectors",
    )
    with path.open("xb") as f:
        np.savez(f, **{k: seq[k] for k in fields})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument(
        "--scene",
        choices=["13_kinetic_mirror_gallery", "14_chromatic_lightwell"],
        default="13_kinetic_mirror_gallery",
    )
    args = p.parse_args()
    render(args.path, args.scene)
