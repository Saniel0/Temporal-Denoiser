"""Re-render matched native reference evidence for pose 59 of the two timing clips."""

import argparse
from pathlib import Path

import numpy as np

SCENES = {"gallery": "13_kinetic_mirror_gallery", "lightwell": "14_chromatic_lightwell"}


def prepare(clip, name, output, replicate=False):
    import mitsuba as mi

    from src.rendering.renderer import SequenceRenderer, multijitter_reference_sensor
    from temporal_denoiser.runs.fp16_speed01.compare_videos import widescreen_scene

    scene, update, roughness, meta = widescreen_scene(name)
    h, w = 1080, 1920
    renderer = SequenceRenderer(scene, w, h, roughness_overrides=roughness)
    cameras, ids = [], []
    with np.load(clip) as stored:
        depth = stored["depth"]
        normal = stored["normal"]
    for i, t in enumerate(range(48, 60)):
        update(scene, renderer.params, t)
        renderer.params.update()
        guide = renderer._extract_gbuffers({})
        # Ensure camera and surface masks are matched to the actual archived inputs.
        np.testing.assert_allclose(guide["depth"], depth[i], rtol=2.0e-5, atol=1.0e-4)
        np.testing.assert_allclose(
            guide["normal"].astype(normal.dtype), normal[i], rtol=1.0e-3, atol=1.0e-3
        )
        cameras.append(guide["c2w"])
        ids.append(guide["instance_id"])
    sensor = multijitter_reference_sensor(scene.sensors()[0])
    acc = np.zeros((h, w, 3), "f4")
    # Keep the 2.07 M-pixel wavefront below the VRAM limit and sum in linear FP32.
    seed = meta["base_seed"] + 59000 + 999 + (6403001 if replicate else 0)
    for i in range(64):
        sample = np.array(
            mi.render(scene, sensor=sensor, spp=16, seed=seed + 97 * i), dtype="f4"
        )
        acc += np.maximum(np.nan_to_num(sample, nan=0.0, posinf=0.0, neginf=0.0), 0)
        if (i + 1) % 16 == 0:
            print(name, "reference paths per pixel", (i + 1) * 16, flush=True)
    reference = (acc / 64).clip(0, 65504).astype("f2")
    tmp = output.with_suffix(".partial")
    with tmp.open("wb") as stream:
        np.savez(
            stream,
            reference=reference,
            reference_spp=1024,
            base_seed=seed,
            pose=59,
            c2w=cameras,
            instance_id=ids,
            x_fov=guide["x_fov"],
        )
    tmp.replace(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("key", choices=SCENES)
    p.add_argument("clip", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--replicate",
        action="store_true",
        help="Render a disjoint high-spp reference for detail-band reliability",
    )
    args = p.parse_args()
    prepare(args.clip, SCENES[args.key], args.output, args.replicate)
