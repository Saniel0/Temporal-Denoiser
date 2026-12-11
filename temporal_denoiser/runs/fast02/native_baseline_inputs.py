"""Render individual input rays and first-hit guides for two native 1080p timing windows."""

import argparse
from pathlib import Path

import numpy as np

STARTS = (0, 60)
LENGTH = 16


def prepare(scene_name, directory):
    import mitsuba as mi

    from src.rendering.renderer import SequenceRenderer
    from temporal_denoiser.runs.fp16_speed01.compare_videos import (
        HEIGHT,
        WIDTH,
        widescreen_scene,
    )

    scene, update, roughness, _ = widescreen_scene(scene_name)
    renderer = SequenceRenderer(scene, WIDTH, HEIGHT, roughness_overrides=roughness)
    native = np.load(directory / f"{scene_name}.npy", mmap_mode="r")
    count = LENGTH * len(STARTS)
    work = directory / scene_name
    work.mkdir(exist_ok=False)

    def mapped(key, shape, dtype):
        return np.lib.format.open_memmap(
            work / f"{key}.npy", mode="w+", dtype=dtype, shape=(count, *shape)
        )

    rays = mapped("rays", (4, HEIGHT, WIDTH, 3), "f2")
    position = mapped("position", (HEIGHT, WIDTH, 3), "f4")
    ids = mapped("instance_id", (HEIGHT, WIDTH), "u2")
    cameras = mapped("c2w", (4, 4), "f4")
    indices = [start + i for start in STARTS for i in range(LENGTH)]
    idx = {t: i for i, t in enumerate(indices)}
    delta = []
    for t in range(indices[-1] + 1):
        update(scene, renderer.params, t)
        renderer.params.update()
        if t not in idx:
            continue
        i = idx[t]
        gb = renderer._extract_gbuffers({})
        position[i], ids[i], cameras[i] = gb["pos_w"], gb["instance_id"], gb["c2w"]
        for sample in range(4):
            seed = int(scene_name[:2]) * 1000 + 42 + t * 1000 + sample
            rgb = np.array(mi.render(scene, spp=1, seed=seed), dtype="f4")
            np.nan_to_num(rgb, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
            rays[i, sample] = rgb.clip(0, 65504)
        delta.append(
            float(np.abs(rays[i].mean(0, dtype="f4") - native[t, :, :, :3]).mean())
        )
    for array in (rays, position, ids, cameras):
        array.flush()
    np.save(work / "x_fov.npy", gb["x_fov"])
    print(
        scene_name,
        "frames",
        count,
        "mean absolute rerender RGB difference",
        np.mean(delta),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("scenes", nargs="+")
    args = p.parse_args()
    for scene in args.scenes:
        prepare(scene, args.directory)
