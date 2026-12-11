"""Render alternate Mirror Gallery and Lightwell ray buffers with NVIDIA STBN, using read-only test archives."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import drjit as dr
import mitsuba as mi
import numpy as np
from PIL import Image

from src.rendering.renderer import camera_with_sampler, ensure_mitsuba_variant, get_camera_matrices
from src.rendering.scenarios import SCENARIOS

SCENES = ("13_kinetic_mirror_gallery", "14_chromatic_lightwell")
CACHE = Path("results/cache/stbn")
EVAL_DATA = Path("data/evaluation_stbn")
SDK = Path("third_party/stbn")
# Preserve the emitter-to-sample mapping of the published comparisons.
EMITTER_ORDER = {
    "13_kinetic_mirror_gallery": (
        "light_strip_4", "light_strip_3", "light_strip_2", "light_strip_1", "softbox", "light_strip_0"
    ),
    "14_chromatic_lightwell": ("shaft", "window_1", "stripbox", "window_0", "wall_washer"),
}
ASSET_SHA = "f262aaa79704b913ad1ac22b11674931c5c16a788688f8ce49ec43d59eb5c747"


def prepare_atlas():
    bundle = SDK / "STBN.zip"
    if hashlib.sha256(bundle.read_bytes()).hexdigest() != ASSET_SHA:
        raise ValueError("Expected the pinned NVIDIA STBN asset bundle")
    atlas = np.empty((64, 128, 128), dtype="<u4")
    with ZipFile(bundle) as z:
        for i in range(64):
            scalar = np.asarray(Image.open(z.open(f"STBN/stbn_scalar_2Dx1Dx1D_128x128x64x1_{i}.png")), dtype=np.uint32)
            pair = np.asarray(Image.open(z.open(f"STBN/stbn_vec2_2Dx1D_128x128x64_{i}.png")), dtype=np.uint32)
            atlas[i] = scalar | (pair[..., 0] << 8) | (pair[..., 1] << 16)
    packed = SDK / "atlas.bin"
    atlas.tofile(packed)
    return packed


def build_plugin():
    mi_dir = Path(mi.__file__).parent
    dr_dir = Path(dr.__file__).parent
    nb_headers = SDK / "build-deps/nanobind/include"
    if not nb_headers.is_dir():
        import nanobind
        nb_headers = Path(nanobind.include_dir())
    plugins = SDK / "plugins"
    plugins.mkdir(parents=True, exist_ok=True)
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-shared", "-fPIC", "-O2",
                    "-I" + str(mi_dir / "include"), "-I" + str(dr_dir / "include"), "-I" + str(nb_headers),
                    "src/rendering/stbn_sampler.cpp", "-L" + str(mi_dir), "-L" + str(dr_dir),
                    "-lmitsuba", "-ldrjit-core", "-ldrjit-extra", "-o", str(plugins / "stbn.so")], check=True)


def ordered_scene(scene_dict, order):
    """Keep Mitsuba's emitter indices stable across parallel scene loads."""
    source = mi.load_dict(scene_dict)
    lights = {}
    for emitter in source.emitters():
        shape = emitter.get_shape()
        obj = shape if shape is not None else emitter
        lights[obj.id()] = obj
    if set(order) != set(lights):
        raise ValueError(f"Unexpected emitters for this scene: {list(lights)}")

    objects = [lights[key] for key in order]
    objects.extend(shape for shape in source.shapes() if shape.emitter() is None)
    objects.extend([source.sensors()[0], source.integrator()])
    props = mi.Properties("scene")
    for pos, obj in enumerate(objects):
        props[f"item_{pos:03d}"] = obj
    return mi.Scene(props)


def save_samples(name, rays, control):
    dest = EVAL_DATA / f"{name}.npz"
    EVAL_DATA.mkdir(parents=True, exist_ok=True)
    handle = NamedTemporaryFile(dir=EVAL_DATA, suffix=".partial", delete=False)
    temp = Path(handle.name)
    try:
        with handle:
            np.savez_compressed(handle, samples_4spp=rays, matched_independent_4spp=control,
                                scene=name, emitter_order=EMITTER_ORDER[name], stbn_sha256=ASSET_SHA)
        temp.replace(dest)
    finally:
        temp.unlink(missing_ok=True)
    print(f"Saved {dest}", flush=True)


def render_rays(name, atlas):
    dest = EVAL_DATA / f"{name}.npz"
    if dest.exists():
        print(f"Using retained samples in {dest}", flush=True)
        return
    EVAL_DATA.mkdir(parents=True, exist_ok=True)
    src = Path("data/test") / f"{name}.npz"
    meta = json.loads(src.with_suffix(".json").read_text())
    w, h, count = (meta[k] for k in ("width", "height", "num_frames"))
    shape = (count, 4, h, w, 3)
    required = 2 * int(np.prod(shape)) * np.dtype(np.float16).itemsize + 2**20
    free = shutil.disk_usage(EVAL_DATA).free
    if free < required:
        raise OSError(f"{name} requires {required:,} bytes for the two ray buffers, {free:,} available")
    with np.load(src, allow_pickle=False) as original:
        cameras, fov = original["c2w"], float(original["x_fov"].item())
    scene, update, _, settings = SCENARIOS[name](
        w, h, count, load_scene=lambda desc: ordered_scene(desc, EMITTER_ORDER[name])
    )
    base_seed = meta.get("base_seed", settings["base_seed"])
    params = mi.traverse(scene)
    original_sensor = scene.sensors()[0]
    sensor = camera_with_sampler(original_sensor, {
        "type": "stbn", "width": w, "sample_count": 1, "atlas": str(atlas.resolve())
    })
    if sensor.film().sample_border() or any(np.asarray(sensor.film().crop_offset())):
        raise ValueError("STBN lane coordinates require a full film without a sample border")
    cam_params = mi.traverse(sensor)
    rays = np.empty(shape, dtype=np.float16)
    control = np.empty_like(rays)
    for t in range(count):
        update(scene, params, t)
        params.update()
        c2w, _, current_fov = get_camera_matrices(scene)
        np.testing.assert_allclose(c2w, cameras[t], atol=2e-5, rtol=1e-5)
        np.testing.assert_allclose(current_fov, fov, atol=1e-4)
        cam_params["to_world"] = mi.ScalarTransform4f(cameras[t])
        cam_params.update()
        for s in range(4):
            # Native render entry point passes this seed directly to the sampler.
            image = scene.integrator().render(scene, sensor, seed=4 * t + s, spp=1)
            rgb = np.asarray(image)
            if rgb.shape != (h, w, 3) or not np.isfinite(rgb).all():
                raise ValueError(f"Invalid STBN radiance in {name}, frame {t}, ray {s}")
            rays[t, s] = np.clip(rgb, 0, 65504)
            # Reuse the same live scene and emitter ordering for the matched control.
            original_image = scene.integrator().render(
                scene, original_sensor, seed=base_seed + 1000 * t + s, spp=1
            )
            independent = np.asarray(original_image)
            if not np.isfinite(independent).all():
                raise ValueError(f"Invalid control in {name}, frame {t}, ray {s}")
            control[t, s] = np.clip(independent, 0, 65504)
        if (t + 1) % 20 == 0:
            print(f"{name}: {t + 1}/{count} STBN frames", flush=True)
    save_samples(name, rays, control)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", choices=SCENES, nargs="+", default=SCENES)
    args = parser.parse_args()
    ensure_mitsuba_variant()
    build_plugin()
    atlas = prepare_atlas()
    mi.file_resolver().prepend(str(SDK.resolve()))
    for scene in args.scenes:
        render_rays(scene, atlas)


if __name__ == "__main__":
    main()
