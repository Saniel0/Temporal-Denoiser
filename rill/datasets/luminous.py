"""Append genuine 384p, 32-frame training sequences with self-lit curves."""

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np

from rill.datasets.flow_repair import DATA, SPLIT, fingerprint
from rill.datasets.long_windows import extract, positions

FIRST = 286
COUNT = 6
IDS = tuple(f"train_v2_{i:03d}" for i in range(FIRST, FIRST + COUNT))
EXTENDED = Path("rill/luminous_split.json")


def expanded():
    split = json.loads(SPLIT.read_text())
    if (
        set(split["train"] + split["validation"])
        != {f"train_v2_{i:03d}" for i in range(FIRST)}
        - set(json.loads(Path("src/rendering/training_exclusions.json").read_text()))
        or len(split["train"]) != 204
        or len(split["validation"]) != 15
    ):
        raise ValueError("Check original split")
    return {"train": [*split["train"], *IDS], "validation": split["validation"]}


def create_scene(i, side):
    import mitsuba as mi

    from src.rendering.renderer import make_test_sensor

    seed = 340021 + i * 79
    rng = np.random.default_rng(seed)
    tr = mi.ScalarTransform4f()

    def rgb(x):
        return {"type": "rgb", "value": np.asarray(x).tolist()}

    def finish(paint, rough):
        return {
            "type": "principled",
            "base_color": rgb(paint),
            "roughness": float(rough),
        }

    fov = 46
    scene = {
        "type": "scene",
        "integrator": {"type": "path", "max_depth": 4},
        "sensor": make_test_sensor(side, side, fov, [0, 0, -3.6], [0, 0, 0]),
        "sky": {"type": "constant", "radiance": rgb(rng.uniform(0.09, 0.34, 3))},
    }
    guides = {}

    def slab(name, center, extent, paint, rough):
        scene[name] = {
            "type": "cube",
            "bsdf": finish(paint, rough),
            "to_world": tr.translate(center).scale(extent),
        }
        guides[name] = rough

    slab(
        "backing",
        [0, 0, 0.7],
        [4.0, 3.8, 0.12],
        rng.uniform(0.022, 0.24, 3),
        float(rng.uniform(0.22, 0.78)),
    )
    # Slats and grooves are at a different depth from both ribbon layers.
    for j in range(19):
        slab(
            f"ridge_{j}",
            [(j - 9) * 0.245, 0, 0.51],
            [rng.uniform(0.01, 0.08), 3, 0.04],
            rng.uniform(0.015, 0.26, 3),
            float(rng.uniform(0.2, 0.8)),
        )

    def ribbons(k, light):
        name = f"ribbon_{k}"
        illumination = rng.uniform(0.045, 1, 3)
        paint = illumination * 0.73 if (i + k) % 2 else rng.uniform(0.02, 0.84, 3)
        rough = float(rng.uniform(0.12, 0.76))
        props = mi.Properties()
        props["bsdf"] = mi.load_dict(finish(paint, rough))
        if light:
            props["emitter"] = mi.load_dict(
                {"type": "area", "radiance": rgb(illumination * rng.uniform(3.0, 13.0))}
            )
        guides[name] = rough
        angle = rng.uniform(-np.pi, np.pi)
        a, b = np.cos(angle), np.sin(angle)
        pitch = rng.uniform(0.09, 0.24)
        freq = rng.uniform(3.0, 16.0)
        amplitude = rng.uniform(0.012, 0.13)
        v = np.linspace(-3.85, 3.85, 385)
        verts = []
        faces = []
        for j in range(-19, 20):
            center = (
                pitch * j + amplitude * np.sin(v * freq) + 0.015 * np.sin(29 * v + j)
            )
            width = 0.004 * 2 ** rng.uniform(-0.45, 2.4)
            # Front faces point towards the camera. The two sides of each
            # strip are distinct vertices at every sample of the centerline.
            u = np.stack((center - width / 2, center + width / 2), 1)
            w = v[:, None]
            z = 0.26 - 0.28 * k + 0.05 * np.sin(0.8 * w + 1.5 * j)
            xyz = np.stack(
                (a * u - b * w, b * u + a * w, np.broadcast_to(z, u.shape)), 2
            )
            offset = len(verts) * 2 * len(v)
            ix = np.arange(0, 2 * (len(v) - 1), 2) + offset
            faces.append(
                np.stack((ix, ix + 2, ix + 1, ix + 1, ix + 2, ix + 3), 1).reshape(-1, 3)
            )
            verts.append(xyz.reshape(-1, 3))
        xyz = np.concatenate(verts).astype("f4")
        triangles = np.concatenate(faces).astype("u4")
        mesh = mi.Mesh(name, len(xyz), len(triangles), props, has_vertex_normals=False)
        mesh.set_id(name)
        params = mi.traverse(mesh)
        params["vertex_positions"] = xyz.ravel()
        params["faces"] = triangles.ravel()
        params.update()
        scene[name] = mesh

    ribbons(0, True)
    ribbons(1, i % 3 == 1)
    if i % 2 == 0:
        ribbons(2, False)
    speed = (0.45, 1.1, 2.1, 3.6, 1.6, 4.7)[i]
    theta = rng.uniform(-np.pi, np.pi)

    def animate(_, params, t):
        u = (max(0, t - 8) if i % 2 == 0 else t) - 11
        d = speed * u * (2 * 3.6 * np.tan(np.deg2rad(fov / 2)) / 384)
        eye = np.array(
            [np.cos(theta) * d, np.sin(theta) * d, -3.6 + 0.1 * np.sin(theta) * d]
        )
        params["sensor.to_world"] = tr.look_at(
            origin=eye, target=eye + [0.0, 0.0, 3.6], up=[0, 1, 0]
        )
        return {}

    meta = {
        "seed": seed,
        "ray_seed": 701000 + i * 40000,
        "archetype": "luminous_curves",
        "moving_hair": False,
        "has_moving_light": False,
        "static_cam": False,
        "cam_speed_tier": ("slow", "medium", "fast", "fast", "medium", "whip_fast")[i],
        "cam_motion_profile": "hold_then_move" if i % 2 == 0 else "linear",
        "motion_version": 2,
        "motion_guide_version": 2,
        "split": "train",
        "generator": "rill.luminous/v1",
    }
    return mi.load_dict(scene), animate, guides, meta


def validate(p, side):
    from src.rendering.renderer import project_world_points

    with np.load(p) as data:
        if (
            data["reference"].shape != (32, side, side, 3)
            or data["samples_8spp"].shape != (32, 8, side, side, 3)
            or data["color_4spp_qmc"].shape != (32, side, side, 3)
        ):
            raise ValueError("Shape")
        for field in data.files:
            x = data[field]
            if not np.isfinite(x).all():
                raise ValueError((p, field))
            if field in ("roughness", "albedo") and not 0 <= x.min() <= x.max() <= 1:
                raise ValueError(field)
        paths = data["samples_8spp"]
        ref = data["reference"]
        if min(paths.min(), ref.min()) < 0 or max(paths.max(), ref.max()) >= 65504:
            raise ValueError("Bad radiance")
        if any(
            np.array_equal(paths[:, j], paths[:, k]) for j in range(8) for k in range(j)
        ):
            raise ValueError("Duplicate rays")
        ratio = float(paths.mean(dtype="f8") / ref.mean(dtype="f8"))
        if abs(1 - ratio) > 0.055:
            raise ValueError(ratio)
        pos = data["position"]
        flow = data["motion_vectors"]
        v = data["instance_id"] != 0
        cam = data["c2w"]
        fov = data["x_fov"].item()
        peaks = [0.0, 0.0]
        for i in range(32):
            y, x = np.where(v[i])
            xy = np.stack((x, y), 1) + 0.5
            for dt in range(1 + int(i > 0)):
                w2c = np.linalg.inv(cam[i - dt].astype("f8")).astype("f4").astype("f8")
                q = np.stack(
                    project_world_points(pos[i, y, x], w2c, fov, side, side)[:2], 1
                )
                peaks[dt] = max(
                    peaks[dt], float(abs(q - xy - dt * flow[i, y, x]).max())
                )
        if max(peaks) > 0.003 or not np.any(abs(flow) > 0.1):
            raise ValueError(peaks)
        return {
            "projection_px": peaks[0],
            "flow_px": peaks[1],
            "energy_ratio": ratio,
            "hits": int(v.sum()),
            "bright_fraction": float((ref.max(-1) > 1.0).mean()),
            "motion_guide_fingerprint": fingerprint(p),
        }


def render(i):
    from src.rendering.renderer import ensure_mitsuba_variant, render_and_save_sequence

    ensure_mitsuba_variant()
    name = IDS[i]
    path = DATA / (name + ".npz")
    if path.exists() or path.with_suffix(".json").exists():
        check(name)
        print("Already verified", name)
        return
    if shutil.disk_usage(DATA).free < 12 * 2**30:
        raise RuntimeError("Insufficient reserve")
    scene, move, guides, meta = create_scene(i, 384)
    with tempfile.TemporaryDirectory(dir=DATA) as dst:
        print("Rendering", name, flush=True)
        p = render_and_save_sequence(
            dst,
            name,
            scene,
            384,
            384,
            32,
            reference_spp=1024,
            update_fn=move,
            roughness_overrides=guides,
            base_seed=meta["ray_seed"],
            save_8spp_samples=True,
            include_4spp_qmc=True,
            qmc_reference=True,
            extra_meta=meta,
        )
        info = json.loads(p.with_suffix(".json").read_text())
        info.update(validate(p, 384))
        info["sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
        p.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n")
        # Hard links fail on existing destinations. Publish validated files only.
        path.hardlink_to(p)
        path.with_suffix(".json").hardlink_to(p.with_suffix(".json"))
    check(name)
    print("Verified", name, info["size_mb"], info["energy_ratio"], flush=True)


def check(name):
    p = DATA / (name + ".npz")
    info = json.loads(p.with_suffix(".json").read_text())
    if (
        info["name"] != name
        or info["generator"] != "rill.luminous/v1"
        or info["split"] != "train"
        or fingerprint(p) != info["motion_guide_fingerprint"]
        or hashlib.sha256(p.read_bytes()).hexdigest() != info["sha256"]
    ):
        raise ValueError(name)
    return info


def pack(bank):
    from rill.studies.regions import save
    from temporal_denoiser.scripts.prepare_paired_clips import ROOT
    from temporal_denoiser.scripts.prepare_paired_clips import extract as paired

    if json.loads(EXTENDED.read_text()) != expanded():
        raise ValueError("Invalid expanded split")
    dest = bank / "luminous"
    dest.mkdir(exist_ok=True)
    (ROOT / "train").mkdir(parents=True, exist_ok=True)
    records = []
    for i, name in enumerate(IDS, 264):
        info = check(name)
        extract(dest, (i, name))
        paired(("train", i, name))
        records.append(info)
    save(Path("rill/results/luminous.csv"), records)
    (dest / "ready.json").write_text(
        json.dumps({name: positions(i) for i, name in enumerate(IDS, 264)})
    )
    print("Ready", len(records), "training additions")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--render", type=int, choices=range(COUNT))
    p.add_argument("--pack", type=Path)
    p.add_argument("--split", action="store_true")
    args = p.parse_args()
    if args.split:
        EXTENDED.write_text(json.dumps(expanded(), indent=2) + "\n")
    if args.render is not None:
        render(args.render)
    if args.pack:
        pack(args.pack)
