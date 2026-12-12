"""Small independent train/validation set with closed, faceted dielectric solids.

No benchmark scene code, paths, parameters or assets. Run on the render host.
"""

import argparse
import hashlib
import json
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path("data/rill_facets_v2")
SIZE = 128
LENGTH = 32
COUNTS = {"train": 16, "validation": 4}


def recipe(split, index):
    if split not in COUNTS or not 0 <= index < COUNTS[split]:
        raise ValueError("Invalid split or clip")
    code = (0 if split == "train" else 100) + index
    return {
        "name": f"{split}_{index:02}",
        "split": split,
        "geometry_seed": 17003421 + code,
        "ray_seed": 350000000 + code * 100000,
        "mode": ("fixed", "slide", "turn", "both")[index % 4],
        "size": SIZE,
        "length": LENGTH,
        "spp": 1024,
        "version": 2,
    }


def cut_stone(rng, held):
    # Convex superellipse cross-sections. Rings run from camera to rear.
    n = int(rng.choice([9, 15, 27, 42] if not held else [12, 33]))
    theta = np.arange(n) * 2 * np.pi / n + rng.uniform(-0.3, 0.3)
    power = rng.uniform(0.28, 1.08)
    xy = np.stack([np.cos(theta), np.sin(theta)], -1)
    xy = np.sign(xy) * abs(xy) ** power
    xy *= rng.uniform([0.44, 0.50], [0.96, 1.05])
    d = rng.uniform(0.06, 0.25)
    b = rng.uniform(0.035, 0.22)
    verts = []
    faces = []
    rings = [
        (1 - b, -d),
        (1 - b * 0.2, -d * 0.71),
        (1, -d * 0.3),
        (1, d * 0.56),
        (1 - b * 0.66, d),
    ]
    for k, (scale, z) in enumerate(rings):
        for x, y in xy * scale:
            verts.append((x, y, z))
        if k:
            for i in range(n):
                a = (k - 1) * n + i + 1
                c = (k - 1) * n + ((i + 1) % n) + 1
                faces.extend([(a, c, c + n), (a, c + n, a + n)])
    end = (len(rings) - 1) * n
    for i in range(2, n):
        faces.extend([(1, i + 1, i), (end + 1, end + i, end + i + 1)])
    return "".join(f"v {x:.8f} {y:.8f} {z:.8f}\n" for x, y, z in verts) + "".join(
        f"f {i} {j} {k}\n" for i, j, k in faces
    )


def check_identity(meta, split, index):
    expected = recipe(split, index)
    if any(meta.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Wrong split, seed or clip for {expected['name']}")
    rng = np.random.default_rng(expected["geometry_seed"])
    obj = cut_stone(rng, split == "validation")
    if meta.get("mesh_sha256") != hashlib.sha256(obj.encode()).hexdigest():
        raise ValueError(f"Wrong mesh for {expected['name']}")


def clips(split):
    """Resolve only the expected split and reject renamed or redirected clips."""
    for i in range(COUNTS[split]):
        item = recipe(split, i)
        path = ROOT / split / (item["name"] + ".npz")
        if path.absolute() != path.resolve():
            raise ValueError("Expected a regular local training archive")
        with np.load(path) as raw:
            meta = json.loads(str(raw["info"]))
        check_identity(meta, split, i)
        yield path, meta


def scene_for(item, obj):
    import mitsuba as mi

    from src.rendering.renderer import RigidAnimator, make_test_sensor

    rng = np.random.default_rng(item["geometry_seed"])
    u = rng.uniform
    T = mi.ScalarTransform4f
    shape = cut_stone(rng, item["split"] == "validation")
    obj.write_text(shape)
    fov = u(32, 45)
    alpha = float(u(0.044, 0.22))
    rz = float(u(-65, 65))
    yaw = float(u(-26, 26))
    sc = {
        "type": "scene",
        "integrator": {"type": "path", "max_depth": 9, "rr_depth": 5},
        "sensor": make_test_sensor(SIZE, SIZE, fov, [0.0, 0.0, -3.2], [0.0, 0.0, 0.0]),
        "stone": {
            "type": "obj",
            "filename": str(obj),
            "face_normals": True,
            "to_world": T().rotate([0, 1, 0], yaw).rotate([0, 0, 1], rz),
            "bsdf": {
                "type": "roughdielectric",
                "alpha": alpha,
                "int_ior": float(u(1.37, 1.64)),
                "ext_ior": 1.0,
            },
        },
    }

    # A matte relief behind the crystal and a dark surround. Light arriving
    # through the rear face moves separately from the reflected light.
    def rgb(values):
        return {"type": "rgb", "value": np.asarray(values).tolist()}

    def diffuse():
        return {"type": "diffuse", "reflectance": rgb(u(0.09, 0.75, 3))}

    def panel(x, y, z, angle, w, h):
        return (
            T()
            .translate([float(x), float(y), float(z)])
            .rotate([0, 0, 1], float(angle))
            .rotate([0, 1, 0], 180)
            .scale([float(w), float(h), 1.0])
        )

    sc["back"] = {
        "type": "rectangle",
        "to_world": panel(0, 0, 2.1, 0, 6, 6),
        "bsdf": diffuse(),
    }
    for j in range(7):
        sc[f"sliver{j}"] = {
            "type": "rectangle",
            "bsdf": diffuse(),
            "to_world": panel(
                (j - 3) * 0.42,
                u(-0.31, 0.31),
                1.97 - 0.04 * j,
                u(-34, 34),
                u(0.016, 0.14),
                2.6,
            ),
        }
    sc["env"] = {"type": "constant", "radiance": rgb(u(0.007, 0.066, 3))}

    def light(world):
        c = u(0.05, 0.46, 3)
        c[rng.integers(3)] = 1
        return {
            "type": "rectangle",
            "to_world": world,
            "emitter": {"type": "area", "radiance": rgb(c * u(3.2, 16.0))},
        }

    sc["rear"] = light(
        panel(
            0, u(-0.51, 0.51), u(0.75, 1.36), u(-69, 69), u(0.045, 0.34), u(0.45, 1.3)
        )
    )
    sc["key"] = light(
        T()
        .translate([0.0, float(u(0.84, 1.6)), -1.7])
        .rotate([1, 0, 0], 33)
        .scale([float(u(0.3, 1.25)), float(u(0.05, 0.35)), 1])
    )
    sc["fill"] = light(
        T().translate([-1.9, -0.9, -1.1]).rotate([0, 1, 0], 54).scale([0.32, 1.3, 1])
    )
    scene = mi.load_dict(sc)
    anim = RigidAnimator(mi.traverse(scene))
    for name in ("stone", "rear", "key"):
        anim.register_shape(name)
    sign = float(rng.choice([-1, 1]))
    travel = float(u(0.52, 1.28))
    phase = float(u(-1.1, 1.1))
    pan = item["mode"] in ("slide", "both")
    rotate = item["mode"] in ("turn", "both")

    def update(scene, params, t):
        # SequenceRenderer updates its own traversal after this callback.
        # Editing a second traversal can leave the rendered mesh stationary
        # while analytical flow and vertices move.
        anim.params = params
        s = (t / (LENGTH - 1) - 0.5) * 2 * sign
        offset = travel * s if pan else 0
        anim.set_camera([offset, offset * 0.14, -3.2], [offset * 0.41, 0, 0])
        delta = (
            T()
            .translate([0.37 * s, 0.10 * s, 0])
            .rotate([0, 0, 1], s * 36)
            .rotate([0, 1, 0], s * 17)
            if rotate
            else T()
        )
        return {
            "stone": anim.apply_delta("stone", delta),
            "rear": anim.apply_delta(
                "rear",
                T().translate([1.13 * s, float(0.26 * np.sin(3 * s + phase)), 0]),
            ),
            "key": anim.apply_delta(
                "key", T().translate([float(-1.6 * np.sin(s * 1.83 + phase)), 0, 0])
            ),
        }

    return scene, update, alpha, hashlib.sha256(shape.encode()).hexdigest()


def generate(split, index):
    import drjit as dr

    from src.rendering.renderer import (
        SequenceRenderer,
        ensure_mitsuba_variant,
        render_reference_frame,
    )

    ensure_mitsuba_variant()
    meta = recipe(split, index)
    dst = ROOT / split
    dst.mkdir(parents=True, exist_ok=True)
    file = dst / (meta["name"] + ".npz")
    if file.exists():
        with np.load(file) as old:
            info = json.loads(str(old["info"]))
            if not all(info[k] == v for k, v in meta.items()):
                raise ValueError(f"Incompatible existing file {file}")
        return
    if shutil.disk_usage(dst).free < 12 * 2**30:
        raise RuntimeError("Low disk space")
    start = time.monotonic()
    with tempfile.TemporaryDirectory() as temp:
        scene, update, alpha, sha = scene_for(meta, Path(temp) / "solid.obj")
        renderer = SequenceRenderer(scene, SIZE, SIZE, {"stone": alpha})
        seq = renderer.render_sequence(
            LENGTH,
            reference_spp=meta["spp"],
            update_fn=update,
            base_seed=meta["ray_seed"],
            save_8spp_samples=True,
            qmc_reference=True,
            verbose=False,
        )
        # One independent target replicate at the last frame for a noise check.
        rep = render_reference_frame(
            scene, SIZE, SIZE, 1024, meta["ray_seed"] + 71000, qmc_reference=True
        )
        mask = seq["instance_id"] == renderer.name_to_compact["stone"]
        if meta["mode"] == "turn" and np.array_equal(mask[0], mask[-1]):
            raise ValueError("The rotating silhouette did not move")
        if not 0.015 < mask.mean() < 0.9 or np.any(seq["albedo"][mask] != 0):
            raise ValueError(f"Bad coverage or diffuse guide {mask.mean()}")
        if not np.allclose(seq["roughness"][mask], alpha, atol=0.0002):
            raise ValueError("Incorrect roughness")
        data = {
            k: seq[k]
            for k in (
                "reference",
                "samples_8spp",
                "albedo",
                "normal",
                "depth",
                "roughness",
                "motion_vectors",
                "albedo_guide_version",
            )
        }
        if any(not np.isfinite(v).all() for v in data.values()) or any(
            np.max(v) >= 65504 for v in (data["reference"], data["samples_8spp"], rep)
        ):
            raise ValueError("Nonfinite or clipped output")
        meta.update(mesh_sha256=sha, roughness=alpha, coverage=float(mask.mean()))
        with tempfile.NamedTemporaryFile(dir=dst) as f:
            np.savez_compressed(f, **data, info=json.dumps(meta), replicate=rep)
            f.flush()
            # Publish once, only after the archive is complete.
            file.hardlink_to(f.name)
    dr.sync_thread()
    dr.flush_malloc_cache()
    print(
        meta["name"],
        meta["mode"],
        "coverage",
        round(meta["coverage"], 3),
        "MiB",
        round(file.stat().st_size / 2**20, 2),
        "seconds",
        round(time.monotonic() - start, 1),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=COUNTS)
    p.add_argument("start", type=int)
    p.add_argument("count", type=int, choices=range(1, 5))
    a = p.parse_args()
    for i in range(a.start, a.start + a.count):
        generate(a.split, i)
