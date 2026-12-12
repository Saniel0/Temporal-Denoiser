"""Short motion-v2 renders of training and validation scenes with visible rigid edges."""

import argparse
import csv
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np

from rill.datasets.inspect_train import DATA, partitions

ROOT = Path("data/rill_rigid_v2")
SOURCES = {
    "train": (176, 33, 99, 187, 249, 194, 95, 62, 241, 166, 199, 47, 113),
    "validation": (121, 128, 3),
}
SIZE = 128
COUNT = 32


# Preserve each retained source's original ray seed after filtering.
SEED_SLOTS = {"train": (*range(8), 10, 12, 13, 14, 15), "validation": (0, 1, 3)}


def recipe(part, index):
    if part not in SOURCES or not 0 <= index < len(SOURCES[part]):
        raise ValueError(index)
    source = f"train_v2_{SOURCES[part][index]:03}"
    if partitions()[source] != part:
        raise ValueError(source)
    m = json.loads((DATA / (source + ".json")).read_text())
    return {
        "name": f"{part}_{source}",
        "source": source,
        "split": part,
        "archetype": m["archetype"],
        "seed": m["seed"],
        "ray_seed": 470000000
        + (SEED_SLOTS[part][index] + (100 if part == "validation" else 0)) * 100000,
        "motion_version": 2,
        "frames": COUNT,
        "width": SIZE,
        "spp": 1024,
    }


def check_meta(meta, file):
    with np.load(file) as a:
        info = json.loads(str(a["info"]))
        if (
            any(info[k] != v for k, v in meta.items())
            or info["projection"] > 0.01
            or info["flow"] > 0.001
            or info["moved"] < 100
        ):
            raise ValueError(f"Unexpected rigid sequence {file}")
        return info


def clips(part):
    paths = []
    for i in range(len(SOURCES[part])):
        meta = recipe(part, i)
        path = ROOT / part / (meta["name"] + ".npz")
        check_meta(meta, path)
        paths.append(path)
    return paths


def validate(data, rigs, mapping):
    from src.rendering.renderer import project_world_points

    if not all(np.isfinite(v).all() for v in data.values()):
        raise ValueError("Nonfinite pass")
    ref, samples = data["reference"], data["samples_8spp"]
    if (
        ref.shape != (COUNT, SIZE, SIZE, 3)
        or samples.shape != (COUNT, 8, SIZE, SIZE, 3)
        or min(ref.min(), samples.min()) < 0
        or max(ref.max(), samples.max()) >= 65504
        or any(
            np.array_equal(samples[:, j], samples[:, k])
            for j in range(8)
            for k in range(j)
        )
    ):
        raise ValueError("Invalid ray sample")
    ratio = float(samples.mean(dtype="f8") / ref.mean(dtype="f8"))
    if abs(ratio - 1) > 0.05:
        raise ValueError(ratio)
    xyz, ids, cam, mv, fov = (
        data[k] for k in ("position", "instance_id", "c2w", "motion_vectors", "x_fov")
    )

    def project(p, t):
        w2c = np.linalg.inv(cam[t].astype("f8")).astype("f4").astype("f8")
        return np.stack(project_world_points(p, w2c, fov.item(), SIZE, SIZE)[:2], -1)

    peak = motion = surface = 0.0
    moved = wrong = still = 0
    for t in range(COUNT):
        y, x = np.nonzero(ids[t])
        xy = np.stack([x, y], -1) + 0.5
        peak = max(peak, float(abs(project(xyz[t, y, x], t) - xy).max()))
        for name, (kind, residual, delta) in rigs.items():
            obj = mapping[name]
            y, x = np.nonzero(ids[t] == obj)
            if not len(x):
                continue
            p = xyz[t, y, x].astype("f8")
            surface = max(surface, float(residual(p - delta[t]).max()))
            if not t:
                continue
            xy = np.stack([x, y], -1) + 0.5
            back = project(p + (delta[t - 1] - delta[t]), t - 1)
            motion = max(motion, float(abs(back - xy - mv[t, y, x]).max()))
            if kind not in ("Cube", "Sphere") or not name.startswith("obj_"):
                continue
            anchor = project(p, t - 1)
            use = (
                (abs(anchor - back).max(-1) > 0.25)
                & (np.minimum(anchor, back) >= 0.5).all(-1)
                & (np.maximum(anchor, back) <= SIZE - 0.5).all(-1)
            )

            def misses(q, use=use, t=t, obj=obj):
                u, v = np.rint(q[use] - 0.5).astype(int).T
                return int((ids[t - 1, v, u] != obj).sum())

            moved += int(use.sum())
            wrong += misses(back)
            still += misses(anchor)
    if peak > 0.01 or motion > 0.001 or surface > 0.0001 or moved < 100:
        raise ValueError((peak, motion, surface, moved))
    return {
        "projection": peak,
        "flow": motion,
        "surface": surface,
        "moved": moved,
        "wrong": wrong,
        "camera_only": still,
        "energy": ratio,
    }


def render(part, i):
    import drjit as dr

    from rill.datasets.verify_poses import poses
    from src.rendering.renderer import SequenceRenderer, ensure_mitsuba_variant
    from src.rendering.train_generator import build_random_training_scene

    ensure_mitsuba_variant()
    meta = recipe(part, i)
    folder = ROOT / part
    folder.mkdir(exist_ok=True, parents=True)
    file = folder / (meta["name"] + ".npz")
    if file.exists():
        check_meta(meta, file)
        return
    if shutil.disk_usage(folder).free < 15 * 2**30:
        raise RuntimeError("Low disk space")
    # Reconstruct the analytic paths independently of the renderer traversal.
    rig = poses(meta)
    scene, move, guide, info = build_random_training_scene(
        meta["seed"], SIZE, SIZE, COUNT, meta["archetype"], motion_version=2
    )
    if info["moving_hair"]:
        raise ValueError("Only rigid scenes")
    renderer = SequenceRenderer(scene, SIZE, SIZE, guide)
    print("Rendering", file, flush=True)
    seq = renderer.render_sequence(
        COUNT,
        reference_spp=1024,
        update_fn=move,
        base_seed=meta["ray_seed"],
        save_8spp_samples=True,
        qmc_reference=True,
        include_4spp_qmc=True,
        verbose=False,
    )
    meta.update(validate(seq, rig, renderer.name_to_compact))
    with tempfile.NamedTemporaryFile(dir=folder) as f:
        np.savez_compressed(f, **seq, info=json.dumps(meta))
        f.flush()
        check_meta(meta, f.name)
        file.hardlink_to(f.name)
    dr.sync_thread()
    dr.flush_malloc_cache()
    print(
        "Verified", file, meta["moved"], meta["wrong"], meta["camera_only"], flush=True
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=(*SOURCES, "report"))
    parser.add_argument("indices", type=int, nargs="*")
    args = parser.parse_args()
    if args.part == "report":
        rows = [
            check_meta(recipe(part, i), p)
            for part in SOURCES
            for i, p in enumerate(clips(part))
        ]
        with Path("rill/results/rigid.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    else:
        if not 1 <= len(args.indices) <= 4:
            raise ValueError("Use one to four renders per process")
        for i in args.indices:
            render(args.part, i)
