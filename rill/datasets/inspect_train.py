"""Verify camera motion and pre-animation surface positions independently of labels."""

import argparse
import json
from pathlib import Path

import numpy as np

from rill.datasets.flow_repair import DATA, SPLIT, fingerprint


def partitions():
    s = json.loads(SPLIT.read_text())
    out = {name: k for k in ("train", "validation") for name in s[k]}
    if len(out) != 286 or len(s["train"]) != 264 or len(s["validation"]) != 22:
        raise ValueError("Invalid training split")
    return out


def camera(cam, pts, fov, t):
    from src.rendering.renderer import project_world_points

    # Match the FP32 matrix boundary used by SequenceRenderer.
    w2c = np.linalg.inv(cam[t - 1].astype("f8")).astype("f4").astype("f8")
    return [
        v.reshape(384, 384)
        for v in project_world_points(pts[t].reshape(-1, 3), w2c, fov, 384, 384)
    ]


def replay(meta, cam, pts, ids, different):
    import drjit as dr
    import mitsuba as mi

    from src.rendering.renderer import build_shape_lookup
    from src.rendering.train_generator import build_random_training_scene

    scene, move, guide, _ = build_random_training_scene(
        meta["seed"], 384, 384, 32, meta["archetype"], motion_version=1
    )
    _, names, _ = build_shape_lookup(scene, guide)
    hits = {}
    for obj in np.unique(ids[different]):
        if not obj:
            raise ValueError("Miss in primary mask")
        # No update has run yet. Trace from recorded camera to observed surface.
        t, y, x = np.nonzero((ids == obj) & different)
        target = pts[t, y, x]
        origin = cam[t, :3, 3]
        orig = mi.Point3f(np.ascontiguousarray(origin.T))
        direct = mi.Vector3f(np.ascontiguousarray((target - origin).T))
        si = scene.ray_intersect(mi.Ray3f(orig, dr.normalize(direct)))
        dist = np.linalg.norm(np.array(si.p).T - target, axis=-1)
        shape = np.asarray(dr.reinterpret_array(mi.UInt32, si.shape))
        uid = int(np.bincount(shape.astype(int)).argmax())
        name = names.get(uid, "unidentified")
        same = (shape == uid) & (dist < 0.0005)
        hits[str(obj)] = {
            "name": name,
            "sites": len(t),
            "match": int(same.sum()),
            "frames": len(np.unique(t)),
            "median_mm": float(1000 * np.nanmedian(dist)),
            "labels": int((shape == uid).sum()),
        }
    # Check that the inferred shapes were actually requested to translate.
    params = mi.traverse(scene)
    moved = move(scene, params, 31)
    for rec in hits.values():
        rec["rigid"] = rec["name"] in moved
    return hits


def inspect(name):
    path = DATA / (name + ".npz")
    meta = json.loads(path.with_suffix(".json").read_text())
    if meta["name"] != name or meta.get("motion_version", 1) != 1:
        raise ValueError(name)
    with np.load(path) as a:
        ids, pts, cam, flow, fov = (
            a[k] for k in ["instance_id", "position", "c2w", "motion_vectors", "x_fov"]
        )
    if flow.shape != (32, 384, 384, 2) or flow[0].any() or not np.isfinite(flow).all():
        raise ValueError(name)
    dy, dx = np.indices((384, 384)) + 0.5
    err = np.zeros_like(ids, dtype="f4")
    for t in range(1, len(ids)):
        x, y, _ = camera(cam, pts, fov.item(), t)
        err[t] = np.max(abs(np.stack((x - dx, y - dy), -1).astype("f4") - flow[t]), -1)
    err[ids == 0] = 0
    different = err > 0.0005
    rec = {
        "name": name,
        "split": partitions()[name],
        "source": fingerprint(path),
        "type": meta["archetype"],
        "moving_hair": meta["moving_hair"],
        "light": meta["has_moving_light"],
        "max_px": float(err.max()),
        "residual": int(((err > 0) & ~different).sum()),
        "objects": {},
    }
    if different.any():
        rec["objects"] = replay(meta, cam, pts, ids, different)
    return rec


def main():
    import drjit as dr
    import mitsuba as mi

    mi.set_variant("llvm_ad_rgb")
    dr.set_thread_count(3)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("indices", type=int, nargs="+")
    opts = p.parse_args()
    opts.out.mkdir(exist_ok=True, parents=True)
    for i in opts.indices:
        name = f"train_v2_{i:03}"
        dst = opts.out / (name + ".json")
        if dst.exists():
            if json.loads(dst.read_text())["source"] != fingerprint(
                DATA / (name + ".npz")
            ):
                raise ValueError(name)
            continue
        row = inspect(name)
        dst.with_suffix(".tmp").write_text(
            json.dumps(row, indent=2, allow_nan=False) + "\n"
        )
        dst.with_suffix(".tmp").replace(dst)
        print(name, row["type"], row["residual"], row["objects"], flush=True)
        dr.sync_thread()
        dr.flush_malloc_cache()


if __name__ == "__main__":
    main()
