"""Identify the archived shape from flow and test both poses against all its hits."""

import argparse
import json
from pathlib import Path

import numpy as np

from rill.datasets.inspect_train import DATA, fingerprint, partitions


def geometry(shape):
    import mitsuba as mi

    params = mi.traverse(shape)
    kind = shape.class_name()
    if kind in ("Sphere", "Rectangle"):
        matrix = np.asarray(params["to_world"].matrix, dtype="f8").reshape(4, 4)
        centre = matrix[:3, 3].copy()
        inv = np.linalg.inv(matrix[:3, :3]).T.copy()

        def residual(points):
            local = (points - centre) @ inv
            if kind == "Sphere":
                return abs(np.linalg.norm(local, axis=-1) - 1)
            return np.maximum(abs(local[:, 2]), abs(local[:, :2]).max(-1) - 1)
    elif kind == "Cube":
        v = np.asarray(params["vertex_positions"], dtype="f8").reshape(-1, 3)
        f = np.asarray(params["faces"]).reshape(-1, 3)
        a, b, c = v[f].transpose(1, 0, 2)
        n = np.cross(b - a, c - a)
        n /= np.linalg.norm(n, axis=1)[:, None]
        centre = v.mean(0)
        inv = n.T / abs(((a - centre) * n).sum(-1))

        def residual(points):
            return abs(abs((points - centre) @ inv).max(-1) - 1)
    else:
        raise ValueError(kind)
    return kind, residual


def poses(meta):
    import mitsuba as mi

    from src.rendering.train_generator import build_random_training_scene

    scene, move, _, _ = build_random_training_scene(
        meta["seed"], 384, 384, 32, meta["archetype"], motion_version=1
    )
    params = mi.traverse(scene)
    first = move(scene, params, 0)
    geom = {sh.id(): geometry(sh) for sh in scene.shapes() if sh.id() in first}
    if geom.keys() != first.keys():
        raise ValueError(meta["name"])
    track = [first] + [move(scene, params, t) for t in range(1, 32)]
    return {k: (*geom[k], np.array([p[k][:3, 3] for p in track])) for k in first}


def check(key, rigs, ids, cam, pts, fov, mv):
    from src.rendering.renderer import project_world_points

    t, y, x = np.nonzero(ids == int(key))
    xyz = pts[t, y, x].astype("f8")
    # Translation paths are different per instance. Match them to archived
    # compact IDs without assuming CPU and CUDA load shapes in the same order.
    costs = {}
    for name, (kind, residual, delta) in rigs.items():
        worst = 0.0
        for j in np.unique(t[t > 0]):
            q = np.flatnonzero(t == j)
            q = q[:: max(1, len(q) // 16)]
            d = delta[j - 1] - delta[j]
            if np.all(abs(d) <= 1.0e-6):
                d = np.zeros(3)
            w2c = np.linalg.inv(cam[j - 1].astype("f8")).astype("f4").astype("f8")
            u, v, _ = project_world_points(xyz[q] + d, w2c, fov, 384, 384)
            guess = np.stack([u - x[q] - 0.5, v - y[q] - 0.5], -1).astype("f4")
            worst = max(worst, float(abs(guess - mv[j, y[q], x[q]]).max()))
            if worst > 0.001:
                break
        costs[name] = worst
    candidates = [k for k, v in costs.items() if v <= 0.001]
    if len(candidates) != 1:
        return {
            "decision": "review",
            "possible": candidates,
            "best_px": min(costs.values(), default=None),
        }
    k = candidates[0]
    kind, residual, delta = rigs[k]
    original = residual(xyz)
    moved = residual(xyz - delta[t])
    decision = "review"
    if original.max() < 0.0001 and moved.max() > 0.0005:
        decision = "static"
    elif moved.max() < 0.0001 and original.max() > 0.0005:
        decision = "moving"
    return {
        "object": k,
        "kind": kind,
        "decision": decision,
        "flow_error": costs[k],
        "points": len(xyz),
        "at_rest": float(original.max()),
        "translated": float(moved.max()),
        "outside_translated": int((moved > 0.0005).sum()),
        "outside_rest": int((original > 0.0005).sum()),
    }


def verify(row):
    name = row["name"]
    path = DATA / (name + ".npz")
    if row["source"] != fingerprint(path) or row["split"] != partitions()[name]:
        raise ValueError(name)
    if not row["objects"]:
        return row
    meta = json.loads(path.with_suffix(".json").read_text())
    rigs = poses(meta)
    with np.load(path) as a:
        args = (
            a["instance_id"],
            a["c2w"],
            a["position"],
            a["x_fov"].item(),
            a["motion_vectors"],
        )
    for k, obj in row["objects"].items():
        obj.update(check(k, rigs, *args))
        if (
            obj["decision"] == "review"
            and row["moving_hair"]
            and obj["name"] == "hair_tuft"
        ):
            obj["decision"] = "deforming"
    return row


def main():
    import drjit as dr
    import mitsuba as mi

    mi.set_variant("llvm_ad_rgb")
    dr.set_thread_count(3)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("indices", type=int, nargs="+")
    opts = p.parse_args()
    opts.out.mkdir(exist_ok=True, parents=True)
    for i in opts.indices:
        name = f"train_v2_{i:03}.json"
        path = opts.source / name
        dst = opts.out / name
        if dst.exists():
            continue
        row = verify(json.loads(path.read_text()))
        dst.with_suffix(".tmp").write_text(
            json.dumps(row, indent=2, allow_nan=False) + "\n"
        )
        dst.with_suffix(".tmp").replace(dst)
        print(name, [v["decision"] for v in row["objects"].values()], flush=True)
        dr.sync_thread()
        dr.flush_malloc_cache()


if __name__ == "__main__":
    main()
