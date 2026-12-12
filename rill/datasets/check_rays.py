"""Test whether recorded positions actually project to their originating pixels."""

import argparse
import json
from pathlib import Path

import numpy as np

from rill.datasets.inspect_train import DATA, fingerprint, partitions
from rill.datasets.verify_poses import poses


def offsets(meta, row):
    objects = {
        k: v["object"] for k, v in row["objects"].items() if v.get("kind") == "Cube"
    }
    if not objects:
        return {}
    rig = poses(meta)
    return {k: rig[v][-1] for k, v in objects.items()}


def projection(cam, xyz, ids, fov):
    from src.rendering.renderer import project_world_points

    h, w = ids.shape[1:]
    yy, xx = np.indices((h, w)) + 0.5
    error = np.zeros(ids.shape, np.float32)
    depth = np.zeros_like(error)
    for t, c in enumerate(cam):
        x, y, z = project_world_points(
            xyz[t].reshape(-1, 3), np.linalg.inv(c.astype("f8")), fov, w, h
        )
        error[t] = np.maximum(
            abs(x.reshape(xx.shape) - xx), abs(y.reshape(yy.shape) - yy)
        )
        depth[t] = z.reshape(xx.shape)
    error[ids == 0] = 0
    return error, depth


def verify(row):
    name = row["name"]
    path = DATA / (name + ".npz")
    if row["source"] != fingerprint(path) or row["split"] != partitions()[name]:
        raise ValueError(name)
    meta = json.loads(path.with_suffix(".json").read_text())
    shift = offsets(meta, row)
    with np.load(path) as a:
        ids, cam, xyz, fov, z = (
            a[k] for k in ("instance_id", "c2w", "position", "x_fov", "depth")
        )
    err, depth = projection(cam, xyz, ids, fov.item())
    hit = ids != 0
    row["n_hits"] = int(hit.sum())
    row["depth_error"] = float(abs(z[hit] - depth[hit]).max())
    row["before_px"] = float(err.max())
    row["bad_px"] = int((err > 0.01).sum())
    if shift:
        for k, d in shift.items():
            t, y, x = np.nonzero(ids == int(k))
            xyz[t, y, x] = xyz[t, y, x].astype("f8") - d[t]
        corrected, _ = projection(cam, xyz, ids, fov.item())
        for k, d in shift.items():
            obj = row["objects"][k]
            m = ids == int(k)
            original = err[m]
            trial = corrected[m]
            obj.update(before_px=float(original.max()), unshifted_px=float(trial.max()))
            if trial.max() < 0.01 and original.max() > 0.01:
                obj.update(decision="stale_vertices", xyz_delta=d.tolist())
                err[m] = trial
            elif original.max() < 0.01 and trial.max() > 0.01:
                obj["decision"] = "moving"
            else:
                obj["decision"] = "review"
    row["after_px"] = float(err.max())
    row["unexplained"] = {
        str(k): int(n)
        for k, n in zip(*np.unique(ids[err > 0.01], return_counts=True), strict=True)
    }
    return row


def main():
    import drjit as dr
    import mitsuba as mi

    mi.set_variant("llvm_ad_rgb")
    dr.set_thread_count(2)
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
        print(
            name,
            [v["decision"] for v in row["objects"].values()],
            round(row["before_px"], 5),
            round(row["after_px"], 5),
            row["unexplained"],
            flush=True,
        )
        dr.sync_thread()
        dr.flush_malloc_cache()


if __name__ == "__main__":
    main()
