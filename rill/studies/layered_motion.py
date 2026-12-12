"""Independently verify motion and visibility of the layered-glass test capture."""

import argparse
from pathlib import Path

import numpy as np

from rill.studies.regions import save


def centers(u):
    wiggle = np.sin(np.pi * u)
    return {
        "cube": np.array([-1.6 + 3.4 * u, 0.9 + 0.45 * wiggle, 1.1]),
        "sphere": np.array([1.6 - 3.4 * u, 1.4 - 0.45 * wiggle, 1.3]),
        "panel": np.array([-1.4 * u + 0.6 * wiggle, 1.3 + 0.35 * u, 2.5]),
    }


def audit(path):
    with np.load(path) as a:
        ids = a["instance_id"]
        pos = a["position"]
        flow = a["motion_vectors"]
        depth = a["depth"]
        cam = a["c2w"].astype("f8")
        fov = float(a["x_fov"].item())
    n, h, w = depth.shape
    focal = w / (2 * np.tan(np.deg2rad(fov) / 2))
    yy, xx = np.indices((h, w))
    tracks = {name: [] for name in centers(0)}

    def project(p):
        z = p[..., 2].clip(min=1e-5)
        return w * 0.5 - 0.5 - focal * p[..., 0] / z, h * 0.5 - 0.5 - focal * p[
            ..., 1
        ] / z

    groups = {}
    # Match each visible primary shape to its analytical surface over time.
    for i in range(1, n):
        pose = cam[i - 1]
        previous = (pos[i] - pose[:3, 3]) @ pose[:3, :3]
        bx, by = project(previous)
        u, v = xx + flow[i, ..., 0], yy + flow[i, ..., 1]
        moving = (np.hypot(u - bx, v - by) > 0.5) & (ids[i] > 0)
        for obj in np.unique(ids[i][moving]):
            m = (ids[i] == obj) & moving
            c = centers(i / (n - 1))
            p = pos[i][m]
            err = {
                "cube": abs(abs(p - c["cube"]).max(1) - 0.55),
                "sphere": abs(np.linalg.norm(p - c["sphere"], axis=1) - 0.55),
                "panel": abs(p[:, 2] - 2.5),
            }
            label = min(err, key=lambda name: np.mean(err[name]))
            if groups.setdefault(obj, label) != label:
                raise ValueError((obj, i))
    if not groups or len(set(groups.values())) != len(groups):
        raise ValueError(groups)
    for i in range(1, n):
        pose = cam[i - 1]
        for obj, label in groups.items():
            m = ids[i] == obj
            if not m.any():
                continue
            c = centers(i / (n - 1))[label]
            p = pos[i][m]
            residual = p - c
            geom = {
                "cube": abs(abs(residual).max(1) - 0.55),
                "sphere": abs(np.linalg.norm(residual, axis=1) - 0.55),
                "panel": abs(residual[:, 2]),
            }[label]
            q = (residual + centers((i - 1) / (n - 1))[label] - pose[:3, 3]) @ pose[
                :3, :3
            ]
            x, y = project(q)
            distance = np.hypot(
                x - xx[m] - flow[i, ..., 0][m], y - yy[m] - flow[i, ..., 1][m]
            )
            xi, yi = np.rint(x).astype(int), np.rint(y).astype(int)
            inside = (xi >= 0) & (yi >= 0) & (xi < w) & (yi < h)
            key = yi[inside], xi[inside]
            wrong = ids[i - 1][key] != obj
            z = depth[i - 1][key]
            blocked = wrong & (z > 0) & (z < q[inside, 2] - 0.01)
            tracks[label].append(
                (
                    geom,
                    distance,
                    int(inside.sum()),
                    int(wrong.sum()),
                    int(blocked.sum()),
                )
            )
    for label, seq in tracks.items():
        if not seq:
            continue
        g, d, inside, bad, occ = zip(*seq)
        g, d = np.concatenate(g), np.concatenate(d)
        yield {
            "object": label,
            "visible_frames": len(seq),
            "points": len(g),
            "surface_max": g.max(),
            "flow_p99": np.quantile(d, 0.99),
            "flow_max": d.max(),
            "in_frame": sum(inside),
            "wrong_id": sum(bad),
            "closer_hit": sum(occ),
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    rows = list(audit(args.archive))
    save(args.out, rows)
    for row in rows:
        print(row)
