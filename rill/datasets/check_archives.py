"""Audit only the evaluation population. No fitting, split or training imports."""

import argparse
import csv
import itertools
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np


def audit(path):
    meta = json.loads(path.with_suffix(".json").read_text())
    t, h, w = 120, 512, 512
    assert (meta["name"], meta["width"], meta["height"], meta["num_frames"]) == (
        path.stem,
        w,
        h,
        t,
    )
    assert meta["reference_spp"] == 1024 and meta["reference_sampler"] == "multijitter"
    assert meta["base_seed"] == meta.get("reference_base_seed", meta["base_seed"])
    result = {"scene": path.stem, "base_seed": meta["base_seed"]}

    def block(x):
        return x.reshape(t, h // 16, 16, w // 16, 16, 3).mean((2, 4), dtype=np.float64)

    with np.load(path) as a:

        def array(key, shape, lo=None, hi=None):
            data = a[key]
            if data.shape != shape or not np.isfinite(data).all():
                raise ValueError(f"{path} {key}")
            if lo is not None and data.min() < lo or hi is not None and data.max() > hi:
                raise ValueError(f"Bad range {path} {key} {data.min()} {data.max()}")
            return data

        s = (t, h, w)
        rgb = (*s, 3)
        ref = array("reference", rgb, 0)
        clean = block(ref)
        result["ref_saturated"] = int((ref >= 65504).sum())
        result["ref_identical"] = int(
            sum(np.array_equal(x, y) for x, y in itertools.pairwise(ref))
        )
        del ref
        avg = array("color_8spp", rgb, 0)
        noisy = block(avg)
        del avg
        low = array("samples_4spp", (t, 4, h, w, 3), 0)
        result["ray_saturated"] = int((low >= 65504).sum())
        result["duplicates"] = sum(
            int(np.array_equal(x[i], x[j]))
            for x in low
            for i in range(4)
            for j in range(i)
        )
        result["mean8_over_ref"] = float(noisy.mean() / clean.mean())
        result["mean1_over_ref"] = float(low[:, 0].mean(dtype="f8") / clean.mean())
        result["mae16"] = float(abs(np.log1p(noisy) - np.log1p(clean)).mean())
        result["change_ref"] = float(
            abs(np.log1p(clean[-1]) - np.log1p(clean[0])).mean()
        )
        result["change_noisy"] = float(
            abs(np.log1p(noisy[-1]) - np.log1p(noisy[0])).mean()
        )
        for d in (-4, 0, 4):
            result[f"lag{d}"] = float(
                abs(np.log1p(noisy[4:-4]) - np.log1p(clean[4 + d : t - 4 + d])).mean()
            )
        del low
        result["guide_version"] = int(a.get("albedo_guide_version", 1))
        alb = array("albedo", rgb, 0, 1.001)
        inst = array("instance_id", s, 0)
        result["albedo_on_miss"] = int(np.count_nonzero(alb[inst == 0]))
        del alb
        normal = array("normal", rgb, -1.001, 1.001)
        result["bad_normals"] = sum(
            int(
                np.count_nonzero(
                    (abs((n.astype("f4") ** 2).sum(-1) - 1) > 0.01) & (k > 0)
                )
            )
            for n, k in zip(normal, inst)
        )
        del normal
        array("roughness", s, 0, 1)
        array("disocclusion", s, 0, 1)
        flow = array("motion_vectors", (*s, 2))
        assert not flow[0].any()
        depth = array("depth", s, 0)
        xyz = array("position", rgb)
        cam = array("c2w", (t, 4, 4)).astype("f8")
        fov = float(a["x_fov"].item())
    focal = w / (2 * np.tan(np.deg2rad(fov) / 2))
    yy, xx = np.indices((h, w))
    count = bad = static_bad = holds = frozen = frozen_miss = fast = bad_z = 0
    for i in range(1, t):
        same = np.array_equal(cam[i - 1], cam[i])
        holds += int(same)
        points = xyz[i].reshape(-1, 3)
        cid = inst[i]
        pose = cam[i - 1]
        z = points @ cam[i, :3, 2] - cam[i, :3, 3] @ cam[i, :3, 2]
        bad_z += int(
            (
                (abs(z.reshape(h, w) - depth[i]) > 0.0001 * np.maximum(depth[i], 1))
                & (cid > 0)
            ).sum()
        )
        old = ((points - pose[:3, 3]) @ pose[:3, :3]).reshape(h, w, 3)
        bx = w * 0.5 - 0.5 - focal * old[..., 0] / np.maximum(0.0001, old[..., 2])
        by = h * 0.5 - 0.5 - focal * old[..., 1] / np.maximum(0.0001, old[..., 2])
        u = xx + flow[i, ..., 0]
        v = yy + flow[i, ..., 1]
        dynamic = ((bx - u) ** 2 + (by - v) ** 2 > 0.25) & (cid != 0)
        fast += int(dynamic.sum())
        if not dynamic.any():
            continue
        for axis in (bx, by, u, v):
            dynamic &= (axis >= 0) & (axis <= w - 1)
        prev = inst[i - 1]
        m = cid[dynamic]
        a = prev[np.rint(v[dynamic]).astype(int), np.rint(u[dynamic]).astype(int)]
        b = prev[np.rint(by[dynamic]).astype(int), np.rint(bx[dynamic]).astype(int)]
        count += len(m)
        bad += int(np.sum(m != a))
        static_bad += int(np.sum(m != b))
        if same:
            for obj in np.unique(m):
                part = cid == obj
                if np.array_equal(part, prev == obj) and np.array_equal(
                    depth[i][part], depth[i - 1][part]
                ):
                    frozen += int((m == obj).sum())
                    frozen_miss += int(((m == obj) & (m != a)).sum())
    result.update(
        bad_depth=bad_z,
        holds=holds,
        noncamera=fast,
        compared=count,
        wrong_id_flow=bad,
        wrong_id_camera=static_bad,
        identical=frozen,
        identical_miss=frozen_miss,
    )
    print(
        path.stem,
        fast,
        count,
        bad,
        static_bad,
        frozen,
        frozen_miss,
        round(result["change_ref"], 4),
        flush=True,
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--root", type=Path, default=Path("data/test"))
    args = p.parse_args()
    paths = sorted(args.root.glob("[01][0-9]_*.npz"))
    assert [int(f.name[:2]) for f in paths] == list(range(1, 17))
    with ThreadPoolExecutor(args.workers) as pool:
        rows = list(pool.map(audit, paths))
    with args.out.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
