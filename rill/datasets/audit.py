"""Audit the current training split and the actual windows sampled by the optimizer."""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from temporal_denoiser.scripts.prepare_paired_clips import ROOT, SPLIT

DATA = Path("data/train_rtx3090")


def metadata():
    split = json.loads(SPLIT.read_text())
    ids = split["train"] + split["validation"]
    assert len(set(ids)) == len(ids) == 219
    present = {p.stem for p in DATA.glob("*.npz")}
    if present != set(ids):
        from rill.datasets.luminous import IDS, check, expanded

        split = expanded()
        ids = split["train"] + split["validation"]
        assert len(set(ids)) == len(ids) == 225
        assert present == set(ids)
        for name in IDS:
            check(name)
    meta = {i: json.loads((DATA / (i + ".json")).read_text()) for i in ids}
    assert len({m["seed"] for m in meta.values()}) == len(ids)
    for k, m in meta.items():
        assert m["name"] == k and m["albedo_guide_version"] == 2
        assert (m["reference_spp"], m["width"], m["height"], m["num_frames"]) == (
            1024,
            384,
            384,
            32,
        )
    return split, meta


def window(path):
    name = path.stem.rsplit("_", 1)[0]
    assert path.stat().st_mtime_ns >= (DATA / (name + ".npz")).stat().st_mtime_ns
    with np.load(path) as a:
        d = {k: a[k] for k in a.files}
    for key, x in d.items():
        if not np.isfinite(x).all():
            raise ValueError(f"{path} {key} non-finite")
    for key in ["albedo", "roughness"]:
        assert d[key].min() >= 0 and d[key].max() <= 1
    assert d["samples_8spp"].min() >= 0 and d["reference"].min() >= 0
    rays = d["samples_8spp"][:, :, ::2, ::2].astype("f4")
    ref = d["reference"][:, ::2, ::2].astype("f4")
    assert rays.shape[1] == 8 and ref.shape == rays[:, 0].shape
    # Compare independent reference residuals after compressing only the outliers.
    scale = max(ref.mean(), 1.0e-6)
    res = (rays - ref[:, None]) / (ref[:, None] + scale)
    res = res.clip(-10, 10).transpose(1, 0, 2, 3, 4).reshape(8, -1)
    pairs = np.corrcoef(res)[np.triu_indices(8, 1)]
    f = d["motion_vectors"][1:]
    y, x = np.indices(f.shape[1:3])
    x = np.rint(x + f[..., 0]).astype(int)
    y = np.rint(y + f[..., 1]).astype(int)
    # Alignment probe without an oracle disocclusion mask. Only in-frame tracks.
    v = (x >= 0) & (x < f.shape[2]) & (y >= 0) & (y < f.shape[1])
    i, j, k = np.where(v)
    alb = d["albedo"].astype("f4")
    a = alb[i + 1, j, k]
    error = abs(a - alb[i, y[v], x[v]]).mean()
    same = abs(a - alb[i, j, k]).mean()
    return {
        "name": name,
        "mean_ray": float(rays.mean()),
        "mean_ref": float(ref.mean()),
        "relative_bias": float((rays.mean() - ref.mean()) / scale),
        "residual_corr": float(np.median(pairs)),
        "max_corr": float(pairs.max()),
        "saturation": int((rays >= 65504).sum()),
        "zero": float((rays.max(-1) == 0).mean()),
        "motion99": float(np.quantile(np.linalg.norm(f, axis=-1), 0.99)),
        "warp": float(error),
        "no_warp": float(same),
        "valid": float(v.mean()),
    }


def main(args):
    split, meta = metadata()
    result = {}
    for part in ("validation", "train"):
        counts = {
            key: Counter(str(meta[i][key]) for i in split[part])
            for key in ("archetype", "has_moving_light", "static_cam", "cam_speed_tier")
        }
        files = [
            ROOT / part / f"{i}_{j}.npz"
            for i in split[part]
            for j in ([1] if part == "validation" else [0, 1])
        ]
        if args.partial:
            files = [p for p in files if p.exists()]
        with ThreadPoolExecutor(5) as pool:
            rows = list(pool.map(window, files))
        stats = {
            k: np.percentile([r[k] for r in rows], [0, 50, 95, 100]).tolist()
            for k in rows[0]
            if k != "name"
        }
        assert all(np.isfinite(s).all() for s in stats.values())
        result[part] = {
            "metadata": counts,
            "windows": len(rows),
            "min_median_p95_max": stats,
            "clipped": sum(r["saturation"] for r in rows),
            "means": {k: float(np.mean([r[k] for r in rows])) for k in stats},
            "outliers": sorted(
                rows, key=lambda x: abs(x["relative_bias"]), reverse=True
            )[:3],
        }
        print(part, len(rows), counts, stats, flush=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--partial", action="store_true")
    p.add_argument("output", type=Path)
    main(p.parse_args())
