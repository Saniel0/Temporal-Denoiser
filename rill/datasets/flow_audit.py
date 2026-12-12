"""Audit training flow against visible object motion, with no test set access."""

import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from temporal_denoiser.scripts.prepare_paired_clips import SPLIT

DATA = Path("data/train_rtx3090")


def audit(key):
    path = DATA / key
    metadata = json.loads(path.with_suffix(".json").read_text())
    with np.load(path.with_suffix(".npz")) as z:
        cams = z["c2w"].astype("f8")
        locked = np.all(cams[1:] == cams[:-1], axis=(1, 2))
        if not locked.any():
            return []
        depth = z["depth"]
        ids = z["instance_id"]
        motion = z["motion_vectors"]
    # IDs identify primary geometry. Compare only exact camera holds.
    h, w = depth.shape[1:]
    yy, xx = np.indices((h, w))
    rows = []
    for frame in np.flatnonzero(locked) + 1:
        v = motion[frame]
        moving = (np.sum(v * v, -1) > 0.25) & (ids[frame] != 0)
        x = np.rint(xx + v[..., 0]).astype(int)
        y = np.rint(yy + v[..., 1]).astype(int)
        moving &= (x >= 0) & (y >= 0) & (x < w) & (y < h)
        if not moving.any():
            continue
        cur = ids[frame]
        prev = ids[frame - 1]
        for obj in np.unique(cur[moving]):
            m = moving & (cur == obj)
            count = int(m.sum())
            if count < 64:
                continue
            was = prev == obj
            now = cur == obj
            exact = np.array_equal(was, now)
            same_z = exact and np.array_equal(depth[frame][now], depth[frame - 1][now])
            rows.append(
                {
                    "clip": key,
                    "archetype": metadata["archetype"],
                    "fixed": int(locked.all()),
                    "frame": frame,
                    "id": int(obj),
                    "pixels": count,
                    "identical_mask": int(exact),
                    "identical_depth_and_mask": int(same_z),
                    "miss_unwarped": int((~was[m]).sum()),
                    "miss_warped": int((~was[y[m], x[m]]).sum()),
                }
            )
    return rows


def main(args):
    keys = json.loads(SPLIT.read_text())["train"]
    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = [row for block in pool.map(audit, keys) for row in block]
    with args.out.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for name, group in [
        ("all", rows),
        ("fixed camera", [r for r in rows if r["fixed"]]),
    ]:
        print(name)
        for tag, test in [
            ("motion", group),
            ("same geometry", [r for r in group if r["identical_depth_and_mask"]]),
            (
                "contradiction",
                [
                    r
                    for r in group
                    if r["identical_depth_and_mask"] and r["miss_warped"] >= 8
                ],
            ),
        ]:
            print(
                tag,
                len({r["clip"] for r in test}),
                "clips",
                len(test),
                "object frames",
                *(
                    sum(r[k] for r in test)
                    for k in ("pixels", "miss_unwarped", "miss_warped")
                ),
            )
    print("clips", len(keys))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    main(p.parse_args())
