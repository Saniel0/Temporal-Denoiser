"""Read repaired training guides or replay the historical hold-only correction."""

import argparse
import csv
import hashlib
import json
import tempfile
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from rill.datasets.flow_audit import DATA, SPLIT
from rill.datasets.long_windows import SHAPE, positions

OVERLAYS = Path("data/rill_motion_v1")


def fingerprint(path):
    """Match the original geometry and motion arrays, even if a file is renamed."""
    with zipfile.ZipFile(path) as a:
        headers = [
            (k, a.getinfo(k + ".npy").file_size, a.getinfo(k + ".npy").CRC)
            for k in (
                "instance_id",
                "depth",
                "c2w",
                "normal",
                "motion_vectors",
                "disocclusion",
            )
        ]
    return hashlib.sha256(json.dumps(headers).encode()).hexdigest()


def corrected_guides(name, folder=OVERLAYS):
    """Load full-length training flow and disocclusion with the hold repair."""
    if name not in json.loads(SPLIT.read_text())["train"]:
        raise ValueError("Corrections apply only to training")
    path = DATA / (name + ".npz")
    with np.load(path) as a:
        flow = a["motion_vectors"]
        dis = a["disocclusion"]
    meta = json.loads(path.with_suffix(".json").read_text())
    if meta.get("motion_guide_version") == 2:
        if meta["motion_guide_fingerprint"] != fingerprint(path):
            raise ValueError("Repaired motion fingerprint mismatch")
        return flow, dis
    if meta.get("motion_version") == 2:
        return flow, dis
    info = json.loads((folder / "manifest.json").read_text())
    if name in info:
        with np.load(folder / (name + ".npz")) as patch:
            if fingerprint(path) != info[name]["source"] or str(patch["key"]) != name:
                raise ValueError("Training archive no longer matches correction")
            index = patch["index"]
            if len(index) != info[name]["count"]:
                raise ValueError("Wrong number of corrections")
            flow.reshape(-1, 2)[index] = 0
            dis.reshape(-1)[index] = patch["disocclusion"]
    return flow, dis


def correction(ids, z, cam, frame, obj):
    if (
        frame <= 0
        or frame >= len(ids)
        or not np.array_equal(cam[frame], cam[frame - 1])
    ):
        raise ValueError("Not a camera hold")
    m = ids[frame] == obj
    if obj <= 0 or not m.any() or not np.array_equal(m, ids[frame - 1] == obj):
        raise ValueError("Changing silhouette")
    if not np.array_equal(z[frame][m], z[frame - 1][m]):
        raise ValueError("Changing depth")
    return m


def repair_copy(x, indices):
    if (
        x.shape != SHAPE
        or not x.flags.owndata
        or not x.flags.c_contiguous
        or isinstance(x, np.memmap)
    ):
        raise ValueError("Expected a private contiguous training window")
    x.reshape(-1, 37)[indices, -2:] = 0
    return x


def build(args):
    names = json.loads(SPLIT.read_text())["train"]
    allowed = set(names)
    items = defaultdict(list)
    with args.audit.open() as f:
        for r in csv.DictReader(f):
            if r["clip"] not in allowed:
                raise ValueError("Only training IDs are allowed")
            if int(r["identical_depth_and_mask"]) and int(r["miss_warped"]) >= 8:
                items[r["clip"]].append((int(r["frame"]), int(r["id"])))
    corrections = {}
    if args.full:
        args.full.mkdir(parents=True, exist_ok=False)
    manifests = {}
    changed = 0
    for i, name in enumerate(names):
        if name not in items:
            continue
        with np.load(DATA / (name + ".npz")) as a:
            z, ids, cam = a["depth"], a["instance_id"], a["c2w"]
        masks = np.zeros(ids.shape, bool)
        for t, obj in items[name]:
            masks[t] |= correction(ids, z, cam, t, obj)
        if args.full:
            path = DATA / (name + ".npz")
            with np.load(path) as a:
                normal = a["normal"].astype("f4")
                dis = a["disocclusion"]
            # At the identical pixel, bounds, positive depth, instance and
            # depth checks already hold. Keep the renderer's normal criterion.
            if masks[0].any() or (z[masks] <= 0).any():
                raise ValueError("Invalid stationary projection")
            anchor = normal[1:][masks[1:]]
            previous = normal[:-1][masks[1:]]
            repaired = (anchor * previous).sum(-1) <= 0.85
            idx = np.flatnonzero(masks).astype("i4")
            with tempfile.NamedTemporaryFile(dir=args.full) as f:
                np.savez_compressed(f, key=name, index=idx, disocclusion=repaired)
                f.flush()
                (args.full / (name + ".npz")).hardlink_to(f.name)
            manifests[name] = {
                "source": fingerprint(path),
                "count": len(idx),
                "changed_disocclusion": int((dis[masks] != repaired).sum()),
            }
        for k, (y, x) in enumerate(positions(i)):
            where = np.flatnonzero(masks[:, y : y + 128, x : x + 128]).astype("i4")
            if len(where):
                changed += len(where)
                corrections[f"{name}_{k}"] = where
    print(
        len(items),
        "clips flagged,",
        len(corrections),
        "affected crops,",
        changed,
        "sites out of",
        len(names) * 2 * np.prod(SHAPE[:3]),
        flush=True,
    )
    if not changed:
        raise ValueError("No matching corrections")
    if args.full:
        (args.full / "manifest.json").write_text(json.dumps(manifests, indent=2) + "\n")
        for key in manifests:
            flow, dis = corrected_guides(key, args.full)
            with np.load(args.full / (key + ".npz")) as a:
                idx = a["index"]
                if np.any(flow.reshape(-1, 2)[idx]) or not np.array_equal(
                    dis.reshape(-1)[idx], a["disocclusion"]
                ):
                    raise ValueError("Failed correction check")
        print(
            "verified full training overlays",
            len(manifests),
            sum(r["count"] for r in manifests.values()),
            sum(r["changed_disocclusion"] for r in manifests.values()),
        )
    np.savez_compressed(args.out, **corrections)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("audit", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--full", type=Path, help="Fresh directory for full-resolution correction files"
    )
    build(p.parse_args())
