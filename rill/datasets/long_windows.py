"""Pack two new spatial windows per train ID, spanning all 32 frames. RAM only."""

import argparse
import json
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from temporal_denoiser.scripts.prepare_paired_clips import FIELDS, SPLIT

DATA = Path("data/train_rtx3090")
SHAPE = (32, 128, 128, 37)


def positions(index):
    rng = np.random.default_rng(87330 + index)
    a = rng.integers(0, 257, size=2)
    # Disjoint in at least one direction, with origins spanning the whole film.
    while True:
        b = rng.integers(0, 257, size=2)
        if abs(b - a).max() >= 128:
            return [tuple(map(int, t)) for t in (a, b)]


def versioned(root, ids):
    from rill.datasets.flow_repair import fingerprint

    seen = {}
    for name in ids:
        info = json.loads((DATA / (name + ".json")).read_text())
        if info.get("motion_guide_version", info.get("motion_version")) == 2:
            current = fingerprint(DATA / (name + ".npz"))
            if (
                info.get("motion_guide_version") == 2
                and info.get("motion_guide_fingerprint") != current
            ):
                raise ValueError(f"Stale motion repair for {name}")
            seen[name] = current
    if seen:
        if set(seen) != set(ids):
            raise ValueError("Mixed training guide versions")
        (root / "guides.json").write_text(json.dumps(seen))


def refresh(root, item):
    """Rebuild only depth and motion after the in-place training migration."""
    i, name = item
    src = DATA / (name + ".npz")
    dst = root / (name + ".npy")
    if not dst.is_file() or dst.is_symlink():
        raise ValueError(dst)
    if dst.stat().st_mtime_ns >= src.stat().st_mtime_ns:
        extract(root, item)
        return
    w = np.load(dst)
    if w.dtype != np.float16 or w.shape != (2, *SHAPE):
        raise ValueError(dst)
    with np.load(src) as a:
        for field, start, stop in (
            ("normal", 30, 33),
            ("depth", 33, 34),
            ("motion_vectors", 35, 37),
        ):
            full = a[field]
            for k, (y, x) in enumerate(positions(i)):
                patch = full[:, y : y + 128, x : x + 128].reshape(
                    (*SHAPE[:3], stop - start)
                )
                if field == "normal":
                    np.testing.assert_array_equal(
                        w[k, ..., start:stop], patch.astype("f2")
                    )
                else:
                    w[k, ..., start:stop] = patch
    if not np.isfinite(w).all():
        raise ValueError(dst)
    with tempfile.NamedTemporaryFile(dir=root, delete=False) as f:
        np.save(f, w)
    Path(f.name).replace(dst)


def extract(root, item):
    i, name = item
    pos = positions(i)
    source = DATA / f"{name}.npz"
    dst = root / f"{name}.npy"
    if dst.exists():
        a = np.load(dst, mmap_mode="r")
        if (
            dst.stat().st_mtime_ns < source.stat().st_mtime_ns
            or a.shape != (2, *SHAPE)
            or a.dtype != np.float16
        ):
            raise ValueError(f"Stale bank {name}")
        return
    crops = np.empty((2, *SHAPE), dtype="f2")
    with np.load(source) as store:
        start = 0
        for key in FIELDS:
            a = store[key]
            if key == "samples_8spp":
                a = a.transpose(0, 2, 3, 1, 4)
            for k, (y, x) in enumerate(pos):
                v = a[:, y : y + 128, x : x + 128].reshape(32, 128, 128, -1)
                if key in ("samples_8spp", "reference") and v.min() < 0:
                    raise ValueError(f"Negative {name}/{key}")
                if key in ("roughness", "albedo") and (v.min() < 0 or v.max() > 1):
                    raise ValueError(f"Range {name}/{key}")
                crops[k, ..., start : start + v.shape[-1]] = v
            start += v.shape[-1]
            del v, a
    if start != 37 or not np.isfinite(crops).all():
        raise ValueError(f"Bad window {name}")
    with tempfile.NamedTemporaryFile(dir=root, delete=False) as f:
        np.save(f, crops)
    Path(f.name).replace(dst)


def main(root, repair=False):
    root = root.resolve()
    if root.parent != Path("/dev/shm") or not root.name.startswith("rill-train."):
        raise ValueError("Use a fresh /dev/shm/rill-train.XXXXXX directory")
    ids = json.loads(SPLIT.read_text())["train"]
    if repair:
        current = json.loads((root / "ready.json").read_text())
        if current != {
            n: [list(pair) for pair in positions(i)] for i, n in enumerate(ids)
        }:
            raise ValueError("Unrecognized RAM bank")
        meta = (json.loads((DATA / (n + ".json")).read_text()) for n in ids)
        if not all(
            m.get("motion_guide_version", m.get("motion_version")) == 2 for m in meta
        ):
            raise ValueError("Unfinished training migration")
    left = sum(not (root / f"{i}.npy").exists() for i in ids)
    if shutil.disk_usage(root).free < (left * 2 * np.prod(SHAPE) * 2 + 6 * 2**30):
        raise RuntimeError("Insufficient shared memory for the second corpus")
    with ThreadPoolExecutor(5) as pool:
        for i, _ in enumerate(
            pool.map(
                lambda item: (refresh if repair else extract)(root, item),
                enumerate(ids),
            ),
            1,
        ):
            if i % 16 == 0 or i == len(ids):
                print(i, len(ids), flush=True)
    versioned(root, ids)
    (root / "ready.json").write_text(
        json.dumps({name: positions(i) for i, name in enumerate(ids)})
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument(
        "--repair",
        action="store_true",
        help="Update stale depth and motion in an idle RAM bank",
    )
    args = p.parse_args()
    main(args.root, args.repair)
