"""Audit strong moving material boundaries. No selection, gradients or sample mining."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from rill.controls import checked_cache
from rill.datasets.facets import clips
from rill.datasets.flow_repair import fingerprint, repair_copy
from rill.datasets.long_windows import DATA
from rill.studies.regions import save
from rill.train import ROOT, SPLIT, read
from rill.training.materials import material_pair


def counts(name, group, ref, a, z, r, v):
    # Use a fixed exposure for the sampled frames of a crop.
    lum = ref @ np.array([0.2126, 0.7152, 0.0722], dtype="f4")
    mean = max(float(lum[0].mean()), 1e-8)
    unit = mean * np.exp(np.log(lum[0] / mean + 0.05).mean())
    signal = np.log1p(ref / unit).mean(-1)
    totals = {
        k: 0
        for k in (
            "pairs",
            "boundary",
            "supported",
            "moving",
            "slip",
            "black_pair",
            "black_slip",
            "diffuse_slip",
            "colored",
            "strong",
            "aligned",
            "signed_cosine",
        )
    }
    for axis in (1, 2):
        y, albedo, depth, rough, flow = (
            np.swapaxes(q, axis, 2) for q in (signal, a, z, r, v)
        )
        # Compare adjacent material samples, leaving a neighbor on each side.
        l, rgt = np.s_[:, :, 1:-2], np.s_[:, :, 2:-1]
        wide = y[:, :, 3:] - y[:, :, :-3]
        short = y[rgt] - y[l]
        hit = (depth[l] > 0) & (depth[rgt] > 0)
        boundary = (
            hit
            & (np.abs(rough[l] - rough[rgt]) > 0.012)
            & (np.abs(depth[l] - depth[rgt]) > 0.02 * np.minimum(depth[l], depth[rgt]))
        )
        support = (
            boundary
            & (np.abs(wide) > 0.2)
            & (short * np.sign(wide) > 0.35 * np.abs(wide))
        )
        move = support & (np.maximum(np.abs(flow[l]), np.abs(flow[rgt])).max(-1) > 0.5)
        slip = move & (np.abs(flow[l] - flow[rgt]).max(-1) > 0.35)
        glossy = albedo.max(-1) < 0.01
        zero = glossy[l] & glossy[rgt]
        painted = np.abs(albedo[l] - albedo[rgt]).max(-1) > 0.15
        valid = slip & painted
        if valid.any():
            color = np.swapaxes(ref, axis, 2)
            truth = np.log(unit + color[rgt][valid]) - np.log(unit + color[l][valid])
            guide = np.log(0.03 + albedo[rgt][valid]) - np.log(0.03 + albedo[l][valid])
            dot = (truth * guide).sum(1)
            totals["aligned"] += int((dot > 0).sum())
            cosine = dot / np.maximum(
                np.linalg.norm(truth, axis=1) * np.linalg.norm(guide, axis=1), 1e-8
            )
            totals["signed_cosine"] += float(cosine.sum())
        for key, mask in zip(
            tuple(totals)[1:10],
            (
                boundary,
                support,
                move,
                slip,
                support & zero,
                slip & zero,
                slip & ~zero,
                slip & painted,
                slip & (np.abs(short) > 0.5),
            ),
        ):
            totals[key] += np.count_nonzero(mask)
        totals["pairs"] += wide.size
    return {"group": group, "window": name, **totals}


def window(name, group, x):
    x = np.ascontiguousarray(x, dtype="f4")
    return counts(
        name, group, x[..., 24:27], x[..., 27:30], x[..., 33], x[..., 34], x[..., 35:37]
    )


def train(bank, overlay):
    split = json.loads(SPLIT.read_text())
    if set(split["train"]) & set(split["validation"]) or set(
        json.loads((bank / "ready.json").read_text())
    ) != set(split["train"]):
        raise ValueError("Check split integrity")
    guides = bank / "guides.json"
    if overlay is None:
        expected = json.loads(guides.read_text())
        if expected != {n: fingerprint(DATA / (n + ".npz")) for n in split["train"]}:
            raise ValueError("Stale RAM bank")
        repairs = {}
    else:
        if guides.exists():
            raise ValueError("Do not patch a corrected bank")
        with np.load(overlay) as f:
            repairs = {k: f[k] for k in f.files}
    for name in split["train"]:
        data = np.load(bank / (name + ".npy"), mmap_mode="r")
        for i in range(2):
            x = data[i]
            key = f"{name}_{i}"
            if key in repairs:
                x = repair_copy(np.asarray(x).copy(), repairs[key])
            yield window(key, "train", x[6::6])
    for name in split["validation"]:
        x = read(ROOT / "validation" / (name + "_1.npz")).numpy()
        yield window(name, "validation", x[3::3])
    for p, _ in clips("train"):
        yield window(p.stem, "glass_train", read(p).numpy()[6::6])
    for p, _ in clips("validation"):
        yield window(p.stem, "glass_validation", read(p).numpy()[6::6])
    if overlay is None:
        from rill.datasets.rigid_clips import clips as rigid_clips

        for part in ("train", "validation"):
            for path in rigid_clips(part):
                yield window(path.stem, "rigid_" + part, read(path).numpy()[6::6])
    yield from synthetic(False)
    yield from synthetic(True)


def synthetic(pigment):
    torch.manual_seed(33120)
    for i in range(64):
        x, ref = material_pair(1, 5, 128, "cpu", pigment=pigment)
        x = x[0].movedim(1, -1).numpy()
        yield counts(
            str(i),
            "pigment" if pigment else "synthetic",
            ref[0].movedim(1, -1).numpy(),
            x[..., 3:6],
            x[..., 9],
            x[..., 10],
            x[..., 11:],
        )


def test(cache):
    for i in range(13, 17):
        (path,) = cache.glob(f"{i}_*.npz")
        with checked_cache(path) as a:
            for start in range(0, 120, 30):
                yield counts(
                    f"{path.stem}_{start}",
                    f"test{i}",
                    *[
                        a[k][start + 5 : start + 30 : 6].astype("f4")
                        for k in (
                            "reference",
                            "albedo",
                            "depth",
                            "roughness",
                            "motion_vectors",
                        )
                    ],
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--train", type=Path)
    p.add_argument("--overlay", type=Path)
    p.add_argument("--test", type=Path)
    args = p.parse_args()
    if bool(args.train) == bool(args.test) or (args.overlay and not args.train):
        p.error("Specify a training bank (overlay only for legacy) or a test cache")
    rows = list(train(args.train, args.overlay) if args.train else test(args.test))
    save(args.out, rows)
    for group in sorted({r["group"] for r in rows}):
        rr = [r for r in rows if r["group"] == group]
        print(
            group,
            len(rr),
            {k: sum(r[k] for r in rr) for k in rows[0] if k not in ("window", "group")},
            sum(r["slip"] > 0 for r in rr),
        )
