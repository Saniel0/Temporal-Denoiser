"""Distinguish a stale animation from a misplaced vector using archived targets."""

import argparse
import csv
from pathlib import Path

import numpy as np

from src.rendering.renderer import (
    SequenceRenderer,
    ensure_mitsuba_variant,
    render_reference_frame,
)
from src.rendering.scenarios import SCENARIOS, build_scenario


def reduce(x):
    n = len(x) // 16
    return np.log1p(x.reshape(16, n, 16, n, 3).mean((1, 3), dtype="f8"))


def replay(index, root=Path("data/test")):
    import drjit as dr

    name = next(k for k in SCENARIOS if int(k[:2]) == index)
    t = 94
    with np.load(root / (name + ".npz")) as a:
        archive = reduce(a["reference"][t])
    renders = []
    for version in (1, 2):
        sc, move, guide, meta = build_scenario(
            name, 128, 128, 120, motion_version=version
        )
        ren = SequenceRenderer(sc, 128, 128, guide)
        for k in (0, t):
            move(sc, ren.params, k)
            ren.params.update()
        gb = ren._extract_gbuffers({})
        seed = meta["base_seed"] + 9000000
        y = render_reference_frame(sc, 128, 128, 32, seed, qmc_reference=True)
        renders.append((reduce(y), gb["depth"]))
        del sc, ren, gb, move
        dr.sync_thread()
        dr.flush_malloc_cache()
    (old, d0), (new, d1) = renders
    return {
        "scene": name,
        "frame": t,
        "legacy_error": float(abs(old - archive).mean()),
        "updated_error": float(abs(new - archive).mean()),
        "animation_delta": float(abs(old - new).mean()),
        "different_depth": int((abs(d0 - d1) > 1.0e-4).sum()),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("indices", nargs="+", type=int)
    p.add_argument("--root", type=Path, default=Path("data/test"))
    args = p.parse_args()
    ensure_mitsuba_variant()
    with args.out.open("w") as f:
        writer = None
        for num in args.indices:
            row = replay(num, args.root)
            print(row, flush=True)
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=row.keys())
                writer.writeheader()
            writer.writerow(row)
            f.flush()
