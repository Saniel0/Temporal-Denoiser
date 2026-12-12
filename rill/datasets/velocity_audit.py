"""Train-only statistics of flow, subpixel interpolation and local motion disagreement."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from rill.datasets.facets import clips
from rill.datasets.flow_repair import fingerprint
from rill.datasets.long_windows import DATA
from rill.datasets.rigid_clips import clips as rigid
from rill.studies.regions import save
from rill.train import SPLIT


def windows(root):
    split = json.loads(SPLIT.read_text())
    ids = set(split["train"])
    if ids.intersection(split["validation"]) or ids != set(
        json.loads((root / "ready.json").read_text())
    ):
        raise ValueError("Require disjoint, complete training windows")
    if json.loads((root / "guides.json").read_text()) != {
        n: fingerprint(DATA / (n + ".npz")) for n in ids
    }:
        raise ValueError("Stale training guides")
    for name in sorted(ids):
        a = np.load(root / (name + ".npy"), mmap_mode="r")
        for window in a:
            yield "train", window[6::6, ..., 33:37].astype("f4")
    for group, paths in (
        ("glass", [p for p, _ in clips("train")]),
        ("rigid", rigid("train")),
    ):
        for p in paths:
            with np.load(p) as z:
                yield (
                    group,
                    np.concatenate(
                        (
                            z["depth"][6::6, ..., None],
                            z["roughness"][6::6, ..., None],
                            z["motion_vectors"][6::6],
                        ),
                        axis=-1,
                    )
                    .astype("f2")
                    .astype("f4"),
                )


def distributions(root):
    # Every sixth frame from each training window. Omit the outermost ring
    # because mean displacement and material range use centered neighborhoods.
    sets = {}
    for group, x in windows(root):
        if not np.isfinite(x).all():
            raise ValueError(group)
        a = torch.from_numpy(x).permute(0, 3, 1, 2)
        material = a[:, 1:2]
        edge = (F.max_pool2d(material, 3, 1) + F.max_pool2d(-material, 3, 1)) > 0.012
        flow = a[:, 2:]
        f = flow[:, :, 1:-1, 1:-1]
        speed = f.abs().amax(1, keepdim=True)
        frac = f - f.floor()
        phase = (4 * frac * (1 - frac)).amax(1, keepdim=True)
        spread = (f - F.avg_pool2d(flow, 3, 1)).abs().amax(1, keepdim=True)
        values = torch.cat((speed, phase, spread), 1).permute(0, 2, 3, 1).numpy()
        for region, mask in [("interior", ~edge), ("boundary", edge)]:
            v = values[mask[:, 0].numpy()]
            if len(v):
                sets.setdefault((group, region), []).append(v)
    for (group, region), rows in sets.items():
        data = np.concatenate(rows)
        active = data[data[:, 0] > 0.05]
        if len(active) == 0:
            raise ValueError("No moving pixels")
        for i, k in enumerate(("speed", "phase", "residual")):
            x = active[:, i]
            yield {
                "group": group,
                "region": region,
                "quantity": k,
                "pixels": len(data),
                "active": len(active),
                **{
                    f"p{q}": v
                    for q, v in zip(
                        (25, 50, 90, 99), np.percentile(x, (25, 50, 90, 99))
                    )
                },
                "over_4": float((x > 4.0).mean()),
                "under_005": float((x < 0.05).mean()),
            }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bank", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    save(args.out, distributions(args.bank))
