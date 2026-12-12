"""Train-only sampling for the extension to the main RTX 3090 archive."""

import json

import numpy as np
import torch

from rill.datasets.long_windows import SHAPE, positions
from rill.datasets.luminous import DATA, EXTENDED, IDS, check, expanded


def load_windows(root):
    if json.loads(EXTENDED.read_text()) != expanded():
        raise ValueError("Invalid training split")
    folder = root / "luminous"
    if json.loads((folder / "ready.json").read_text()) != {
        name: [list(p) for p in positions(i)] for i, name in enumerate(IDS, 264)
    }:
        raise ValueError("Missing or unexpected crop IDs")
    windows = []
    for name in IDS:
        check(name)
        p = folder / f"{name}.npy"
        if p.stat().st_mtime_ns < (DATA / f"{name}.npz").stat().st_mtime_ns:
            raise ValueError("Stale training window")
        x = np.load(p)
        if x.shape != (2, *SHAPE) or x.dtype != np.float16 or not np.isfinite(x).all():
            raise ValueError(name)
        windows.append(torch.from_numpy(x))
    return torch.cat(windows)


def replace_slot(paired, target, clips, rng, t, y, x):
    # Choose the same two independent ray indices for the complete temporal
    # window. Other slots, rollouts and RNGs remain exactly as in the control.
    batch, length, _, h, w = target.shape
    index = int(rng.integers(len(clips)))
    a, b = rng.choice(8, 2, replace=False)
    sample = clips[index, t : t + length, y : y + h, x : x + w].to(
        device=target.device, dtype=torch.float32
    )
    image = sample.movedim(-1, 1)
    target[-1].copy_(image[:, 24:27])
    for row, draw in zip((batch - 1, 2 * batch - 1), (a, b)):
        paired[row, :, :3].copy_(image[:, 3 * draw : 3 * draw + 3])
        paired[row, :, 3:].copy_(image[:, 27:])
    return index
