"""Extract reproducible windows from the read-only render archives for the paired pilot."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path("temporal_denoiser/cache/paired01_128x16")
SPLIT = Path("temporal_denoiser/data/active_split.json")
FIELDS = (
    "samples_8spp",
    "reference",
    "albedo",
    "normal",
    "depth",
    "roughness",
    "motion_vectors",
)


def crop_windows(part, index):
    settings = [(16, 128, 5341 + index), (16, 128, 6377 + index)]
    if part == "validation":
        settings = [(8, 128, 907 + index), (16, 192, 6103 + index)]
    windows = []
    for length, size, seed in settings:
        rng = np.random.default_rng(seed)
        t, y, x = [
            rng.integers(n - s + 1) for n, s in ((32, length), (384, size), (384, size))
        ]
        windows.append((slice(t, t + length), slice(y, y + size), slice(x, x + size)))
    return windows


def extract(item):
    part, index, name = item
    windows = crop_windows(part, index)
    outputs = [ROOT / part / f"{name}_{j}.npz" for j in range(len(windows))]
    if all(p.exists() for p in outputs):
        return
    crops = [{}, {}]
    with np.load(
        Path("data/train_rtx3090") / f"{name}.npz", allow_pickle=False
    ) as archive:
        for key in FIELDS:
            array = archive[key]
            for crop, (t, y, x) in zip(crops, windows):
                view = array[t, :, y, x] if key == "samples_8spp" else array[t, y, x]
                crop[key] = view.copy()
            del array
    for p, crop in zip(outputs, crops):
        tmp = p.with_suffix(".partial")
        with tmp.open("wb") as stream:
            np.savez(stream, **crop)
        tmp.replace(p)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--validation-only",
        action="store_true",
        help="Skip the short training crops when using a long-window training bank",
    )
    args = parser.parse_args()
    split = json.loads(SPLIT.read_text())
    items = []
    for part in (("validation",) if args.validation_only else ("validation", "train")):
        (ROOT / part).mkdir(parents=True, exist_ok=True)
        items.extend((part, i, name) for i, name in enumerate(split[part]))
    with ThreadPoolExecutor(5) as pool:
        for i, _ in enumerate(pool.map(extract, items), 1):
            if i % 25 == 0 or i == len(items):
                print(f"Extracted {i}/{len(items)} sequences", flush=True)
