"""Read-only RAM cache and sequence-consistent augmentation for the RTX renders."""

import json
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np

FIELDS = (
    "samples_8spp",
    "reference",
    "color_4spp_qmc",
    "albedo",
    "normal",
    "depth",
    "roughness",
    "motion_vectors",
    "disocclusion",
)
SUBSETS = {
    k: np.array(list(combinations(range(8), k)), dtype=np.intp) for k in range(1, 9)
}


def split_sequences(directory, seed=1729):
    if Path(directory).resolve() == Path("data/train_rtx3090").resolve():
        # Preserve the original partition after the asset cleanup. Additional
        # luminous sequences belong only to the extended Rill split.
        split = json.loads(Path(__file__).with_name("active_split.json").read_text())
        paths = {p.stem: p for p in Path(directory).glob("*.npz")}
        expected = set(split["train"] + split["validation"])
        extra = {f"train_v2_{i:03d}" for i in range(286, 292)}
        if set(paths) not in (expected, expected | extra):
            raise ValueError("Dataset differs from the active training split")
        return tuple([paths[n] for n in split[k]] for k in ("train", "validation"))
    groups = {}
    for path in sorted(Path(directory).glob("*.npz")):
        meta = json.loads(path.with_suffix(".json").read_text())
        groups.setdefault(meta["archetype"], []).append(path)
    rng = np.random.default_rng(seed)
    train, val = [], []
    for group in sorted(groups):
        paths = groups[group]
        if len(paths) < 3:
            raise ValueError(f"{group} has too few independent sequences")
        order = rng.permutation(len(paths))
        val.extend(paths[i] for i in order[:2])
        train.extend(paths[i] for i in order[2:])
    return train, val


def load_fields(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in FIELDS}


def preload(paths, workers=12):
    """Keep member dtypes. A float32 copy of the complete corpus exceeds host RAM."""
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(load_fields, paths))


def averaged_samples(samples, spp, rng, per_pixel):
    if spp == 8:
        return samples.mean(axis=1, dtype=np.float32)
    n, _, h, w, _ = samples.shape
    index_shape = (n, h, w) if per_pixel else (n, 1, 1)
    choices = SUBSETS[spp][rng.integers(len(SUBSETS[spp]), size=index_shape)]
    # The three channels of each ray stay together, including at a firefly.
    indices = choices.transpose(0, 3, 1, 2)[..., None]
    chosen = np.take_along_axis(samples, indices, axis=1)
    return chosen.mean(axis=1, dtype=np.float32)


def crop_clip(seq, length, size, rng, train=True, spp=None):
    total, h, w, _ = seq["reference"].shape
    t, y, x = [
        int(rng.integers(n - s + 1)) for n, s in ((total, length), (h, size), (w, size))
    ]
    time = slice(t, t + length)
    ys, xs = slice(y, y + size), slice(x, x + size)
    if spp is None:
        spp = int(rng.choice([1, 1, 1, 2, 3, 4, 4, 4, 6, 8, 12]))
    qmc = seq["color_4spp_qmc"][time, ys, xs]
    if train and spp == 4 and rng.random() < 0.5:
        noisy = qmc.astype("f4")
    else:
        samples = seq["samples_8spp"][time, :, ys, xs]
        if train:
            noisy = averaged_samples(samples, min(spp, 8), rng, rng.random() < 0.65)
        else:
            noisy = samples[:, : min(spp, 8)].mean(axis=1, dtype=np.float32)
        if spp == 12:
            noisy = (2 * noisy + qmc.astype("f4")) / 3

    guides = [
        seq[key][time, ys, xs]
        for key in (
            "albedo",
            "normal",
            "depth",
            "roughness",
            "motion_vectors",
            "reference",
            "disocclusion",
        )
    ]
    packed = np.concatenate(
        [noisy] + [v[..., None] if v.ndim == 3 else v for v in guides],
        axis=-1,
        dtype="f4",
    )
    # T,H,W,C packed as RGB, albedo, world normal, z, roughness, dx/dy, target RGB, disocclusion.
    if train:
        tint = np.exp2(rng.uniform(-0.55, 0.55, size=3) + rng.uniform(-2, 2)).astype(
            "f4"
        )
        packed[..., :3] *= tint
        packed[..., 13:16] *= tint
        # The same dihedral transform for the entire clip. World-space normals are resampled only.
        if rng.integers(2):
            packed = packed.transpose(0, 2, 1, 3)
            packed[..., [11, 12]] = packed[..., [12, 11]]
        if rng.integers(2):
            packed = packed[:, :, ::-1]
            packed[..., 11] *= -1
        if rng.integers(2):
            packed = packed[:, ::-1]
            packed[..., 12] *= -1
    return np.ascontiguousarray(packed.transpose(0, 3, 1, 2))
