"""PyTorch dataset loader for Mitsuba-rendered Monte Carlo denoising sequences."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import torch
from torch.utils.data import Dataset


def albedo_guide_version(archive):
    """Unversioned archives used the original first-hit reflectance estimate."""
    return int(archive.get("albedo_guide_version", 1))


def capture_signature(scene):
    """Identify a render by its archive members without decoding multi-GB arrays."""
    with ZipFile(scene) as z:
        headers = sorted((m.filename, m.file_size, m.CRC) for m in z.infolist())
    return hashlib.sha256(json.dumps(headers).encode()).hexdigest()


def compatible_prediction_cache(path, version, scene=None):
    if not path.is_file():
        return False
    with np.load(path, allow_pickle=False) as cache:
        if albedo_guide_version(cache) != version:
            return False
        if scene is None:
            return True
        if "capture_signature" in cache:
            return str(cache["capture_signature"]) == capture_signature(scene)
        # A legacy cache cannot identify a recapture with the same scene name.
        sidecar = Path(scene).with_suffix(".json")
        return sidecar.is_file() and json.loads(sidecar.read_text()).get("motion_version", 1) == 1


def _sample_subset_average(
    samples: np.ndarray,
    spp: int,
    random_subset: bool,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Average `spp` independent 1-spp buffers per frame (random subset without replacement if enabled)."""
    T, N = samples.shape[:2]
    if spp < 1 or spp > N:
        raise ValueError(f"Requested spp={spp} out of bounds for buffer with N={N} samples")
    if spp == N:
        return samples.mean(axis=1)
    if not random_subset:
        return samples[:, :spp].mean(axis=1)

    gen = rng if rng is not None else np.random.default_rng()
    out = np.empty((T,) + samples.shape[2:], dtype=np.float32)
    for t in range(T):
        idx = gen.choice(N, size=spp, replace=False)
        out[t] = samples[t, idx].mean(axis=0)
    return out


def load_sequence_npz(
    path: Path | str,
    spp: int = 1,
    random_subset: bool = False,
    rng: np.random.Generator | None = None,
) -> dict[str, np.ndarray]:
    """Load a rendered sequence .npz and return float32 arrays at requested SPP (1..8)."""
    with np.load(path, allow_pickle=False) as d:
        gen = rng if rng is not None else np.random.default_rng()
        if "samples_8spp" in d:
            samples_8 = d["samples_8spp"].astype(np.float32)  # [T, 8, H, W, 3]
            if int(spp) == 4 and random_subset and "color_4spp_qmc" in d and float(gen.random()) < 0.5:
                noisy = d["color_4spp_qmc"].astype(np.float32)
            else:
                noisy = _sample_subset_average(samples_8, spp=int(spp), random_subset=random_subset, rng=gen)
            samples_4 = samples_8[:, :4]
        else:
            samples_4 = d["samples_4spp"].astype(np.float32)  # [T, 4, H, W, 3]
            if int(spp) == 4 and random_subset and "color_4spp_qmc" in d and float(gen.random()) < 0.5:
                noisy = d["color_4spp_qmc"].astype(np.float32)
            elif 1 <= int(spp) <= 4:
                noisy = _sample_subset_average(samples_4, spp=int(spp), random_subset=random_subset, rng=gen)
            elif int(spp) == 8 and "color_8spp" in d:
                noisy = d["color_8spp"].astype(np.float32)
            else:
                raise ValueError(f"Unsupported spp={spp} for {path}")

        out = {
            "samples_4spp": samples_4,
            "color": noisy,
            "reference": d["reference"].astype(np.float32),
            "albedo": d["albedo"].astype(np.float32),
            "normal": d["normal"].astype(np.float32),
            "depth": d["depth"].astype(np.float32),
            "position": d["position"].astype(np.float32),
            "roughness": d["roughness"].astype(np.float32),
            "instance_id": d["instance_id"].astype(np.int32),
            "motion_vectors": d["motion_vectors"].astype(np.float32),
            "disocclusion": d["disocclusion"].astype(bool),
            "c2w": d["c2w"].astype(np.float32),
            "x_fov": float(d["x_fov"][0]),
        }
        if "samples_8spp" in d:
            out["samples_8spp"] = samples_8
        if "color_4spp_qmc" in d:
            out["color_4spp_qmc"] = d["color_4spp_qmc"].astype(np.float32)
    return out


class SequenceDenoisingDataset(Dataset):
    """PyTorch Dataset returning temporal clips [L, C, H, W] ready for Stage 4 training."""

    def __init__(
        self,
        data_dir: Path | str,
        clip_len: int = 8,
        crop_size: int = 128,
        spp: int | tuple[int, ...] = (1, 2, 3, 4, 6, 8),
        augment: bool = True,
    ):
        self.files = [p for p in sorted(Path(data_dir).glob("*.npz")) if not p.name.startswith(".")]
        if not self.files:
            raise FileNotFoundError(f"No .npz sequences found in {data_dir}")
        self.clip_len = int(clip_len)
        self.crop_size = int(crop_size)
        self.spp_choices = (spp,) if isinstance(spp, int) else tuple(spp)
        self.augment = bool(augment)

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        path = self.files[idx]
        with np.load(path, allow_pickle=False) as d:
            if "samples_8spp" in d:
                valid_choices = tuple(s for s in self.spp_choices if 1 <= int(s) <= 8)
            else:
                valid_choices = tuple(
                    s for s in self.spp_choices if (1 <= int(s) <= 4 or (int(s) == 8 and "color_8spp" in d))
                )
        if not valid_choices:
            valid_choices = (1, 4)

        rng = np.random.default_rng()
        spp = int(rng.choice(valid_choices)) if self.augment else int(valid_choices[0])
        seq = load_sequence_npz(path, spp=spp, random_subset=self.augment, rng=rng)
        T, H, W, _ = seq["color"].shape

        t0 = int(np.random.randint(0, max(1, T - self.clip_len + 1))) if self.augment else 0
        t1 = min(T, t0 + self.clip_len)

        ch = min(self.crop_size, H)
        cw = min(self.crop_size, W)
        y0 = int(np.random.randint(0, max(1, H - ch + 1))) if self.augment else (H - ch) // 2
        x0 = int(np.random.randint(0, max(1, W - cw + 1))) if self.augment else (W - cw) // 2

        def _crop_hwc(arr):
            sub = arr[t0:t1, y0 : y0 + ch, x0 : x0 + cw]
            if sub.ndim == 3:
                sub = sub[..., None]
            return torch.from_numpy(sub).permute(0, 3, 1, 2).contiguous()

        sample = {
            "color": _crop_hwc(seq["color"]),
            "reference": _crop_hwc(seq["reference"]),
            "albedo": _crop_hwc(seq["albedo"]),
            "normal": _crop_hwc(seq["normal"]),
            "depth": _crop_hwc(seq["depth"]),
            "roughness": _crop_hwc(seq["roughness"]),
            "motion_vectors": _crop_hwc(seq["motion_vectors"]),
            "disocclusion": _crop_hwc(seq["disocclusion"].astype(np.float32)),
        }

        if self.augment and np.random.random() < 0.5:
            # Horizontal flip + negate dx motion vector + negate normal x if world-aligned?
            # Note: flipping image flips horizontal screen-space MV (dx -> -dx), world normals stay valid
            for k in sample:
                sample[k] = torch.flip(sample[k], dims=[-1])
            sample["motion_vectors"][:, 0] *= -1.0

        return sample
