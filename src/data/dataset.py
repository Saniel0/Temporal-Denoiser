"""PyTorch dataset loader for Mitsuba-rendered Monte Carlo denoising sequences."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset


def load_sequence_npz(path: Path | str, spp: int = 1) -> dict[str, np.ndarray]:
    """Load a rendered sequence .npz and return float32 arrays at requested SPP (1, 2, 4, or 8)."""
    with np.load(path, allow_pickle=False) as d:
        samples_4 = d["samples_4spp"].astype(np.float32)  # [T, 4, H, W, 3]
        if spp == 1:
            noisy = samples_4[:, 0]
        elif spp == 2:
            noisy = samples_4[:, :2].mean(axis=1)
        elif spp == 4:
            noisy = samples_4.mean(axis=1)
        elif spp == 8 and "color_8spp" in d:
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
    return out


class SequenceDenoisingDataset(Dataset):
    """PyTorch Dataset returning temporal clips [L, C, H, W] ready for Stage 4 training."""

    def __init__(
        self,
        data_dir: Path | str,
        clip_len: int = 8,
        crop_size: int = 128,
        spp: int | tuple[int, ...] = (1, 4),
        augment: bool = True,
    ):
        self.files = sorted(Path(data_dir).glob("*.npz"))
        if not self.files:
            raise FileNotFoundError(f"No .npz sequences found in {data_dir}")
        self.clip_len = int(clip_len)
        self.crop_size = int(crop_size)
        self.spp_choices = (spp,) if isinstance(spp, int) else tuple(spp)
        self.augment = bool(augment)

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        spp = int(np.random.choice(self.spp_choices)) if self.augment else self.spp_choices[0]
        seq = load_sequence_npz(self.files[idx], spp=spp)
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
