"""Native-resolution NGX Ray Reconstruction using guides from the archived renders."""
from tempfile import TemporaryDirectory

import numpy as np

from .base import BaseDenoiser


def _rgba(rgb):
    packed = np.empty((*rgb.shape[:2], 4), dtype=np.float32)
    packed[..., :3] = rgb
    packed[..., 3] = 1.0
    return packed


def _projection(x_fov, width, height):
    # Right-handed view (+X right, +Y up, -Z forward), [0,1] clip depth.
    # NGX expects row-major matrices applied to row vectors.
    fx = 1.0 / np.tan(np.deg2rad(x_fov) / 2)
    near, far = 0.01, 10000.0
    z = far / (near - far)
    return np.array(
        [[fx, 0, 0, 0], [0, fx * width / height, 0, 0], [0, 0, z, -1], [0, 0, near * z, 0]],
        dtype=np.float32,
    )


def _archive_frame(seq, t, projection):
    c2w = seq["c2w"][t]
    normal = seq["normal"][t]
    roughness = seq["roughness"][t]
    # The archives omit per-material specular reflectance. Use a neutral dielectric
    # F0 and Schlick Fresnel, attenuating grazing reflectance with roughness.
    view_dir = c2w[:3, 3] - seq["position"][t]
    view_dir /= np.maximum(np.linalg.norm(view_dir, axis=-1, keepdims=True), 1e-8)
    cos_v = np.clip(np.abs(np.sum(normal * view_dir, axis=-1)), 0, 1)
    specular = 0.04 + (np.maximum(1 - roughness, 0.04) - 0.04) * (1 - cos_v) ** 5
    specular[seq["instance_id"][t] == 0] = 0
    view = np.linalg.inv(c2w)
    view[[0, 2]] *= -1  # Mitsuba has +X left and +Z forward.
    return {
        "color": _rgba(seq["color"][t]),
        "diffuse": _rgba(seq["albedo"][t]),
        "specular": _rgba(specular[..., None]),
        "normal": _rgba(normal),
        "roughness": roughness,
        "depth": seq["depth"][t],
        "motion": seq["motion_vectors"][t],
        "view": np.ascontiguousarray(view.T, dtype=np.float32),
        "projection": projection,
    }


class DLSSRayReconstruction(BaseDenoiser):
    name = "DLSS-RR-Archive"

    def __init__(self):
        try:
            from . import _dlss_rr
        except ImportError as exc:
            raise RuntimeError("Build the optional NGX backend with scripts/build_dlss_rr.py") from exc
        self._native = _dlss_rr

    def denoise_sequence(self, seq: dict[str, np.ndarray]) -> np.ndarray:
        frames, h, w, _ = seq["color"].shape
        projection = _projection(seq["x_fov"], w, h)
        with TemporaryDirectory(prefix="dlss-rr-") as logs:
            result = self._native.reconstruct(
                frames, h, w, lambda t: _archive_frame(seq, t, projection), logs
            )
        if not np.isfinite(result).all():
            raise FloatingPointError("NGX returned non-finite Ray Reconstruction pixels")
        return np.maximum(result, 0, out=result)
