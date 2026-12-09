"""Base interface for sequence ray-tracing denoisers."""
from __future__ import annotations

from abc import ABC, abstractmethod
import time
import numpy as np


class BaseDenoiser(ABC):
    """Unified interface for denoising a full rendered HDR sequence."""

    name: str = "base"

    @abstractmethod
    def denoise_sequence(self, seq: dict[str, np.ndarray]) -> np.ndarray:
        """Denoise a loaded sequence dict and return linear HDR [T, H, W, 3] float32."""

    def denoise_timed(self, seq: dict[str, np.ndarray]) -> tuple[np.ndarray, float]:
        """Return (denoised [T,H,W,3], ms_per_frame)."""
        t0 = time.perf_counter()
        out = self.denoise_sequence(seq)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(1, seq["color"].shape[0])
        out = np.maximum(np.nan_to_num(out.astype(np.float32), 0.0, 0.0, 0.0), 0.0)
        return out, float(elapsed_ms)
