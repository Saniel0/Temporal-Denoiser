"""Sequence benchmark adapter. Inputs can be supplied one frame at a time."""

from pathlib import Path

import numpy as np
import torch

from src.baselines.base import BaseDenoiser
from temporal_denoiser.model.precision import inference_model


class Stage4Denoiser(BaseDenoiser):
    name = "DaND"

    def __init__(
        self,
        weights: Path | str,
        device: str | torch.device = "cpu",
        *,
        optimize_fp16: bool = False,
    ):
        self.device = torch.device(device)
        checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
        if "guided_detail" in checkpoint:
            self.name = "DaND-guided"
        elif checkpoint.get("architecture") == "fast_fractional_v1":
            self.name = "DaND-two-fifths"
        elif checkpoint.get("architecture") == "fast_temporal_v1":
            self.name = "DaND-fast"
        elif checkpoint.get("architecture") == "fast_detail_v1":
            self.name = "DaND-fast-detail"
        elif checkpoint.get("architecture") == "fast_native_v1":
            self.name = "DaND-fast-native"
        elif checkpoint.get("architecture") == "fast_native_compact_v1":
            self.name = "DaND-native-compact"
        self.model = inference_model(
            checkpoint,
            self.device,
            optimize_fp16=optimize_fp16,
        )

    @torch.inference_mode()
    def denoise_sequence(self, seq):
        state = None
        output = np.empty(seq["color"].shape, dtype=np.float32)
        for t in range(len(output)):
            parts = [
                seq[key][t]
                for key in (
                    "color",
                    "albedo",
                    "normal",
                    "depth",
                    "roughness",
                    "motion_vectors",
                )
            ]
            channels = np.concatenate(
                [a[..., None] if a.ndim == 2 else a for a in parts],
                axis=-1,
                dtype=np.float32,
            )
            frame = torch.from_numpy(channels).permute(2, 0, 1)[None].to(self.device)
            if state is None:
                state = self.model.initial_state(frame)
            pred, state = self.model(frame, state)
            output[t] = pred[0].permute(1, 2, 0).cpu().numpy()
        if not np.isfinite(output).all():
            raise FloatingPointError("Non-finite model prediction")
        return output
