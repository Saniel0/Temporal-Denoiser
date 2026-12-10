"""Sequence benchmark adapter. Inputs can be supplied one frame at a time."""

from pathlib import Path

import numpy as np
import torch

from temporal_denoiser.model.temporal_filter import model_from_checkpoint

from src.baselines.base import BaseDenoiser


class Stage4Denoiser(BaseDenoiser):
    name = "Stage4"

    def __init__(self, weights: Path | str, device: str | torch.device = "cpu"):
        self.device = torch.device(device)
        checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
        self.model = model_from_checkpoint(checkpoint).to(self.device).eval()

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
