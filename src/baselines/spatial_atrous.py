"""Single-frame edge-avoiding à-trous filtering for Monte Carlo radiance."""

import numpy as np
import torch
import torch.nn.functional as F

from .base import BaseDenoiser
from .svgf import _atrous_step, _luminance


class SpatialAtrousDenoiser(BaseDenoiser):
    """Filter illumination at increasing pixel spacings using only current-frame guides."""

    name = "Spatial à-trous"

    def __init__(self, levels: int = 4, sigma_l: float = 24.0, device="cpu"):
        if levels < 1 or sigma_l <= 0:
            raise ValueError("levels and sigma_l must be positive")
        self.levels = levels
        self.sigma_l = sigma_l
        self.device = torch.device(device)

    @torch.inference_mode()
    def denoise_sequence(self, seq):
        output = np.empty_like(seq["color"], dtype=np.float32)
        for t in range(len(output)):
            color, albedo, normal = [
                torch.as_tensor(seq[key][t], device=self.device, dtype=torch.float32).permute(2, 0, 1)[None]
                for key in ("color", "albedo", "normal")
            ]
            depth = torch.as_tensor(seq["depth"][t], device=self.device, dtype=torch.float32)[None, None]
            scale = torch.where(albedo > 0.02, albedo.clamp_min(0.08), 1.0)
            illumination = color / scale
            # A separate unit vector lets background pixels filter together across the sky.
            miss = normal.square().sum(dim=1, keepdim=True) < 1e-8
            guide = torch.cat((F.normalize(normal, dim=1), miss.to(normal.dtype)), dim=1)
            lum = _luminance(illumination)
            moments = F.avg_pool2d(F.pad(torch.cat((lum, lum.square()), dim=1),
                                         (2, 2, 2, 2), mode="replicate"), 5, stride=1)
            variance = (moments[:, 1:] - moments[:, :1].square()).clamp_min(0)
            for level in range(self.levels):
                illumination, variance = _atrous_step(
                    illumination, variance, guide, depth, 2**level, sigma_l=self.sigma_l, sigma_n=32.0
                )
            output[t] = (illumination * scale)[0].permute(1, 2, 0).cpu().numpy()
        return output
