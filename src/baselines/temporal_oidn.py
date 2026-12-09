"""Motion-compensated temporal accumulation + Intel OIDN 2.5.1 hybrid baseline (T-OIDN)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .base import BaseDenoiser
from .oidn_wrapper import OIDNDenoiser
from .svgf import _make_grid_from_mv


class TemporalOIDNDenoiser(BaseDenoiser):
    """Practical hybrid temporal baseline: MV-warped history with variance clamping + OIDN."""

    def __init__(self, alpha: float = 0.25, clamp_sigma: float = 1.75, quality: str = "high"):
        self.alpha = float(alpha)
        self.clamp_sigma = float(clamp_sigma)
        self.oidn = OIDNDenoiser(quality=quality, use_aux=True, clean_aux=True)
        self.name = "T-OIDN"

    def denoise_sequence(
        self,
        seq: dict[str, np.ndarray],
        precomputed_spatial: np.ndarray | None = None,
    ) -> np.ndarray:
        color_np = seq["color"].astype(np.float32)
        alb_np = seq["albedo"].astype(np.float32)
        nrm_np = seq["normal"].astype(np.float32)
        dep_np = seq["depth"].astype(np.float32)
        inst_np = seq["instance_id"].astype(np.float32)
        mv_np = seq["motion_vectors"].astype(np.float32)

        T, H, W, _ = color_np.shape
        out = np.zeros_like(color_np, dtype=np.float32)

        prev_denoised = None
        prev_nrm = None
        prev_dep = None
        prev_inst = None

        for t in range(T):
            # Step 1: Spatially denoise current noisy frame via OIDN (or reuse precomputed)
            if precomputed_spatial is not None:
                spatial_t = precomputed_spatial[t].astype(np.float32)
            else:
                spatial_t = self.oidn.denoise_frame(color_np[t], alb_np[t], nrm_np[t])
            curr_t = torch.from_numpy(spatial_t).permute(2, 0, 1)[None, ...]
            nrm_t = torch.from_numpy(nrm_np[t]).permute(2, 0, 1)[None, ...]
            dep_t = torch.from_numpy(dep_np[t])[None, None, ...]
            inst_t = torch.from_numpy(inst_np[t])[None, None, ...]

            if t == 0 or prev_denoised is None:
                fused_t = curr_t
            else:
                mv_t = torch.from_numpy(mv_np[t]).permute(2, 0, 1)[None, ...]
                grid, in_bounds = _make_grid_from_mv(mv_t)
                w_prev = F.grid_sample(prev_denoised, grid, mode="bilinear", padding_mode="border", align_corners=False)
                w_nrm = F.grid_sample(prev_nrm, grid, mode="bilinear", padding_mode="border", align_corners=False)
                w_dep = F.grid_sample(prev_dep, grid, mode="bilinear", padding_mode="border", align_corners=False)
                w_inst = F.grid_sample(prev_inst, grid, mode="nearest", padding_mode="zeros", align_corners=False)

                n_ok = torch.sum(nrm_t * w_nrm, dim=1, keepdim=True) > 0.85
                z_ok = (torch.abs(dep_t - w_dep) / torch.clamp(dep_t, min=1e-2)) < 0.08
                i_ok = torch.abs(inst_t - w_inst) < 0.5
                valid = in_bounds & n_ok & z_ok & i_ok

                # 3x3 neighborhood variance clamping in log(1+x) space to avoid ghosting/firefly smear
                log_c = torch.log1p(torch.clamp(curr_t, min=0.0))
                log_w = torch.log1p(torch.clamp(w_prev, min=0.0))
                pad = F.pad(log_c, (1, 1, 1, 1), mode="replicate")
                unfolded = pad.unfold(2, 3, 1).unfold(3, 3, 1).reshape(1, 3, H, W, 9)
                mu = unfolded.mean(dim=-1)
                std = unfolded.std(dim=-1) + 1e-3
                clamped_log_w = torch.clamp(log_w, min=mu - self.clamp_sigma * std, max=mu + self.clamp_sigma * std)
                clamped_w = torch.expm1(clamped_log_w)

                blended = self.alpha * curr_t + (1.0 - self.alpha) * clamped_w
                fused_t = torch.where(valid, blended, curr_t)

            out[t] = np.maximum(fused_t[0].permute(1, 2, 0).numpy(), 0.0)
            prev_denoised = fused_t
            prev_nrm = nrm_t
            prev_dep = dep_t
            prev_inst = inst_t

        return out
