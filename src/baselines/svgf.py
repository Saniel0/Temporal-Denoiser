"""Vectorized PyTorch (MPS/CPU) implementations of SVGF (2017) and A-SVGF (2018)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .base import BaseDenoiser


def _luminance(rgb: torch.Tensor) -> torch.Tensor:
    """Compute Rec.709 luminance [B, 1, H, W] from [B, 3, H, W]."""
    return 0.2126 * rgb[:, 0:1] + 0.7152 * rgb[:, 1:2] + 0.0722 * rgb[:, 2:3]


def _make_grid_from_mv(mv_xy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert pixel-space backward MV [B, 2, H, W] (dx, dy) to grid_sample [-1,1] + in_bounds."""
    B, _, H, W = mv_xy.shape
    device, dtype = mv_xy.device, mv_xy.dtype
    yy, xx = torch.meshgrid(
        torch.arange(H, device=device, dtype=dtype) + 0.5,
        torch.arange(W, device=device, dtype=dtype) + 0.5,
        indexing="ij",
    )
    x_prev = xx[None, ...] + mv_xy[:, 0]
    y_prev = yy[None, ...] + mv_xy[:, 1]
    in_bounds = (
        (x_prev >= 0.5) & (x_prev <= W - 0.5) & (y_prev >= 0.5) & (y_prev <= H - 0.5)
    ).unsqueeze(1)
    gx = 2.0 * (x_prev / W) - 1.0
    gy = 2.0 * (y_prev / H) - 1.0
    grid = torch.stack([gx, gy], dim=-1)  # [B, H, W, 2]
    return grid, in_bounds


def _atrous_step(
    color: torch.Tensor,
    variance: torch.Tensor,
    normal: torch.Tensor,
    depth: torch.Tensor,
    step: int,
    sigma_l: float = 4.0,
    sigma_n: float = 128.0,
    sigma_z: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single edge-stopping 5x5 à-trous wavelet pass on [1, 3, H, W] color & [1, 1, H, W] var."""
    # Gaussian spatial weights for 5x5 à-trous kernel: [1/16, 1/4, 3/8, 1/4, 1/16] outer product
    k1d = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0], device=color.device, dtype=color.dtype) / 16.0
    k2d = k1d[:, None] * k1d[None, :]  # [5, 5]

    # Smooth variance with 3x3 Gaussian before computing luminance edge-stopping scale
    var_pad = F.pad(variance, (1, 1, 1, 1), mode="replicate")
    k3 = torch.tensor(
        [[1, 2, 1], [2, 4, 2], [1, 2, 1]], device=color.device, dtype=color.dtype
    ) / 16.0
    var_smooth = F.conv2d(var_pad, k3[None, None, ...])
    std_l = torch.sqrt(torch.clamp(var_smooth, min=0.0)) + 1e-4

    lum_c = _luminance(color)
    # Depth gradient normalization
    pad = 2 * step
    c_pad = F.pad(color, (pad, pad, pad, pad), mode="replicate")
    v_pad = F.pad(variance, (pad, pad, pad, pad), mode="replicate")
    l_pad = F.pad(lum_c, (pad, pad, pad, pad), mode="replicate")
    n_pad = F.pad(normal, (pad, pad, pad, pad), mode="replicate")
    z_pad = F.pad(depth, (pad, pad, pad, pad), mode="replicate")

    H, W = color.shape[2], color.shape[3]
    z_scale = torch.clamp(torch.abs(depth) * 0.05, min=1e-3)

    sum_w = torch.zeros_like(variance)
    sum_c = torch.zeros_like(color)
    sum_v = torch.zeros_like(variance)

    for dy in range(-2, 3):
        for dx in range(-2, 3):
            y0 = pad + dy * step
            x0 = pad + dx * step
            c_q = c_pad[:, :, y0 : y0 + H, x0 : x0 + W]
            v_q = v_pad[:, :, y0 : y0 + H, x0 : x0 + W]
            l_q = l_pad[:, :, y0 : y0 + H, x0 : x0 + W]
            n_q = n_pad[:, :, y0 : y0 + H, x0 : x0 + W]
            z_q = z_pad[:, :, y0 : y0 + H, x0 : x0 + W]

            w_l = torch.exp(-torch.abs(lum_c - l_q) / (sigma_l * std_l))
            ndot = torch.clamp(torch.sum(normal * n_q, dim=1, keepdim=True), min=0.0)
            w_n = torch.pow(ndot, sigma_n)
            w_z = torch.exp(-torch.abs(depth - z_q) / (sigma_z * z_scale * max(step, 1)))

            w = k2d[dy + 2, dx + 2] * w_l * w_n * w_z
            sum_w = sum_w + w
            sum_c = sum_c + w * c_q
            sum_v = sum_v + (w * w) * v_q

    safe_w = torch.clamp(sum_w, min=1e-6)
    return sum_c / safe_w, sum_v / (safe_w * safe_w)


class SVGFDenoiser(BaseDenoiser):
    """Spatiotemporal Variance-Guided Filtering (Schied et al., HPG 2017) on PyTorch MPS/CPU."""

    def __init__(
        self,
        alpha_min: float = 0.05,
        moments_alpha_min: float = 0.20,
        atrous_levels: int = 5,
        adaptive_gradient: bool = False,
        device: str | None = None,
    ):
        self.alpha_min = float(alpha_min)
        self.moments_alpha_min = float(moments_alpha_min)
        self.atrous_levels = int(atrous_levels)
        self.adaptive_gradient = bool(adaptive_gradient)
        self.name = "A-SVGF" if adaptive_gradient else "SVGF"
        if device is None:
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)

    @torch.no_grad()
    def denoise_sequence(self, seq: dict[str, np.ndarray]) -> np.ndarray:
        color_np = seq["color"].astype(np.float32)
        alb_np = seq["albedo"].astype(np.float32)
        nrm_np = seq["normal"].astype(np.float32)
        depth_np = seq["depth"].astype(np.float32)
        inst_np = seq["instance_id"].astype(np.float32)
        mv_np = seq["motion_vectors"].astype(np.float32)

        T, H, W, _ = color_np.shape
        out = np.zeros_like(color_np, dtype=np.float32)

        prev_filtered_demod = None
        prev_moments = None
        prev_hist_len = None
        prev_nrm = None
        prev_depth = None
        prev_inst = None
        prev_lum_smooth = None

        for t in range(T):
            c = torch.from_numpy(color_np[t]).to(self.device).permute(2, 0, 1)[None, ...]
            alb = torch.from_numpy(alb_np[t]).to(self.device).permute(2, 0, 1)[None, ...]
            nrm = torch.from_numpy(nrm_np[t]).to(self.device).permute(2, 0, 1)[None, ...]
            dep = torch.from_numpy(depth_np[t]).to(self.device)[None, None, ...]
            inst = torch.from_numpy(inst_np[t]).to(self.device)[None, None, ...]
            mv = torch.from_numpy(mv_np[t]).to(self.device).permute(2, 0, 1)[None, ...]

            # Safe albedo demodulation: skip mirrors/glass/emitters where diffuse albedo ~ 0
            demod_mask = (alb > 0.02).all(dim=1, keepdim=True) | (alb.max(dim=1, keepdim=True).values > 0.04)
            safe_alb = torch.where(alb > 0.02, alb, torch.ones_like(alb))
            demod_c = torch.where(demod_mask, c / safe_alb, c)

            lum = _luminance(demod_c)
            moments = torch.cat([lum, lum * lum], dim=1)

            if t == 0 or prev_filtered_demod is None:
                hist_len = torch.ones((1, 1, H, W), device=self.device)
                accum_c = demod_c
                accum_m = moments
                # Spatial 5x5 variance estimate on frame 0
                var = self._spatial_variance(lum, nrm, dep)
            else:
                grid, in_bounds = _make_grid_from_mv(mv)
                w_color = F.grid_sample(prev_filtered_demod, grid, mode="bilinear", padding_mode="border", align_corners=False)
                w_moments = F.grid_sample(prev_moments, grid, mode="bilinear", padding_mode="border", align_corners=False)
                w_hist = F.grid_sample(prev_hist_len, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
                w_nrm = F.grid_sample(prev_nrm, grid, mode="bilinear", padding_mode="border", align_corners=False)
                w_dep = F.grid_sample(prev_depth, grid, mode="bilinear", padding_mode="border", align_corners=False)
                w_inst = F.grid_sample(prev_inst, grid, mode="nearest", padding_mode="zeros", align_corners=False)

                n_dot = torch.sum(nrm * w_nrm, dim=1, keepdim=True)
                rel_z = torch.abs(dep - w_dep) / torch.clamp(dep, min=1e-2)
                inst_ok = torch.abs(inst - w_inst) < 0.5
                consistent = in_bounds & (n_dot > 0.85) & (rel_z < 0.08) & inst_ok

                hist_len = torch.where(consistent, torch.clamp(w_hist + 1.0, max=32.0), torch.ones_like(w_hist))
                alpha = torch.clamp(1.0 / hist_len, min=self.alpha_min)
                alpha_m = torch.clamp(1.0 / hist_len, min=self.moments_alpha_min)

                if self.adaptive_gradient:
                    # A-SVGF: compare 9x9 smoothed current demod luminance vs 9x9 smoothed warped accumulated history
                    curr_lum_s = F.avg_pool2d(F.pad(lum, (4, 4, 4, 4), mode="replicate"), 9, stride=1)
                    hist_lum_s = F.avg_pool2d(F.pad(_luminance(w_color), (4, 4, 4, 4), mode="replicate"), 9, stride=1)
                    grad_mag = torch.abs(curr_lum_s - hist_lum_s) / (curr_lum_s + hist_lum_s + 0.06)
                    boost = torch.clamp((grad_mag - 0.08) * 3.5, min=0.0, max=0.90)
                    alpha = torch.clamp(torch.maximum(alpha, boost), max=1.0)
                    alpha_m = torch.clamp(torch.maximum(alpha_m, boost), max=1.0)
                    hist_len = torch.where(boost > 0.20, torch.clamp(hist_len * (1.0 - boost), min=1.0), hist_len)

                accum_c = torch.where(consistent, alpha * demod_c + (1.0 - alpha) * w_color, demod_c)
                accum_m = torch.where(consistent, alpha_m * moments + (1.0 - alpha_m) * w_moments, moments)

                temporal_var = torch.clamp(accum_m[:, 1:2] - accum_m[:, 0:1] ** 2, min=0.0)
                spatial_var = self._spatial_variance(accum_m[:, 0:1], nrm, dep)
                var = torch.where(hist_len < 4.0, spatial_var, temporal_var)

            # À-trous wavelet spatial filtering
            filt_c = accum_c
            filt_v = var
            history_feedback = accum_c
            for lvl in range(self.atrous_levels):
                step = 1 << lvl
                filt_c, filt_v = _atrous_step(filt_c, filt_v, nrm, dep, step=step)
                if lvl == 0:
                    # SVGF feeds back level-1 filtered color to prevent runaway ringing
                    history_feedback = filt_c

            # Remodulate albedo
            remod = torch.where(demod_mask, filt_c * safe_alb, filt_c)
            out[t] = np.maximum(remod[0].permute(1, 2, 0).cpu().numpy(), 0.0)

            prev_filtered_demod = history_feedback
            prev_moments = accum_m
            prev_hist_len = hist_len
            prev_nrm = nrm
            prev_depth = dep
            prev_inst = inst
            if self.adaptive_gradient:
                prev_lum_smooth = F.avg_pool2d(F.pad(lum, (3, 3, 3, 3), mode="replicate"), 7, stride=1)

        return out

    def _spatial_variance(self, lum: torch.Tensor, normal: torch.Tensor, depth: torch.Tensor) -> torch.Tensor:
        """Compute bilateral 7x7 spatial variance estimate for low-history pixels."""
        pad = 3
        l_pad = F.pad(lum, (pad, pad, pad, pad), mode="replicate")
        n_pad = F.pad(normal, (pad, pad, pad, pad), mode="replicate")
        z_pad = F.pad(depth, (pad, pad, pad, pad), mode="replicate")
        H, W = lum.shape[2], lum.shape[3]
        z_scale = torch.clamp(torch.abs(depth) * 0.05, min=1e-3)
        sum_w = torch.zeros_like(lum)
        sum_l = torch.zeros_like(lum)
        sum_l2 = torch.zeros_like(lum)
        for dy in range(-3, 4, 2):
            for dx in range(-3, 4, 2):
                lq = l_pad[:, :, pad + dy : pad + dy + H, pad + dx : pad + dx + W]
                nq = n_pad[:, :, pad + dy : pad + dy + H, pad + dx : pad + dx + W]
                zq = z_pad[:, :, pad + dy : pad + dy + H, pad + dx : pad + dx + W]
                wn = torch.pow(torch.clamp(torch.sum(normal * nq, dim=1, keepdim=True), min=0.0), 64.0)
                wz = torch.exp(-torch.abs(depth - zq) / z_scale)
                w = wn * wz
                sum_w = sum_w + w
                sum_l = sum_l + w * lq
                sum_l2 = sum_l2 + w * (lq * lq)
        sw = torch.clamp(sum_w, min=1e-6)
        mean_l = sum_l / sw
        mean_l2 = sum_l2 / sw
        return torch.clamp(mean_l2 - mean_l * mean_l, min=1e-4)


class ASVGFDenoiser(SVGFDenoiser):
    """Adaptive SVGF (Schied et al., HPG 2018) with temporal shading gradient alpha boost."""

    def __init__(self, **kwargs):
        kwargs["adaptive_gradient"] = True
        super().__init__(**kwargs)
