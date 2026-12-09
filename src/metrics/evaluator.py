"""Spatial and temporal perceptual metrics for HDR Monte Carlo sequences."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
import flip_evaluator
import pyfvvdp
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def aces_tonemap(hdr: np.ndarray, exposure: float = 1.0) -> np.ndarray:
    """Narkowicz ACES filmic curve mapping linear HDR [0, inf) -> linear [0, 1]."""
    x = np.maximum(hdr.astype(np.float32) * float(exposure), 0.0)
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    mapped = (x * (a * x + b)) / (x * (c * x + d) + e)
    return np.clip(mapped, 0.0, 1.0)


def linear_to_srgb(lin: np.ndarray) -> np.ndarray:
    lin = np.clip(lin.astype(np.float32), 0.0, 1.0)
    return np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.power(lin, 1.0 / 2.4) - 0.055)


def hdr_to_srgb(hdr: np.ndarray, exposure: float = 1.0) -> np.ndarray:
    return np.clip(linear_to_srgb(aces_tonemap(hdr, exposure=exposure)), 0.0, 1.0)


def auto_exposure_for_reference(ref: np.ndarray) -> float:
    """Choose a clean scene exposure so median/key luminance maps comfortably into ACES."""
    lum = 0.2126 * ref[..., 0] + 0.7152 * ref[..., 1] + 0.0722 * ref[..., 2]
    p75 = float(np.percentile(lum, 75))
    if p75 < 1e-4:
        return 1.0
    return float(np.clip(0.45 / p75, 0.1, 8.0))


def warp_sequence_frames(frames: np.ndarray, motion_vectors: np.ndarray) -> np.ndarray:
    """Warp frames[t-1] -> frame t using backward pixel-space motion_vectors [T, H, W, 2]."""
    T, H, W, C = frames.shape
    if T <= 1:
        return frames.copy()

    yy, xx = np.meshgrid(
        np.arange(H, dtype=np.float32) + 0.5,
        np.arange(W, dtype=np.float32) + 0.5,
        indexing="ij",
    )
    prev = torch.from_numpy(frames[:-1].astype(np.float32)).permute(0, 3, 1, 2)  # [T-1, C, H, W]
    mv = motion_vectors[1:].astype(np.float32)
    gx = 2.0 * ((xx[None, ...] + mv[..., 0]) / W) - 1.0
    gy = 2.0 * ((yy[None, ...] + mv[..., 1]) / H) - 1.0
    grid = torch.from_numpy(np.stack([gx, gy], axis=-1))  # [T-1, H, W, 2]
    warped = F.grid_sample(prev, grid, mode="bilinear", padding_mode="border", align_corners=False)
    out = np.empty_like(frames, dtype=np.float32)
    out[0] = frames[0]
    out[1:] = warped.permute(0, 2, 3, 1).numpy()
    return out


class SequenceEvaluator:
    """Computes spatial HDR/LDR perceptual errors and temporal stability metrics."""

    def __init__(self, fvvdp_device: str = "cpu", fps: float = 24.0):
        self.fps = float(fps)
        self._fvvdp = pyfvvdp.fvvdp(
            display_name="standard_fhd",
            color_space="sRGB",
            quiet=True,
            device=torch.device(fvvdp_device),
        )

    def evaluate(
        self,
        pred: np.ndarray,
        ref: np.ndarray,
        motion_vectors: np.ndarray,
        disocclusion: np.ndarray | None = None,
        exposure: float | None = None,
        compute_flip: bool = True,
        compute_fvvdp: bool = True,
        flip_stride: int = 2,
    ) -> dict[str, float]:
        """Evaluate a denoised HDR sequence [T, H, W, 3] against reference [T, H, W, 3]."""
        pred = np.maximum(np.nan_to_num(pred.astype(np.float32), 0.0, 0.0, 0.0), 0.0)
        ref = np.maximum(np.nan_to_num(ref.astype(np.float32), 0.0, 0.0, 0.0), 0.0)
        T = pred.shape[0]
        if exposure is None:
            exposure = auto_exposure_for_reference(ref)

        # 1. HDR numerical spatial metrics
        rel_mse = float(np.mean(((pred - ref) ** 2) / (ref ** 2 + 1e-3)))
        smape = float(np.mean(np.abs(pred - ref) / (np.abs(pred) + np.abs(ref) + 1e-3)))
        log_pred = np.log1p(pred)
        log_ref = np.log1p(ref)
        log_l1 = float(np.mean(np.abs(log_pred - log_ref)))

        # 2. Tonemapped LDR PSNR & SSIM
        pred_srgb = hdr_to_srgb(pred, exposure=exposure)
        ref_srgb = hdr_to_srgb(ref, exposure=exposure)
        psnrs = []
        ssims = []
        for t in range(T):
            mse_t = float(np.mean((ref_srgb[t] - pred_srgb[t]) ** 2))
            psnrs.append(float(10.0 * np.log10(1.0 / max(mse_t, 1e-10))))
            ssims.append(
                float(
                    structural_similarity(
                        ref_srgb[t], pred_srgb[t], data_range=1.0, channel_axis=-1
                    )
                )
            )
        psnr = float(np.mean(psnrs))
        ssim = float(np.mean(ssims))

        # 3. HDR-FLIP & LDR-FLIP (averaged over sampled frames for speed & exactness)
        hdr_flip = float("nan")
        ldr_flip = float("nan")
        if compute_flip:
            indices = list(range(0, T, max(1, int(flip_stride))))
            h_errs = []
            l_errs = []
            for t in indices:
                _, m_hdr, _ = flip_evaluator.evaluate(
                    ref[t] * exposure, pred[t] * exposure, "HDR", inputsRGB=False, applyMagma=False, computeMeanError=True
                )
                _, m_ldr, _ = flip_evaluator.evaluate(
                    ref_srgb[t], pred_srgb[t], "LDR", inputsRGB=True, applyMagma=False, computeMeanError=True
                )
                h_errs.append(float(m_hdr))
                l_errs.append(float(m_ldr))
            hdr_flip = float(np.mean(h_errs))
            ldr_flip = float(np.mean(l_errs))

        # 4. Temporal gradient, GT-calibrated motion-warped error, and temporal flicker
        if T >= 2:
            t_grad = float(np.mean(np.abs((log_pred[1:] - log_pred[:-1]) - (log_ref[1:] - log_ref[:-1]))))
            warped_pred = warp_sequence_frames(log_pred, motion_vectors)
            warped_ref = warp_sequence_frames(log_ref, motion_vectors)
            warp_diff = np.abs((log_pred[1:] - warped_pred[1:]) - (log_ref[1:] - warped_ref[1:]))
            if disocclusion is not None:
                valid = (~disocclusion[1:]).astype(np.float32)[..., None]
                denom = max(float(np.sum(valid)) * 3.0, 1.0)
                t_warp_gt = float(np.sum(warp_diff * valid) / denom)
            else:
                t_warp_gt = float(np.mean(warp_diff))
        else:
            t_grad = 0.0
            t_warp_gt = 0.0

        if T >= 3:
            lap_pred = log_pred[2:] - 2.0 * log_pred[1:-1] + log_pred[:-2]
            lap_ref = log_ref[2:] - 2.0 * log_ref[1:-1] + log_ref[:-2]
            t_flicker = float(np.mean(np.abs(lap_pred - lap_ref)))
        else:
            t_flicker = 0.0

        # 5. FovVideoVDP JOD
        fvvdp_jod = float("nan")
        if compute_fvvdp and T >= 2:
            t_vid = torch.from_numpy(pred_srgb).permute(3, 0, 1, 2)[None, ...].contiguous()
            r_vid = torch.from_numpy(ref_srgb).permute(3, 0, 1, 2)[None, ...].contiguous()
            jod, _ = self._fvvdp.predict(t_vid, r_vid, dim_order="BCFHW", frames_per_second=self.fps)
            fvvdp_jod = float(jod)

        return {
            "HDR-FLIP": hdr_flip,
            "LDR-FLIP": ldr_flip,
            "RelMSE": rel_mse,
            "SMAPE": smape,
            "Log-L1": log_l1,
            "PSNR": psnr,
            "SSIM": ssim,
            "FovVideoVDP": fvvdp_jod,
            "tWarp_gt": t_warp_gt,
            "tGrad": t_grad,
            "tFlicker": t_flicker,
        }
