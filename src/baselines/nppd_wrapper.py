"""Pure-PyTorch wrapper for pretrained NPPD (Bálint et al., SIGGRAPH 2023 / CGF)."""
from __future__ import annotations

import glob
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BaseDenoiser

_NPPD_SRC = Path(__file__).resolve().parents[2] / "third_party" / "nppd" / "src"


def _ensure_nppd_imports():
    if str(_NPPD_SRC) not in sys.path:
        sys.path.insert(0, str(_NPPD_SRC))
    from networks.convnext import ConvUNeXt
    from networks.convunet import ConvUNet
    from partitioning_pyramid import PartitioningPyramid

    return ConvUNet, ConvUNeXt, PartitioningPyramid


def _normalize_radiance(x: torch.Tensor) -> torch.Tensor:
    dims = list(range(1, x.dim()))
    mean = torch.mean(x, dim=dims, keepdim=True) + 1e-8
    return x / mean


def _clip_logp1(x: torch.Tensor) -> torch.Tensor:
    return torch.log(torch.clamp(x, min=0.0) + 1.0)


def _backproject_grid(motion_ij: torch.Tensor) -> torch.Tensor:
    """Equivalent to noisebase.torch.backproject_pixel_centers(..., crop=0, as_grid=True)."""
    _, _, H, W = motion_ij.shape
    dtype, device = motion_ij.dtype, motion_ij.device
    grid_ij = torch.stack(
        torch.meshgrid(
            torch.arange(0, H, dtype=dtype, device=device),
            torch.arange(0, W, dtype=dtype, device=device),
            indexing="ij",
        ),
        dim=0,
    )  # [2, H, W]
    pixel_pos = grid_ij[None, ...] + motion_ij  # [B, 2, H, W] in (i, j)
    pixel_pos_xy = torch.permute(torch.flip(pixel_pos, (1,)), (0, 2, 3, 1)) + 0.5
    scale = torch.tensor([W, H], dtype=dtype, device=device)
    return (pixel_pos_xy / scale) * 2.0 - 1.0


def _world_normals_to_nppd_camera(w_normal: np.ndarray, c2w: np.ndarray) -> np.ndarray:
    """Convert Mitsuba world normals [H,W,3] to Noisebase screen_space_normal [3,H,W].

    In Mitsuba c2w: col 0 = left (+X_cam), col 1 = up (+Y_cam), col 2 = forward (+Z_cam).
    In Noisebase screen_space_normal: W = forward, U = right = -left, V = up,
    and channels are [dot(n, W), dot(n, U), dot(n, V)].
    """
    W_vec = c2w[:3, 2]
    U_vec = -c2w[:3, 0]
    V_vec = c2w[:3, 1]
    basis = np.stack([W_vec, U_vec, V_vec], axis=0)  # [3, 3]
    # w_normal: [H, W, 3] -> [3, H, W]
    return np.einsum("ji,hwi->jhw", basis, w_normal).astype(np.float32)


class NPPDDenoiser(BaseDenoiser):
    """Pretrained Neural Partitioning Pyramids denoiser (small_2_spp / small_4_spp / large_8_spp)."""

    def __init__(
        self,
        variant: str = "small_4_spp",
        weights_root: Path | str = Path("third_party/nppd_weights/outputs"),
        device: str | None = None,
    ):
        self.variant = variant
        self.name = f"NPPD-{variant}"
        if device is None:
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)

        ConvUNet, ConvUNeXt, PartitioningPyramid = _ensure_nppd_imports()
        self.encoder = nn.Sequential(
            nn.Conv2d(10, 32, 1),
            nn.LeakyReLU(0.3),
            nn.Conv2d(32, 32, 1),
            nn.LeakyReLU(0.3),
            nn.Conv2d(32, 32, 1),
        )
        self.filter = PartitioningPyramid()
        if variant.startswith("large"):
            self.weight_predictor = ConvUNeXt(70, self.filter.inputs)
        else:
            self.weight_predictor = ConvUNet(70, self.filter.inputs)

        ckpt_pattern = str(Path(weights_root) / variant / "ckpt_epoch" / "*.ckpt")
        ckpts = sorted(glob.glob(ckpt_pattern))
        if not ckpts:
            raise FileNotFoundError(f"No NPPD checkpoint found matching {ckpt_pattern}")
        state = torch.load(ckpts[0], map_location="cpu", weights_only=False)["state_dict"]

        enc_sd = {k[len("encoder.") :]: v for k, v in state.items() if k.startswith("encoder.")}
        wp_sd = {
            k[len("weight_predictor.") :]: v
            for k, v in state.items()
            if k.startswith("weight_predictor.")
        }
        self.encoder.load_state_dict(enc_sd, strict=True)
        self.weight_predictor.load_state_dict(wp_sd, strict=True)
        self.encoder.to(self.device).eval()
        self.weight_predictor.to(self.device).eval()

    @torch.no_grad()
    def denoise_sequence(self, seq: dict[str, np.ndarray], spp: int | None = None) -> np.ndarray:
        """Denoise sequence using per-sample [T, S, H, W, 3] inputs when available."""
        samples_4 = seq.get("samples_4spp")
        if spp is None:
            # Infer requested spp from color vs samples_4spp or default S=1/4
            if samples_4 is not None and np.allclose(seq["color"][0], samples_4[0, 0], atol=1e-3):
                S = 1
            elif samples_4 is not None:
                S = 4
            else:
                S = 1
        else:
            S = min(int(spp), 4)

        T, H, W, _ = seq["color"].shape
        out = np.zeros((T, H, W, 3), dtype=np.float32)

        # Pad to multiple of 32 for 5-level ConvUNet downsampling
        pad_h = (32 - H % 32) % 32
        pad_w = (32 - W % 32) % 32
        Hp, Wp = H + pad_h, W + pad_w

        temporal = torch.zeros((1, 38, Hp, Wp), dtype=torch.float32, device=self.device)

        for t in range(T):
            if samples_4 is not None and S > 1:
                col_hwsc = np.transpose(samples_4[t, :S], (1, 2, 0, 3))  # [H, W, S, 3] -> wait
                # [S, H, W, 3] -> [3, H, W, S]
                col_3hws = np.transpose(samples_4[t, :S], (3, 1, 2, 0)).astype(np.float32)
            else:
                col_3hws = np.transpose(seq["color"][t], (2, 0, 1))[..., None].astype(np.float32)
                S = 1

            c2w = seq["c2w"][t]
            cam_pos = c2w[:3, 3]
            pos_w = seq["position"][t]
            valid_pos = np.linalg.norm(seq["normal"][t], axis=-1) > 1e-4
            dist = np.linalg.norm(pos_w - cam_pos[None, None, :], axis=-1)
            log_dep = np.where(valid_pos & (dist > 1e-4), np.log(1.0 + 1.0 / np.maximum(dist, 1e-4)), 0.0).astype(
                np.float32
            )
            cam_nrm = _world_normals_to_nppd_camera(seq["normal"][t], c2w)
            alb_3hw = np.transpose(seq["albedo"][t], (2, 0, 1)).astype(np.float32)
            mv_xy = seq["motion_vectors"][t]
            mv_ij = np.stack([mv_xy[..., 1], mv_xy[..., 0]], axis=0).astype(np.float32)

            # Build [1, C, Hp, Wp] tensors and expand across S
            def _to_pad(arr_chw: np.ndarray) -> torch.Tensor:
                t_arr = torch.from_numpy(arr_chw).to(self.device)[None, ...]
                if pad_h > 0 or pad_w > 0:
                    t_arr = F.pad(t_arr, (0, pad_w, 0, pad_h), mode="replicate")
                return t_arr

            dep_t = _to_pad(log_dep[None, ...]).unsqueeze(-1).expand(-1, -1, -1, -1, S)
            nrm_t = _to_pad(cam_nrm).unsqueeze(-1).expand(-1, -1, -1, -1, S)
            alb_t = _to_pad(alb_3hw).unsqueeze(-1).expand(-1, -1, -1, -1, S)
            col_t = torch.from_numpy(col_3hws).to(self.device)[None, ...]
            if pad_h > 0 or pad_w > 0:
                col_t = torch.stack(
                    [F.pad(col_t[..., s], (0, pad_w, 0, pad_h), mode="replicate") for s in range(S)],
                    dim=-1,
                )
            mv_t = _to_pad(mv_ij)

            output, temporal = self.forward_frame(temporal, dep_t, nrm_t, alb_t, col_t, mv_t)
            out[t] = np.maximum(output[0, :, :H, :W].permute(1, 2, 0).cpu().numpy(), 0.0)

        return out

    @torch.no_grad()
    def forward_frame(self, temporal, dep_t, nrm_t, alb_t, col_t, mv_t):
        """Run one recurrent update on prepared, padded device tensors."""
        grid = _backproject_grid(mv_t)
        reproj = F.grid_sample(temporal, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        prev_color = reproj[:, :3]
        prev_output = reproj[:, 3:6]
        prev_feature = reproj[:, 6:]

        enc_in = torch.cat((dep_t, nrm_t, alb_t, _clip_logp1(_normalize_radiance(col_t))), dim=1)
        # [1, 10, Hp, Wp, S] -> [S, 10, Hp, Wp]
        enc_flat = enc_in.permute(0, 4, 1, 2, 3).flatten(0, 1)
        feat = self.encoder(enc_flat).unflatten(0, (1, col_t.shape[-1])).mean(dim=1)
        color_mean = col_t.mean(dim=-1)

        wp_in = torch.cat(
            (
                _clip_logp1(_normalize_radiance(torch.cat((prev_color, color_mean), dim=1))),
                prev_feature,
                feat,
            ),
            dim=1,
        )
        weights = self.weight_predictor(wp_in)
        t_lambda = torch.sigmoid(weights[0][:, self.filter.t_lambda_index, None])
        color_blend = t_lambda * prev_color + (1.0 - t_lambda) * color_mean
        feat_blend = t_lambda * prev_feature + (1.0 - t_lambda) * feat
        output = self.filter(weights, color_blend, prev_output)

        return output, torch.cat((color_blend, output, feat_blend), dim=1)
