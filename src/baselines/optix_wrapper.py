"""NVIDIA OptiX AI Temporal Denoiser wrapper via ctypes + PyTorch CUDA buffers."""
from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np
import torch

from .base import BaseDenoiser

_LIB_PATH = Path(__file__).resolve().parent / "liboptix_denoiser.so"


def _load_optix_lib():
    if not _LIB_PATH.is_file():
        raise FileNotFoundError(
            f"Compiled OptiX bridge not found at {_LIB_PATH}. "
            "Build it on an NVIDIA GPU host with g++ and third_party/optix-dev."
        )
    lib = ctypes.CDLL(str(_LIB_PATH))
    lib.optix_bridge_init.argtypes = [
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.optix_bridge_init.restype = ctypes.c_int

    lib.optix_bridge_setup.argtypes = [
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_uint64,
        ctypes.c_size_t,
        ctypes.c_uint64,
        ctypes.c_size_t,
        ctypes.c_uint64,
    ]
    lib.optix_bridge_setup.restype = ctypes.c_int

    lib.optix_bridge_invoke_frame.argtypes = [
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_size_t,
        ctypes.c_uint64,
        ctypes.c_size_t,
        ctypes.c_uint64,
    ]
    lib.optix_bridge_invoke_frame.restype = ctypes.c_int
    return lib


class OptiXTemporalDenoiser(BaseDenoiser):
    """NVIDIA OptiX AI Temporal Denoiser (OPTIX_DENOISER_MODEL_KIND_TEMPORAL_AOV)."""

    def __init__(
        self,
        flow_sign: float = -1.0,
        normal_space: str = "camera",
        use_aov_temporal: bool = True,
    ):
        if not torch.cuda.is_available():
            raise RuntimeError("OptiXTemporalDenoiser requires a CUDA GPU")
        self.lib = _load_optix_lib()
        self.flow_sign = float(flow_sign)
        self.normal_space = normal_space
        self.use_aov_temporal = bool(use_aov_temporal)
        self.name = "OptiX-Temporal"

    def denoise_sequence(self, seq: dict[str, np.ndarray]) -> np.ndarray:
        color = np.maximum(np.asarray(seq["color"], dtype=np.float32), 0.0)
        albedo = np.clip(np.asarray(seq["albedo"], dtype=np.float32), 0.0, 1.0)
        normal = np.asarray(seq["normal"], dtype=np.float32)
        mv = np.asarray(seq["motion_vectors"], dtype=np.float32)
        c2w = seq.get("c2w")

        T, H, W, _ = color.shape
        device = torch.device("cuda")
        # Ensure CUDA primary context is active before querying stream / cuCtxGetCurrent
        _ = torch.empty(1, device=device)
        stream_ptr = int(torch.cuda.current_stream(device).cuda_stream)

        state_bytes = ctypes.c_size_t(0)
        scratch_bytes = ctypes.c_size_t(0)
        internal_px_bytes = ctypes.c_size_t(0)
        rc = self.lib.optix_bridge_init(
            W,
            H,
            1 if self.use_aov_temporal else 0,
            stream_ptr,
            ctypes.byref(state_bytes),
            ctypes.byref(scratch_bytes),
            ctypes.byref(internal_px_bytes),
        )
        if rc != 0:
            raise RuntimeError(f"optix_bridge_init failed with code {rc}")

        state_buf = torch.empty(state_bytes.value, dtype=torch.uint8, device=device)
        scratch_buf = torch.empty(scratch_bytes.value, dtype=torch.uint8, device=device)
        rc = self.lib.optix_bridge_setup(
            W,
            H,
            int(state_buf.data_ptr()),
            state_bytes.value,
            int(scratch_buf.data_ptr()),
            scratch_bytes.value,
            stream_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"optix_bridge_setup failed with code {rc}")

        ipx = max(internal_px_bytes.value, 1)
        internal_prev = torch.zeros(H * W * ipx, dtype=torch.uint8, device=device)
        internal_curr = torch.zeros(H * W * ipx, dtype=torch.uint8, device=device)
        out_prev = torch.zeros((H, W, 3), dtype=torch.float32, device=device)
        out_seq = np.empty((T, H, W, 3), dtype=np.float32)

        for t in range(T):
            col_t = torch.from_numpy(np.ascontiguousarray(color[t])).to(device)
            alb_t = torch.from_numpy(np.ascontiguousarray(albedo[t])).to(device)
            nrm_t = torch.from_numpy(np.ascontiguousarray(normal[t])).to(device)
            if self.normal_space == "camera" and c2w is not None:
                rot_w2c = torch.from_numpy(
                    np.linalg.inv(c2w[t].astype(np.float64))[:3, :3].astype(np.float32)
                ).to(device)
                nrm_t = torch.einsum("ij,hwj->hwi", rot_w2c, nrm_t).contiguous()
                norms = torch.linalg.norm(nrm_t, dim=-1, keepdim=True)
                nrm_t = torch.where(norms > 1e-6, nrm_t / norms.clamp_min(1e-8), 0.0)

            flow_arr = np.zeros((H, W, 2), dtype=np.float32) if t == 0 else (self.flow_sign * mv[t])
            flow_t = torch.from_numpy(np.ascontiguousarray(flow_arr, dtype=np.float32)).to(device)
            out_t = torch.empty((H, W, 3), dtype=torch.float32, device=device)

            rc = self.lib.optix_bridge_invoke_frame(
                W,
                H,
                1 if t > 0 else 0,
                int(col_t.data_ptr()),
                int(alb_t.data_ptr()),
                int(nrm_t.data_ptr()),
                int(flow_t.data_ptr()),
                int((col_t if t == 0 else out_prev).data_ptr()),
                int(out_t.data_ptr()),
                int(internal_prev.data_ptr()),
                int(internal_curr.data_ptr()),
                int(state_buf.data_ptr()),
                state_bytes.value,
                int(scratch_buf.data_ptr()),
                scratch_bytes.value,
                stream_ptr,
            )
            if rc != 0:
                raise RuntimeError(f"optix_bridge_invoke_frame(t={t}) failed with code {rc}")

            torch.cuda.synchronize(device)
            out_seq[t] = np.maximum(out_t.cpu().numpy(), 0.0)
            out_prev = out_t
            internal_prev, internal_curr = internal_curr, internal_prev

        return out_seq
