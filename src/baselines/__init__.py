"""Runnable state-of-the-art and classical baseline denoisers."""
from .base import BaseDenoiser
from .oidn_wrapper import OIDNDenoiser
from .svgf import ASVGFDenoiser, SVGFDenoiser
from .spatial_atrous import SpatialAtrousDenoiser
from .temporal_oidn import TemporalOIDNDenoiser
from .nppd_wrapper import NPPDDenoiser

try:
    from .optix_wrapper import OptiXTemporalDenoiser
except Exception:  # pragma: no cover - optional NVIDIA/Linux runtime
    OptiXTemporalDenoiser = None  # type: ignore[assignment,misc]

__all__ = [
    "BaseDenoiser",
    "OIDNDenoiser",
    "SVGFDenoiser",
    "ASVGFDenoiser",
    "SpatialAtrousDenoiser",
    "TemporalOIDNDenoiser",
    "NPPDDenoiser",
    "OptiXTemporalDenoiser",
]
