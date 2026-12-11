"""FP16 weight packing and mixed-precision inference for the denoiser."""

import torch
from torch import nn

from .temporal_filter import model_from_checkpoint


def pack_checkpoint(source, storage, parent_sha256):
    if storage != "fp16":
        raise ValueError(f"Unsupported weight format {storage}")
    return {
        "precision_version": 1,
        "storage": storage,
        "model": {name: value.half() for name, value in source["model"].items()},
        "scales": {},
        "with_prior": source.get("with_prior", False),
        "paired_correction": source.get("paired_correction", False),
        "source_sha256": parent_sha256,
    }


class MixedPrecisionFrame(nn.Module):
    """Accept FP32 frames and keep recurrent HDR state and reprojection in FP32."""

    def __init__(self, model, device_type="cuda"):
        super().__init__()
        self.model = model
        self.device_type = device_type

    def initial_state(self, frame):
        return self.model.initial_state(frame)

    def forward(self, frame, history):
        with torch.autocast(self.device_type, dtype=torch.float16):
            return self.model(frame, history)


def inference_model(checkpoint, device, *, optimize_fp16=False):
    device = torch.device(device)
    if optimize_fp16 and (
        checkpoint.get("storage") != "fp16"
        or not checkpoint.get("with_prior")
        or checkpoint.get("paired_correction")
    ):
        raise ValueError("The folded decoder requires a hybrid FP16 weight pack")
    if "precision_version" not in checkpoint:
        return model_from_checkpoint(checkpoint).to(device).eval()
    if checkpoint["precision_version"] != 1 or checkpoint.get("storage") != "fp16":
        raise ValueError("Unsupported precision checkpoint")
    model = model_from_checkpoint(checkpoint).eval()
    if optimize_fp16:
        from .inference_decoder import InferenceSpatialPrior

        model.prior = InferenceSpatialPrior(model.prior)
    if device.type != "cuda":
        return model.to(device)
    model.to(device=device, dtype=torch.float16, memory_format=torch.channels_last)
    return MixedPrecisionFrame(model).eval()
