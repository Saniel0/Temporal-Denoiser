"""Post-training weight formats and an optional CUDA inference path for the release."""

import torch
from torch import nn

from .temporal_filter import model_from_checkpoint

FORMATS = ("fp16", "int8", "fp8")


def prior_block_weight(name):
    return name.startswith(("prior.encoder.", "prior.decoder.")) and name.endswith(
        ".weight"
    )


def pack_checkpoint(source, storage, parent_sha256):
    if storage not in FORMATS:
        raise ValueError(f"Unknown weight format {storage}")
    packed, scales = {}, {}
    for name, value in source["model"].items():
        if storage == "fp16" or value.ndim != 4:
            packed[name] = value.half()
            continue
        # cuDNN's signed INT8 convolution uses one weight scale per tensor.
        # All other 8-bit filters can use a finer scale per output channel.
        limit = 127 if storage == "int8" else 448
        maximum = value.abs().amax(dim=(1, 2, 3), keepdim=True)
        if storage == "int8" and prior_block_weight(name):
            maximum = maximum.amax()
        scale = torch.where(maximum > 0, maximum / limit, 1)
        units = (value / scale).clamp(-limit, limit)
        packed[name] = (
            units.round().to(torch.int8)
            if storage == "int8"
            else units.to(torch.float8_e4m3fn)
        )
        scales[name] = scale
    return {
        "precision_version": 1,
        "storage": storage,
        "model": packed,
        "scales": scales,
        "with_prior": source.get("with_prior", False),
        "paired_correction": source.get("paired_correction", False),
        "source_sha256": parent_sha256,
    }


def unpack_checkpoint(checkpoint):
    if checkpoint.get("precision_version") != 1 or checkpoint["storage"] not in FORMATS:
        raise ValueError("Unsupported precision checkpoint")
    values = {}
    for name, weight in checkpoint["model"].items():
        value = weight.float()
        if name in checkpoint["scales"]:
            scale = checkpoint["scales"][name]
            if "group_size" in checkpoint:
                flat = value.flatten(1)
                scale = scale.repeat_interleave(checkpoint["group_size"], dim=1)
                value = (flat * scale[:, : flat.size(1)]).reshape_as(value)
            else:
                value = value * scale
        values[name] = value
    return {**checkpoint, "model": values}


class CudaInt8Pair(nn.Module):
    """Two fused cuDNN Conv-ReLUs with one quantize/dequantize boundary per block."""

    def __init__(self, path, layers, checkpoint, device):
        super().__init__()
        self.packed = []
        self.steps = checkpoint["activation_steps"][path]
        for i in (0, 2):
            conv = layers[i]
            key = f"{path}.{i}.weight"
            step = checkpoint["scales"][key].item()
            # Recover the exact signed codes on CUDA using the measured weight scale.
            weight = checkpoint["model"][key].to(device, torch.float32) * step
            weight = torch.quantize_per_tensor(weight, step, 0, torch.qint8)
            self.packed.append(
                torch.ops.quantized.conv2d_prepack(
                    weight,
                    conv.bias.detach().to(device, torch.float32),
                    conv.stride,
                    conv.padding,
                    conv.dilation,
                    conv.groups,
                )
            )

    def forward(self, x):
        x = torch.quantize_per_tensor(x.float(), self.steps[0], 0, torch.qint8)
        for weight, step in zip(self.packed, self.steps[1:]):
            x = torch.ops.quantized.conv2d_relu(x, weight, step, 0)
        return x.dequantize().half()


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


def inference_model(checkpoint, device, *, native_int8=False, optimize_fp16=False):
    device = torch.device(device)
    if optimize_fp16 and (
        checkpoint.get("storage") != "fp16"
        or not checkpoint.get("with_prior")
        or checkpoint.get("paired_correction")
    ):
        raise ValueError("The folded decoder requires a hybrid FP16 weight pack")
    if native_int8 and (
        device.type != "cuda"
        or torch.version.hip
        or checkpoint.get("storage") != "int8"
        or not checkpoint.get("activation_steps")
    ):
        raise ValueError("Native INT8 requires a calibrated INT8 pack and NVIDIA CUDA")
    if "precision_version" not in checkpoint:
        return model_from_checkpoint(checkpoint).to(device).eval()
    model = model_from_checkpoint(unpack_checkpoint(checkpoint)).eval()
    if optimize_fp16:
        from .inference_decoder import InferenceSpatialPrior

        model.prior = InferenceSpatialPrior(model.prior)
    if device.type != "cuda":
        return model.to(device)
    if native_int8:
        for path in checkpoint["activation_steps"]:
            layers = model.get_submodule(path)
            model.set_submodule(path, CudaInt8Pair(path, layers, checkpoint, device))
    model.to(device=device, dtype=torch.float16, memory_format=torch.channels_last)
    return MixedPrecisionFrame(model).eval()
