"""Optional RTX deployment of the fixed-size six-pass ONNX graph."""

from pathlib import Path

import torch

from temporal_denoiser.runs.latency2ms_scout01.latency_probe import NAMES


class TensorRTDenoiser:
    """One execution context per streaming caller. Supply six CUDA FP32 passes and history."""

    def __init__(self, path):
        import tensorrt as trt

        self.device = torch.device("cuda", torch.cuda.current_device())
        self.logger = trt.Logger(trt.Logger.ERROR)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(Path(path).read_bytes())
        if self.engine is None:
            raise ValueError(f"Unable to load native engine on {self.device}")
        self.context = self.engine.create_execution_context()
        self.shapes = {
            k: tuple(self.engine.get_tensor_shape(k))
            for k in (*NAMES, "rgb", "next_history")
        }
        self.interleaved = self.shapes["color"][-1] == 3
        for name, shape in self.shapes.items():
            if (
                -1 in shape
                or self.engine.get_tensor_dtype(name) != trt.float32
                or self.engine.get_tensor_format(name) != trt.TensorFormat.LINEAR
            ):
                raise ValueError(f"Expected fixed-size FP32 binding for {name}")

    def empty_state(self, color):
        return color.new_zeros(self.shapes["history"])

    def __call__(self, color, albedo, normal, depth, roughness, flow, history):
        images = (color, albedo, normal, depth, roughness, flow)
        if self.interleaved:
            images = tuple(x.permute(0, 2, 3, 1) for x in images)
        args = (*images, history)
        for k, x in zip(NAMES, args, strict=True):
            if (
                x.shape != self.shapes[k]
                or x.device != self.device
                or x.dtype != torch.float32
            ):
                raise ValueError(
                    f"{k} requires CUDA FP32 {self.shapes[k]} on {self.device}"
                )
        inputs = [x.contiguous() for x in args]
        rgb = color.new_empty(self.shapes["rgb"])
        state = color.new_empty(self.shapes["next_history"])
        for name, x in zip(
            (*NAMES, "rgb", "next_history"), (*inputs, rgb, state), strict=True
        ):
            if not self.context.set_tensor_address(name, x.data_ptr()):
                raise RuntimeError(f"Cannot bind {name}")
        if not self.context.execute_async_v3(
            torch.cuda.current_stream(self.device).cuda_stream
        ):
            raise RuntimeError("TensorRT frame execution failed")
        return rgb, state
