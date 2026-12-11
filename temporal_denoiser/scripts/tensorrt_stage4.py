"""Optional NVIDIA runtime for the portable recurrent ONNX export. Run from the repo root."""

import argparse
from pathlib import Path

import tensorrt as trt
import torch


def build(onnx, output, workspace_gib, fixed_size, tune, layer_info=None):
    log = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(log)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    )
    parser = trt.OnnxParser(network, log)
    if not parser.parse_from_file(str(onnx)):
        raise ValueError(
            "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        )
    config = builder.create_builder_config()
    if layer_info:
        if layer_info.exists():
            raise FileExistsError(layer_info)
        config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gib << 30)
    if tune:
        config.builder_optimization_level = 5
        config.tiling_optimization_level = trt.TilingOptimizationLevel.FULL
    for i in range(network.num_inputs):
        tensor = network.get_input(i)
        tensor.shape = (1, tensor.shape[1], *fixed_size)
    engine = builder.build_serialized_network(network, config)
    if engine is None:
        raise RuntimeError("TensorRT engine build failed")
    with output.open("xb") as file:
        file.write(engine)
    if layer_info:
        runtime = trt.Runtime(log)
        compiled = runtime.deserialize_cuda_engine(engine)
        inspector = compiled.create_engine_inspector()
        layer_info.write_text(
            inspector.get_engine_information(trt.LayerInformationFormat.JSON)
        )


class TensorRTFrame:
    """Single-stream, batch-one execution on GPU-resident FP32 tensors."""

    def __init__(self, path):
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.log = trt.Logger(trt.Logger.ERROR)
        self.runtime = trt.Runtime(self.log)
        self.engine = self.runtime.deserialize_cuda_engine(Path(path).read_bytes())
        if self.engine is None:
            raise ValueError(f"Cannot load {path} on this GPU/runtime")
        for name in ("frame", "history", "rgb", "next_history"):
            if (
                self.engine.get_tensor_dtype(name) != trt.float32
                or self.engine.get_tensor_format(name) != trt.TensorFormat.LINEAR
            ):
                raise ValueError(f"Expected contiguous FP32 tensor {name}")
        self.context = self.engine.create_execution_context()
        self.shape = tuple(self.engine.get_tensor_shape("frame"))

    @staticmethod
    def initial_state(frame):
        return torch.zeros_like(frame[:, :11], memory_format=torch.contiguous_format)

    def __call__(self, frame, history):
        batch, channels, h, w = frame.shape
        if (
            batch != 1
            or channels != 13
            or tuple(frame.shape) != self.shape
            or history.shape != (1, 11, h, w)
            or frame.dtype != torch.float32
            or history.dtype != torch.float32
            or frame.device != self.device
            or frame.device != history.device
        ):
            raise ValueError(
                f"Expected a CUDA FP32 frame of shape {self.shape} and matching history"
            )
        frame, history = frame.contiguous(), history.contiguous()
        rgb = frame.new_empty((1, 3, h, w))
        next_history = torch.empty_like(history)
        for name, value in (
            ("frame", frame),
            ("history", history),
            ("rgb", rgb),
            ("next_history", next_history),
        ):
            if not self.context.set_tensor_address(name, value.data_ptr()):
                raise RuntimeError(f"Unable to bind {name}")
        if not self.context.execute_async_v3(
            torch.cuda.current_stream(frame.device).cuda_stream
        ):
            raise RuntimeError("TensorRT frame execution failed")
        return rgb, next_history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workspace-gib", type=int, default=3)
    parser.add_argument(
        "--layer-info", type=Path, help="Record compiled tactics and tensor formats"
    )
    parser.add_argument(
        "--fixed-size",
        nargs=2,
        type=int,
        default=(1080, 1920),
        metavar=("HEIGHT", "WIDTH"),
    )
    parser.add_argument(
        "--tune",
        action="store_true",
        help="Search all tactics and cache tiling options",
    )
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    build(
        args.onnx,
        args.output,
        args.workspace_gib,
        args.fixed_size,
        args.tune,
        args.layer_info,
    )
