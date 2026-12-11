"""Verify the deployed detail checkpoint with recurrent HDR, reset and shape changes."""

import argparse
import csv
from pathlib import Path

import torch

from temporal_denoiser.inference import Stage4Denoiser


@torch.inference_mode()
def native_parity(weights, engine, output):
    from temporal_denoiser.runs.fp16_speed01.native_probe import model_row
    from temporal_denoiser.runs.fp16_speed02.compare_engines import load_clip
    from temporal_denoiser.scripts.tensorrt_stage4 import TensorRTFrame

    frames = load_clip(None)
    eager = Stage4Denoiser(weights, "cuda").model
    log, eager_row = model_row("pytorch", eager, frames, None)
    _, engine_row = model_row("tensorrt", TensorRTFrame(engine), frames, log)
    with output.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=eager_row)
        writer.writeheader()
        writer.writerows((eager_row, engine_row))
    print(eager_row, engine_row)


@torch.inference_mode()
def verify(weights, device):
    cpu = Stage4Denoiser(weights, "cpu").model
    backend = Stage4Denoiser(weights, device).model
    torch.manual_seed(3471)
    torch.set_num_threads(2)
    for batch, h, w in [(1, 64, 80), (2, 57, 91), (1, 1, 3)]:
        state = scaled = reference = None
        max_rgb = max_state = 0.0
        for t in range(8):
            x = torch.rand(batch, 13, h, w)
            x[:, :3] *= 2
            x[:, 11:] = x[:, 11:] * 4 - 2
            if t == 2:
                x[:, :3, h // 2, w // 2] = 1000
            if t in (3, 5):
                x[:, :3] = 0
            frame = x.to(device)
            brighter = frame.clone()
            brighter[:, :3] *= 8
            if t in (0, 5):
                reference = cpu.initial_state(x)
                state = backend.initial_state(frame)
                scaled = backend.initial_state(brighter)
            y_ref, reference = cpu(x, reference)
            y, state = backend(frame, state)
            y_scale, scaled = backend(brighter, scaled)
            if not (y.isfinite().all() and state.isfinite().all() and (y >= 0).all()):
                raise FloatingPointError((t, h, w))
            if t == 5:
                assert torch.count_nonzero(y) == 0
            torch.testing.assert_close(y_scale, y * 8, atol=0.005, rtol=0.01)
            # CUDA deploys rounded FP16 convolutions. CPU and MPS compute them in FP32.
            rtol, atol = (0.03, 0.006) if device == "cuda" else (0.002, 0.00006)
            torch.testing.assert_close(y.cpu(), y_ref, rtol=rtol, atol=atol)
            torch.testing.assert_close(state.cpu(), reference, rtol=rtol, atol=atol)
            max_rgb = max(max_rgb, (y.cpu() - y_ref).abs().max().item())
            max_state = max(max_state, (state.cpu() - reference).abs().max().item())
        print(device, (batch, h, w), "max RGB/state error", max_rgb, max_state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--engine",
        type=Path,
        help="Also compare a fixed 1080p TensorRT engine on the native clip",
    )
    parser.add_argument("--output", type=Path, help="New CSV for the native comparison")
    args = parser.parse_args()
    if args.engine and (args.device != "cuda" or args.output is None):
        parser.error("--engine requires --device cuda and --output")
    verify(args.weights, args.device)
    if args.engine:
        native_parity(args.weights, args.engine, args.output)
