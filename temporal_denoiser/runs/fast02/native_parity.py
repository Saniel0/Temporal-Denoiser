"""Measure eager GPU latency and recurrent TensorRT agreement on native scene 16."""

import argparse
import csv
from pathlib import Path

import torch

from temporal_denoiser.inference import Stage4Denoiser
from temporal_denoiser.runs.fp16_speed01.native_probe import model_row
from temporal_denoiser.runs.fp16_speed02.compare_engines import load_clip
from temporal_denoiser.scripts.tensorrt_stage4 import TensorRTFrame


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New CSV path")
    args = parser.parse_args()
    frames = load_clip(None)
    implementations = {
        "pytorch": Stage4Denoiser("temporal_denoiser/runs/fast02/fp16.pt", "cuda").model,
        "tensorrt": TensorRTFrame("results/cache/fast02/fast02.plan"),
    }
    with args.output.open("x", newline="") as stream:
        writer = None
        control = None
        for name, model in implementations.items():
            log, row = model_row(name, model, frames, control)
            row = {"student": "fast02", **row}
            if control is None:
                control = log
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            print(row, flush=True)


if __name__ == "__main__":
    main()
