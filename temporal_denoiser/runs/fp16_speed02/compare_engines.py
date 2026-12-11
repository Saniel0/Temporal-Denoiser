"""Compare two fixed 1080p engines on a GPU-resident frame sequence with independent history."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from temporal_denoiser.runs.fp16_speed01.native_probe import CLIP, KEYS, frame_tensor
from temporal_denoiser.scripts.tensorrt_stage4 import TensorRTFrame


def load_clip(frame_pack):
    if frame_pack:
        data = np.load(frame_pack, mmap_mode="c", allow_pickle=False)
        if data.ndim != 4 or data.shape[1:] != (1080, 1920, 13):
            raise ValueError(f"Unexpected native frame pack: {data.shape}")
        return torch.from_numpy(data).permute(0, 3, 1, 2)
    with np.load(CLIP, allow_pickle=False) as archive:
        return frame_tensor({key: archive[key] for key in KEYS})


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames", type=Path, help="Optional native THWC render pack")
    parser.add_argument("--passes", type=int, default=8)
    args = parser.parse_args()
    if args.passes < 2 or args.passes % 2:
        parser.error("--passes must be a positive even number of at least two")
    frames = load_clip(args.frames)
    models = [TensorRTFrame(path) for path in (args.control, args.candidate)]
    first = frames[:1].cuda()
    with args.output.open("x", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "pass",
                "frame",
                "control_ms",
                "candidate_ms",
                "log_rgb_mae",
                "log_change_mae",
            ]
        )
        for repeat in range(-1, args.passes):
            states = [model.initial_state(first) for model in models]
            previous = None
            for index, src in enumerate(frames.split(1)):
                # Preserve the renderer's channels-last input and include each runner's packing cost.
                frame = src.cuda()
                values, times = [None, None], [None, None]
                for i in (0, 1) if (repeat + index) % 2 == 0 else (1, 0):
                    start, end = [
                        torch.cuda.Event(enable_timing=True) for _ in range(2)
                    ]
                    start.record()
                    values[i], states[i] = models[i](frame, states[i])
                    end.record()
                    end.synchronize()
                    times[i] = start.elapsed_time(end)
                if repeat < 0:
                    continue
                if repeat == 0:
                    delta = values[1].log1p() - values[0].log1p()
                    if not (
                        delta.isfinite().all()
                        and all(h.isfinite().all() for h in states)
                    ):
                        raise FloatingPointError(
                            f"Non-finite model output or history at frame {index}"
                        )
                    error = delta.abs().mean().item()
                    change = (
                        ""
                        if previous is None
                        else (delta - previous).abs().mean().item()
                    )
                    previous = delta
                else:
                    error, change = "", ""
                writer.writerow([repeat, index, *times, error, change])
            handle.flush()
    rows = np.genfromtxt(args.output, delimiter=",", names=True)
    for key in ("control_ms", "candidate_ms"):
        print(
            key,
            "median",
            np.median(rows[key]),
            "p95",
            np.percentile(rows[key], 95),
            flush=True,
        )
    print("mean log-RGB difference", np.nanmean(rows["log_rgb_mae"]))
    print("mean temporal-change difference", np.nanmean(rows["log_change_mae"]))


if __name__ == "__main__":
    main()
