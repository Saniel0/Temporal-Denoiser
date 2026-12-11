"""Time complete GPU-resident recurrent sequences in balanced, back-to-back runs."""

import argparse
import csv
import itertools
from pathlib import Path

import numpy as np
import torch

from temporal_denoiser.runs.fp16_speed02.compare_engines import load_clip
from temporal_denoiser.scripts.tensorrt_stage4 import TensorRTFrame


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engines", nargs="+", type=Path, required=True)
    parser.add_argument(
        "--frames",
        type=Path,
        help="Native THWC pack, defaults to the cached scene 16 clip",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(args.engines) < 2 or len({p.stem for p in args.engines}) != len(
        args.engines
    ):
        parser.error("Supply at least two engines with distinct names")
    frames = load_clip(args.frames).cuda().split(1)
    models = [TensorRTFrame(path) for path in args.engines]
    names = [path.stem for path in args.engines]
    # Rotate through all starting positions and their reversals.
    order = tuple(range(len(models)))
    orders = []
    for i in range(len(order)):
        rotation = order[i:] + order[:i]
        orders.extend((rotation, rotation[::-1]))
    with args.output.open("x", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["pass", "position", "engine", "frame", "gpu_ms"])
        for repeat, order in enumerate([orders[0], *orders], start=-1):
            for position, i in enumerate(order):
                model = models[i]
                state = model.initial_state(frames[0])
                events = [
                    torch.cuda.Event(enable_timing=True) for _ in range(len(frames) + 1)
                ]
                events[0].record()
                for frame, end in zip(frames, events[1:], strict=True):
                    rgb, state = model(frame, state)
                    end.record()
                events[-1].synchronize()
                if not (rgb.isfinite().all() and state.isfinite().all()):
                    raise FloatingPointError(names[i])
                if repeat >= 0:
                    for t, (a, b) in enumerate(itertools.pairwise(events)):
                        writer.writerow(
                            [repeat, position, names[i], t, a.elapsed_time(b)]
                        )
            handle.flush()
    rows = np.genfromtxt(
        args.output, delimiter=",", names=True, dtype=None, encoding="utf-8"
    )
    for name in names:
        ms = rows["gpu_ms"][rows["engine"] == name]
        print(name, len(ms), np.median(ms), np.percentile(ms, 95), flush=True)


if __name__ == "__main__":
    main()
