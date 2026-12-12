"""Profile the saved TensorRT engine by layer on resident native frames."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from temporal_denoiser.runs.hybrid2ms01.benchmark import native_frames
from temporal_denoiser.runs.hybrid2ms01.native_runtime import TensorRTDenoiser


@torch.inference_mode()
def measure(plan, clip, out):
    import tensorrt as trt

    class Events(trt.IProfiler):
        def __init__(self):
            super().__init__()
            self.data = defaultdict(list)

        def report_layer_time(self, name, ms):
            self.data[name].append(ms)

    model = TensorRTDenoiser(plan)
    seq = native_frames(clip, 1)
    events = Events()
    model.context.profiler = events
    for _ in range(4):
        state = model.empty_state(seq[0][0])
        for frame in seq:
            _, state = model(*frame, state)
        torch.cuda.synchronize()
    order = sorted(
        ((float(np.median(v[len(seq) :])), k) for k, v in events.data.items()),
        reverse=True,
    )
    total = sum(x[0] for x in order)
    with out.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["order_by_time", "median_ms", "fraction", "layer"])
        for idx, (ms, name) in enumerate(order):
            writer.writerow([idx + 1, ms, ms / total, name])
    for ms, name in order[:16]:
        print(round(100 * ms / total, 1), round(ms, 4), name[:125])
    print("Sum of medians", total)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan", type=Path)
    p.add_argument("clip", type=Path)
    p.add_argument("out", type=Path)
    measure(**vars(p.parse_args()))
