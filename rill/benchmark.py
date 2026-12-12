"""Measure resident render passes through output + the recurrent state at 1080p."""

import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from rill.model import Rill, load
from temporal_denoiser.runs.hybrid2ms01.benchmark import RendererLayout, native_frames
from temporal_denoiser.runs.hybrid2ms01.native_runtime import TensorRTDenoiser
from temporal_denoiser.runs.latency2ms_scout01.latency_probe import compile_engine


def timed(fn, seq, empty, repeat, wall):
    times = []
    torch.cuda.synchronize()
    for i in range(repeat + 3):
        state = empty
        for frame in seq:
            if wall:
                t = time.perf_counter_ns()
            else:
                start, end = torch.cuda.Event(True), torch.cuda.Event(True)
                start.record()
            _, state = fn(*frame, state)
            if wall:
                torch.cuda.synchronize()
                ms = (time.perf_counter_ns() - t) / 1e6
            else:
                end.record()
                end.synchronize()
                ms = start.elapsed_time(end)
            if i >= 3:
                times.append(ms)
    return {
        "n": len(times),
        "p50": float(np.median(times)),
        "p95": float(np.percentile(times, 95)),
        "maximum": max(times),
    }


@torch.inference_mode()
def run(args):
    torch.manual_seed(321)
    clips = {p.stem: native_frames(p, 1) for p in args.clips}
    sample = next(iter(clips.values()))[0]
    assert sample[0].shape == (1, 3, 1080, 1920)
    for name in args.models:
        if name.isdigit():
            net = Rill(int(name)).eval().cuda().half()
        else:
            net = load(name, "cuda", half=True)
        blank = net.empty_state(sample[0])
        inputs = [x.permute(0, 2, 3, 1) for x in sample]
        path = args.out / (Path(name).stem + ".plan")
        if net.config.get("rim"):
            # Avoid a mixed-type pointwise fusion in TRT 10.16. Keep the
            # optional two-row readout in FP32, matching the lighting update.
            net.rim.float()
        if not args.eager_only:
            _, handles = compile_engine(RendererLayout(net).eval(), (*inputs, blank))
            # Keep the last validated plan available until every clip passes.
            engine = bytes(handles[2].serialize())
            with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                candidate = Path(tmp) / path.name
                candidate.write_bytes(engine)
                compiled = TensorRTDenoiser(candidate)
        result = {
            "gpu": torch.cuda.get_device_name(),
            "torch": str(torch.__version__),
            "config": net.config,
            "parameters": sum(p.numel() for p in net.parameters()),
            "repeats": args.repeat,
            "model": name,
            "clips": {},
        }
        for clip, frames in clips.items():
            if args.eager_only:
                state = blank
                for frame in frames:
                    y, state = net(*frame, state)
                    if not (y.isfinite().all() and state.isfinite().all()):
                        raise FloatingPointError(clip)
                result["clips"][clip] = {
                    "eager": timed(net, frames, blank, args.repeat, False)
                }
                continue
            a = b = blank
            errors = []
            for frame in frames:
                y, a = net(*frame, a)
                z, b = compiled(*frame, b)
                for t in (a, b, y, z):
                    assert t.isfinite().all()
                errors.append((y.log1p() - z.log1p()).abs().mean().item())
            row = {
                "max_frame_mean_log_diff": max(errors),
                "eager": timed(net, frames, blank, args.repeat, False),
                "trt": timed(compiled, frames, blank, args.repeat, False),
                "trt_sync": timed(compiled, frames, blank, args.repeat, True),
            }
            result["clips"][clip] = row
            if row["max_frame_mean_log_diff"] > 0.002:
                raise ValueError(
                    f"Excessive deployment error in {clip}: {max(errors):.6g}"
                )
            print(name, clip, row, flush=True)
        if not args.eager_only:
            with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                candidate = Path(tmp) / path.name
                candidate.write_bytes(engine)
                candidate.replace(path)
        path.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "models", nargs="+", help="checkpoint files or strides for timing probes"
    )
    p.add_argument("--clips", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--repeat", type=int, default=30)
    p.add_argument(
        "--eager-only",
        action="store_true",
        help="Measure PyTorch only if the optional engine cannot be deployed",
    )
    run(p.parse_args())
