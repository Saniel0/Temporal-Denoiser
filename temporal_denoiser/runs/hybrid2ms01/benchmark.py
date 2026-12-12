"""Time six GPU passes through next RGB and state, including layout conversions."""

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch

from temporal_denoiser.runs.hybrid2ms01.model import load_model, make_model
from temporal_denoiser.runs.latency2ms_scout01.latency_probe import (
    NAMES,
    compile_engine,
)


def native_frames(clip, spp=None):
    with np.load(clip) as f:
        inputs = []
        for field in NAMES[:-1]:
            if field == "color" and spp is not None:
                array = f["samples_4spp"][:, :spp].mean(1, dtype="f4")
            else:
                array = f[field]
            x = torch.from_numpy(array).cuda().float()
            if x.ndim == 3:
                x = x.unsqueeze(-1)
            inputs.append(x.permute(0, 3, 1, 2))
    return list(zip(*(x.split(1) for x in inputs)))


class RendererLayout(torch.nn.Module):
    """Expose the renderer's interleaved image layout to TensorRT during optimization."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, color, albedo, normal, depth, roughness, flow, history):
        fields = (color, albedo, normal, depth, roughness, flow)
        return self.model(*(x.permute(0, 3, 1, 2) for x in fields), history)


@torch.inference_mode()
def main(args):
    sequences = {}
    if args.lightwell_rays:
        for spp in (1, 4):
            sequences[f"lightwell-{spp}"] = native_frames(args.lightwell_rays, spp)
    else:
        sequences["lightwell-4"] = native_frames(args.clip)
    if args.extra:
        for spp in (1, 4):
            sequences[f"gallery-{spp}"] = native_frames(args.extra, spp)
    seq = sequences["lightwell-4"]
    cases = {}
    objects = []
    parity = {}
    for arg in args.models:
        if Path(arg).is_file():
            m = load_model(arg, half=True)
        else:
            m = make_model(arg).cuda().half().eval()
        blank = m.empty_state(seq[0][0])
        if args.native_layout:
            if not args.save_engine:
                raise ValueError(
                    "Supply --save-engine to verify the interleaved runtime"
                )
            fields = tuple(x.permute(0, 2, 3, 1) for x in seq[0])
            fn, keep = compile_engine(RendererLayout(m).eval(), (*fields, blank))
        else:
            fn, keep = compile_engine(m, (*seq[0], blank))
        objects.append(keep)
        if args.save_engine:
            from temporal_denoiser.runs.hybrid2ms01.native_runtime import (
                TensorRTDenoiser,
            )

            if len(args.models) != 1:
                raise ValueError("Supply one checkpoint per saved engine")
            Path(args.save_engine).write_bytes(bytes(keep[2].serialize()))
            fn = TensorRTDenoiser(args.save_engine)
        diffs = []
        for clip_frames in sequences.values():
            a = b = blank
            for frame in clip_frames:
                native, a = m(*frame, a)
                compiled, b = fn(*frame, b)
                assert torch.isfinite(compiled).all() and torch.isfinite(b).all()
                diffs.append((native.log1p() - compiled.log1p()).abs().mean().item())
        parity[arg] = max(diffs)
        cases[arg + ":eager"] = (m, blank)
        cases[arg + ":trt"] = (fn, blank)
        if args.pytorch_compile:
            optimized = torch.compile(m, fullgraph=True, dynamic=False)
            eager_state = opt_state = blank
            errors = []
            for frame in seq:
                ref, eager_state = m(*frame, eager_state)
                candidate, opt_state = optimized(*frame, opt_state)
                assert (
                    torch.isfinite(candidate).all() and torch.isfinite(opt_state).all()
                )
                errors.append((ref.log1p() - candidate.log1p()).abs().mean().item())
            parity[arg + ":torch.compile"] = max(errors)
            cases[arg + ":torch.compile"] = (optimized, blank)
        print("compiled", arg, "mean log-RGB max difference", max(diffs), flush=True)
    results = {}
    latencies = {}
    for clip, seq in sequences.items():
        times = {key: [] for key in cases}
        for sweep in range(args.repeats + 2):
            keys = list(cases)
            keys = keys[sweep % len(keys) :] + keys[: sweep % len(keys)]
            if sweep % 2:
                keys.reverse()
            for name in keys:
                fn, state = cases[name]
                events = [
                    torch.cuda.Event(enable_timing=True) for _ in range(len(seq) + 1)
                ]
                events[0].record()
                for index, frame in enumerate(seq):
                    _, state = fn(*frame, state)
                    events[index + 1].record()
                events[-1].synchronize()
                if sweep >= 2:
                    times[name].extend(
                        a.elapsed_time(b) for a, b in itertools.pairwise(events)
                    )
        for key, row in times.items():
            print(
                clip,
                key,
                "p50/p95/max",
                np.round(np.percentile(row, [50, 95, 100]), 3),
                flush=True,
            )
        results[clip] = times
        if args.synchronized:
            wall = {}
            for name, (fn, blank) in cases.items():
                if not name.endswith(":trt"):
                    continue
                times_ms = []
                torch.cuda.synchronize()
                for sweep in range(args.repeats + 2):
                    state = blank
                    for frame in seq:
                        start = time.perf_counter_ns()
                        _, state = fn(*frame, state)
                        torch.cuda.synchronize()
                        elapsed_ms = (time.perf_counter_ns() - start) / 1e6
                        if sweep >= 2:
                            times_ms.append(elapsed_ms)
                wall[name] = times_ms
                print(
                    clip,
                    name,
                    "synchronized wall p50/p95/max",
                    np.round(np.percentile(times_ms, [50, 95, 100]), 3),
                    flush=True,
                )
            latencies[clip] = wall
    Path(args.out).write_text(
        json.dumps(
            {
                "timings_by_clip": results,
                "synchronized_wall_by_clip": latencies,
                "parity": parity,
            }
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="+")
    p.add_argument("--out", required=True)
    p.add_argument(
        "--clip", default="results/cache/fp16_speed01/native_chromatic_lightwell.npz"
    )
    p.add_argument(
        "--extra", help="Native Mirror Gallery clip produced by native_clip.py"
    )
    p.add_argument("--pytorch-compile", action="store_true")
    p.add_argument(
        "--native-layout",
        action="store_true",
        help="Compile with interleaved renderer input bindings",
    )
    p.add_argument(
        "--lightwell-rays", help="Native lightwell clip with four independent rays"
    )
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument(
        "--synchronized",
        action="store_true",
        help="Also time host dispatch through GPU completion for each TensorRT frame",
    )
    p.add_argument(
        "--save-engine", help="Save and time the reloaded fixed-size TensorRT engine"
    )
    main(p.parse_args())
