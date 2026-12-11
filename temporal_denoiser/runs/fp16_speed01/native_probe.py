"""Reproduce the native 1080p runtime comparison from the repository root on the 3090."""

import argparse
import csv
import itertools
from pathlib import Path

import numpy as np
import torch

from temporal_denoiser.inference import Stage4Denoiser

RUN = Path("temporal_denoiser/runs/fp16_speed01")
CACHE = Path("results/cache/fp16_speed01")
CLIP = CACHE / "native_chromatic_lightwell.npz"
WEIGHTS = Path("temporal_denoiser/runs/precision01/fp16.pt")
KEYS = ("color", "albedo", "normal", "depth", "roughness", "motion_vectors")


def render():
    from src.rendering.renderer import SequenceRenderer
    from src.rendering.scenarios import build_scenario

    scene, update, roughness, _ = build_scenario(
        "14_chromatic_lightwell", 1920, 1080, 120
    )
    renderer = SequenceRenderer(scene, 1920, 1080, roughness_overrides=roughness)
    seq = renderer.render_sequence(
        12,
        reference_spp=1,
        base_seed=64042,
        include_8spp=False,
        update_fn=lambda sc, params, t: update(sc, params, t + 48),
    )
    seq["color"] = seq["samples_4spp"].mean(1, dtype="f4")
    with CLIP.open("xb") as output:
        np.savez(output, **{k: seq[k] for k in (*KEYS, "c2w")})


def frame_tensor(seq):
    images = [seq[k][..., None] if seq[k].ndim == 3 else seq[k] for k in KEYS]
    return (
        torch.from_numpy(np.concatenate(images, axis=-1, dtype="f4"))
        .cuda()
        .permute(0, 3, 1, 2)
    )


def model_row(name, model, frames, control):
    times = []
    for iteration in range(5):
        state = model.initial_state(frames[:1])
        events = [torch.cuda.Event(enable_timing=True) for _ in range(len(frames) + 1)]
        preds = []
        events[0].record()
        for frame, tick in zip(frames.split(1), events[1:]):
            pred, state = model(frame, state)
            tick.record()
            preds.append(pred)
        events[-1].synchronize()
        if iteration:
            times.extend(a.elapsed_time(b) for a, b in itertools.pairwise(events))
    log = torch.cat(preds).log1p()
    if not (log.isfinite().all() and state.isfinite().all()):
        raise FloatingPointError(name)
    delta = (log - control).abs() if control is not None else torch.zeros_like(log)
    row = {
        "model": name,
        "frames": len(times),
        "median_ms": np.median(times),
        "p95_ms": np.percentile(times, 95),
        "log_mae_to_fp16": delta.mean().item(),
        "temporal_change_mae_to_fp16": (log - control).diff(dim=0).abs().mean().item()
        if control is not None
        else 0.0,
    }
    return log, row


def optix_row(seq):
    from src.baselines.optix_wrapper import OptiXTemporalDenoiser

    # Time the temporal denoiser's GPU invocation with its previous-frame guides.
    # The archive adapter's CPU packing and PCIe transfers sit outside these events.
    runner = OptiXTemporalDenoiser()
    invoke = runner.lib.optix_bridge_invoke_frame
    pairs = []

    def timed(*args):
        a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        a.record()
        result = invoke(*args)
        b.record()
        pairs.append((a, b))
        return result

    runner.lib.optix_bridge_invoke_frame = timed
    runner.denoise_sequence(seq)
    pairs.clear()
    for _ in range(4):
        runner.denoise_sequence(seq)
    torch.cuda.synchronize()
    times = [a.elapsed_time(b) for a, b in pairs]
    return {
        "model": "OptiX-Temporal",
        "frames": len(times),
        "median_ms": np.median(times),
        "p95_ms": np.percentile(times, 95),
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--output", type=Path, default=RUN / "native1080.csv")
    parser.add_argument(
        "--engines", nargs="*", default=["original-1080", "folded-1080"]
    )
    args = parser.parse_args()
    if args.render:
        CACHE.mkdir(exist_ok=True, parents=True)
        render()
        return
    with np.load(CLIP, allow_pickle=False) as archive:
        seq = {key: archive[key] for key in (*KEYS, "c2w")}
    frames = frame_tensor(seq)
    control = None
    with args.output.open("x", newline="") as output:
        writer = None
        for name in ("fp16", "fp16_optimized", *args.engines):
            if name in ("fp16", "fp16_optimized"):
                model = Stage4Denoiser(
                    WEIGHTS, "cuda", optimize_fp16=name == "fp16_optimized"
                ).model
            else:
                from temporal_denoiser.scripts.tensorrt_stage4 import TensorRTFrame

                model = TensorRTFrame(CACHE / f"{name}.plan")
            log, row = model_row(name, model, frames, control)
            if control is None:
                control = log
            if writer is None:
                writer = csv.DictWriter(output, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            output.flush()
            print(row, flush=True)
            del model
        writer.writerow(optix_row(seq))


if __name__ == "__main__":
    main()
