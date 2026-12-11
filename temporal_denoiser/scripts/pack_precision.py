"""Convert release weights and calibrate the optional INT8 spatial convolutions."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from temporal_denoiser.model.precision import FORMATS, pack_checkpoint
from temporal_denoiser.model.temporal_filter import model_from_checkpoint
from temporal_denoiser.scripts.prepare_paired_clips import ROOT, SPLIT
from temporal_denoiser.scripts.train_paired_temporal import load_pair


@torch.inference_mode()
def calibrate(source):
    model = model_from_checkpoint(source).cuda().eval()
    # Measure the input and both post-ReLU outputs of each spatial convolution pair.
    peaks = {}
    handles = []
    for group in ("encoder", "decoder"):
        for i, block in enumerate(getattr(model.prior, group)):
            path = f"prior.{group}.{i}"
            series = [[], [], []]
            peaks[path] = series

            def observe_input(_module, inputs, dest=series[0]):
                dest.append(inputs[0].detach().abs().amax())

            handles.append(block.register_forward_pre_hook(observe_input))
            for layer, dest in zip((block[1], block[3]), series[1:]):

                def observe_relu(_module, _inputs, output, dest=dest):
                    dest.append(output.detach().amax())

                handles.append(layer.register_forward_hook(observe_relu))

    selected = {}
    for name in sorted(json.loads(SPLIT.read_text())["train"]):
        meta = Path("data/train_rtx3090") / f"{name}.json"
        selected.setdefault(json.loads(meta.read_text())["archetype"], name)
    if not selected:
        raise ValueError("No training clips for calibration")
    for name in selected.values():
        for spp in (1, 4):
            frames, _ = load_pair(ROOT / "train" / f"{name}_0.npz", spp)
            state = model.initial_state(frames[:1, 0])
            for frame in frames[:1, :8].unbind(1):
                _, state = model(frame, state)
    for handle in handles:
        handle.remove()
    steps = {
        name: [max(torch.stack(v).max().item() / 127, 1e-10) for v in group]
        for name, group in peaks.items()
    }
    if not np.isfinite(list(steps.values())).all():
        raise FloatingPointError("Non-finite activation ranges")
    return steps, selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights", type=Path, default=Path("results/weights/temporal_finetuned.ckpt")
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New experiment directory"
    )
    parser.add_argument("--calibrate-int8", action="store_true")
    args = parser.parse_args()
    source = torch.load(args.weights, weights_only=True, map_location="cpu")
    digest = hashlib.sha256(args.weights.read_bytes()).hexdigest()
    args.output.mkdir(parents=True, exist_ok=False)
    for storage in FORMATS:
        checkpoint = pack_checkpoint(source, storage, digest)
        if storage == "int8" and args.calibrate_int8:
            checkpoint["activation_steps"], checkpoint["calibration_clips"] = calibrate(
                source
            )
        path = args.output / f"{storage}.pt"
        with path.open("xb") as file:
            torch.save(checkpoint, file)
        print(f"{storage} {path.stat().st_size:,} bytes", flush=True)


if __name__ == "__main__":
    main()
