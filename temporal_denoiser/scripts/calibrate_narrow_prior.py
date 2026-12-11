"""Fit half-width spatial blocks to activations from training clips at spatial stride two."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from temporal_denoiser.model.fast_temporal import FastTemporalFilter
from temporal_denoiser.model.temporal_filter import model_from_checkpoint
from temporal_denoiser.scripts.prepare_paired_clips import ROOT, SPLIT
from temporal_denoiser.scripts.train_fast_temporal import TEACHER_SHA, pack
from temporal_denoiser.scripts.train_paired_temporal import load_pair


def choose_channels(gram, weight, count=None):
    # Pivot on residual variance, weighted by the strength of the outgoing convolution.
    count = len(gram) // 2 if count is None else count
    importance = weight.square().sum((0, 2, 3)).cpu().numpy()
    residual = np.diag(gram).copy()
    basis = np.zeros((len(gram), count))
    chosen = []
    for i in range(count):
        importance_score = importance * np.maximum(residual, 0)
        importance_score[chosen] = -1
        index = int(importance_score.argmax())
        chosen.append(index)
        column = gram[:, index] - basis[:, :i] @ basis[index, :i]
        direction = column / max(float(residual[index]), 1e-16) ** 0.5
        basis[:, i] = direction
        residual -= direction**2
    selected_gram = gram[np.ix_(chosen, chosen)]
    ridge = max(float(selected_gram.diagonal().mean()) * 1e-5, 1e-12)
    projection = np.linalg.solve(selected_gram + np.eye(count) * ridge, gram[chosen])
    projection[:, chosen] = np.eye(count)
    return chosen, torch.from_numpy(projection).float()


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    state = torch.load(args.weights, map_location="cpu", weights_only=True)
    if state.get("teacher_sha256") != TEACHER_SHA or not state.get("local_detail"):
        raise ValueError("Expected a calibrated detail head from the FP16 teacher")
    state["spatial_stride"] = 2
    full = model_from_checkpoint(state).cuda().eval()
    narrow = FastTemporalFilter(2, True, True)
    adjusted = dict(state["model"])
    blocks = {
        f"{name}.{i}": block
        for name, stages in (
            ("encoder", full.prior.encoder),
            ("decoder", full.prior.decoder),
        )
        for i, block in enumerate(stages)
    }
    grams = {}
    hooks = []
    for key, block in blocks.items():

        def collect(_module, _inputs, act, key=key):
            with torch.autocast("cuda", enabled=False):
                samples = act.permute(0, 2, 3, 1).reshape(-1, act.shape[1])
                samples = samples[:: max(1, len(samples) // 1024)].float()
                matrix = samples.T @ samples
                if key in grams:
                    grams[key].add_(matrix)
                else:
                    grams[key] = matrix

        hooks.append(block[1].register_forward_hook(collect))
    names = json.loads(SPLIT.read_text())["train"]
    order = np.random.default_rng(31192).permutation(names)[:66]
    for i, name in enumerate(order):
        frames, _ = load_pair(ROOT / "train" / f"{name}_{i % 2}.npz", (1, 4)[i % 2])
        history = full.initial_state(frames[:, 0])
        with torch.autocast("cuda", dtype=torch.float16):
            for frame in frames[:, :6].unbind(1):
                _, history = full(frame, history)
    for hook in hooks:
        hook.remove()
    for k, block in blocks.items():
        first, second = block[0], block[2]
        channels, projection = choose_channels(
            grams[k].double().cpu().numpy(), second.weight
        )
        prefix = f"prior.{k}."
        adjusted[prefix + "0.weight"] = first.weight[channels].cpu()
        adjusted[prefix + "0.bias"] = first.bias[channels].cpu()
        adjusted[prefix + "2.weight"] = torch.einsum(
            "ocij,kc->okij", second.weight.cpu(), projection
        )
    narrow.load_state_dict(adjusted)
    output = dict(
        pack(narrow, 0),
        calibration_source_sha256=hashlib.sha256(args.weights.read_bytes()).hexdigest(),
        calibration_training_ids=[str(name) for name in order],
    )
    with args.output.open("xb") as file:
        torch.save(output, file)
    print("Calibrated 9 blocks on", len(order), "training sequences", flush=True)


if __name__ == "__main__":
    main()
