"""Fit a causal low-frequency RGB correction and select it against the frozen student."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from temporal_denoiser.model.illumination import IlluminationCorrection
from temporal_denoiser.model.precision import inference_model
from temporal_denoiser.model.temporal_filter import frame_scale
from temporal_denoiser.scripts.prepare_paired_clips import ROOT, SPLIT
from temporal_denoiser.scripts.train_fast_detail import EXTRA, validate
from temporal_denoiser.scripts.train_full_temporal import NAMES
from temporal_denoiser.scripts.train_paired_temporal import load_pair
from temporal_denoiser.scripts.train_stage4 import atomic_save


@torch.no_grad()
def examples(base, split, seed):
    rng = np.random.default_rng(seed)
    cache = []
    low = IlluminationCorrection.pool
    for i, name in enumerate(rng.permutation(split["train"])):
        frames, ref = load_pair(
            ROOT / "train" / f"{name}_{i % 2}.npz",
            int(rng.choice([1, 1, 2, 3, 4, 4])),
            rng,
        )
        unit = frame_scale(ref[:1])
        target = F.avg_pool2d(ref / unit, 4)
        features, colors = [], []
        state = base.initial_state(frames[:, 0])
        for frame in frames.unbind(1):
            out, state = base(frame, state)
            features.append(
                IlluminationCorrection.features(
                    low(frame[:, :3]), low(state[:, :3]), low(out), low(frame[:, 3:6])
                )
            )
            colors.append(F.avg_pool2d(out / unit, 4))
        cache.append((torch.stack(features, 1), torch.stack(colors, 1), target))
    return cache


def train(source, steps):
    seed = 251127
    run = source.parent
    record = run / "illumination_validation.jsonl"
    saved = run / "illumination.pt"
    if record.exists() or saved.exists():
        raise FileExistsError("Use a fresh correction experiment directory")
    config = json.loads((run / "config.json").read_text())
    if config["split_sha256"] != hashlib.sha256(SPLIT.read_bytes()).hexdigest():
        raise ValueError("Unexpected validation split")
    split = json.loads(SPLIT.read_text())
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    pack = torch.load(source, map_location="cpu", weights_only=True)
    base = inference_model(pack, "cuda")
    names = (*NAMES, *EXTRA)
    reference = torch.tensor(config["fast02_validation_1_4"])

    def score(values):
        ratio = values / reference.clamp_min(1e-10)
        return sum(
            w * float(ratio[:, names.index(k)].mean())
            for k, w in config["score_weights"].items()
        )

    raw = validate(base, split)
    best = score(raw)
    with record.open("x") as stream:
        stream.write(
            json.dumps(
                {
                    "step": 0,
                    "score": best,
                    "values": raw.tolist(),
                    "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                    "seed": seed,
                }
            )
            + "\n"
        )
    cache = examples(base, split, seed)
    head = IlluminationCorrection().cuda()
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.002)
    for step in range(1, steps + 1):
        epoch, i = divmod(step - 1, len(cache))
        if i == 0:
            order = np.random.default_rng([seed, epoch]).permutation(len(cache))
        features, pred, target = cache[order[i]]
        gain = head(features.flatten(0, 1))
        gain = F.interpolate(
            gain, scale_factor=4, mode="bilinear", align_corners=False
        ).unflatten(0, pred.shape[:2])
        error = (pred * gain).log1p() - target.log1p()
        pair = error[0] - error[1]
        loss = (
            1.5 * error.abs().mean()
            + error.diff(dim=1).abs().mean()
            + 0.65 * (error[:, 4:] - error[:, :-4]).abs().mean()
            + 0.9 * pair.abs().mean()
            + 1.8 * pair.diff(dim=0).abs().mean()
            + 0.1 * gain.log().diff(dim=1).abs().mean()
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1, error_if_nonfinite=True)
        optimizer.param_groups[0]["lr"] = 0.002 * (
            0.15 + 0.85 * (1 + math.cos(math.pi * step / steps)) / 2
        )
        optimizer.step()
        if step in (264, 792, steps):
            candidate = dict(
                pack,
                illumination={
                    k: v.detach().half().cpu() for k, v in head.state_dict().items()
                },
            )
            v = validate(inference_model(candidate, "cuda"), split)
            s = score(v)
            # Preserve the two primary artifact measures at each sample budget.
            guard = [names.index("contrast_edge"), names.index("flash_tail")]
            eligible = bool((v[:, guard] <= raw[:, guard] * 1.01).all())
            if eligible and s < best:
                atomic_save(candidate, saved)
                best = s
            with record.open("a") as stream:
                stream.write(
                    json.dumps(
                        {
                            "step": step,
                            "score": s,
                            "eligible": eligible,
                            "values": v.tolist(),
                        }
                    )
                    + "\n"
                )
            print(source, step, s, eligible, "best", best, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1584)
    args = parser.parse_args()
    train(args.weights, args.steps)
