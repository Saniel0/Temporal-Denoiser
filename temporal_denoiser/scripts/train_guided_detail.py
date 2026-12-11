"""Fit a native residual against frozen fast02 predictions and the DaND teacher."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from temporal_denoiser.inference import Stage4Denoiser
from temporal_denoiser.model.guided_detail import GuidedDetail
from temporal_denoiser.model.precision import inference_model
from temporal_denoiser.model.temporal_filter import frame_scale
from temporal_denoiser.scripts.prepare_paired_clips import ROOT, SPLIT
from temporal_denoiser.scripts.train_fast_detail import (
    EXTRA,
    PARENT,
    PARENT_SHA,
    detail_metrics,
    validate,
)
from temporal_denoiser.scripts.train_fast_temporal import TEACHER, TEACHER_SHA
from temporal_denoiser.scripts.train_full_temporal import (
    NAMES,
    fresh_clip,
    metrics,
    orient,
    predict,
    stream_sequences,
)
from temporal_denoiser.scripts.train_paired_temporal import load_pair
from temporal_denoiser.scripts.train_stage4 import atomic_save


@torch.no_grad()
def anchor_sequence(model, frames):
    history = model.initial_state(frames[:, 0])
    outputs, states = [], []
    for frame in frames.unbind(1):
        rgb, history = model(frame, history)
        outputs.append(rgb)
        states.append(history)
    return torch.stack(outputs, dim=1), torch.stack(states, dim=1)


def train(run, steps):
    for path, digest in [(PARENT, PARENT_SHA), (TEACHER, TEACHER_SHA)]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected checkpoint at {path}")
    seed = 39117
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    split = json.loads(SPLIT.read_text())
    run.mkdir(parents=True, exist_ok=False)
    parent = torch.load(PARENT, map_location="cpu", weights_only=True)
    anchor = Stage4Denoiser(PARENT, "cuda").model
    teacher = Stage4Denoiser(TEACHER, "cuda").model
    head = GuidedDetail()
    rate = 0.001
    head = head.cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW([p for p in head.parameters() if p.requires_grad], lr=rate)
    baseline = validate(anchor, split)
    names = [*NAMES, *EXTRA]
    selection = {
        "log_rgb": 0.18,
        "warp": 0.13,
        "lag4": 0.10,
        "pair_change": 0.14,
        "contrast_edge": 0.18,
        "flash_tail": 0.17,
        "bright_error": 0.10,
    }
    config = {
        "seed": seed,
        "steps": steps,
        "parent_sha256": PARENT_SHA,
        "teacher_sha256": TEACHER_SHA,
        "split_sha256": hashlib.sha256(SPLIT.read_bytes()).hexdigest(),
        "metrics": names,
        "selection": selection,
        "fast02_validation": baseline.tolist(),
    }
    (run / "config.json").write_text(json.dumps(config, indent=2))
    cached = [ROOT / "train" / f"{n}_{j}.npz" for n in split["train"] for j in (0, 1)]
    fresh = stream_sequences(split["train"], seed, 1, max(1, steps // 3))
    cached_index = 0
    weights = torch.tensor(
        [1, 0.5, 0.35, 1, 1, 0.9, 0.9, 0.5, 1, 1.8, 0], device="cuda"
    )
    best = None
    for step in range(1, steps + 1):
        rng = np.random.default_rng([seed, step])
        if step % 3:
            epoch, index = divmod(cached_index, len(cached))
            if index == 0:
                order = np.random.default_rng([seed, epoch]).permutation(len(cached))
            cached_index += 1
            frames, ref = load_pair(
                cached[order[index]], int(rng.choice([1, 1, 2, 4, 4])), rng
            )
        else:
            _, seq = next(fresh)
            frames, ref = fresh_clip(seq, rng, 160, paired_only=True)
        frames, ref = orient(frames, ref, rng)
        unit = frame_scale(ref[:1])
        with torch.no_grad():
            base, states = anchor_sequence(anchor, frames)
            target = (predict(teacher, frames, False) / unit).log1p().mean(0)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = head(
                frames.flatten(0, 1), base.flatten(0, 1), states.flatten(0, 1)
            )
        out = out.unflatten(0, base.shape[:2])
        log = (out / unit).log1p()
        ref_log = (ref / unit).log1p()
        error = log - ref_log
        teacher_error = log - target
        contrast, spikes, bright = detail_metrics(log, ref_log)
        broad = F.avg_pool2d((log - (base / unit).log1p()).flatten(0, 1), 8)
        loss = (
            weights.dot(metrics(out, frames, ref))
            + 1.4 * contrast
            + 0.18 * spikes
            + 0.35 * bright
            + 0.6 * error.diff(n=2, dim=1).abs().mean()
            + 0.55 * teacher_error.abs().mean()
            + 0.35 * teacher_error.diff(dim=1).abs().mean()
            + 0.6 * broad.abs().mean()
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1, error_if_nonfinite=True)
        opt.param_groups[0]["lr"] = (
            rate
            * min(1, step / 20)
            * (0.15 + 0.85 * (1 + math.cos(math.pi * step / steps)) / 2)
        )
        opt.step()
        if step == 1 or step % 100 == 0:
            print("update", step, float(loss.detach()), flush=True)
        if step in (96, 264, 528, steps):
            rounded = {k: v.detach().half().cpu() for k, v in head.state_dict().items()}
            pack = dict(
                parent,
                guided_detail=rounded,
                guided_parent_sha256=PARENT_SHA,
                guided_step=step,
            )
            values = validate(inference_model(pack, "cuda"), split)
            ratios = values / baseline.clamp_min(1e-10)
            score = sum(
                w * float(ratios[:, names.index(n)].mean())
                for n, w in selection.items()
            )
            guard = ["log_rgb", "warp", "pair_change", "bright_error"]
            eligible = bool((ratios[:, [names.index(n) for n in guard]] <= 1.04).all())
            rank = (not eligible, score)
            if best is None or rank < best:
                atomic_save(pack, run / "fp16.pt")
                best = rank
            with (run / "validation.jsonl").open("a") as outlog:
                outlog.write(
                    json.dumps(
                        {
                            "step": step,
                            "score": score,
                            "eligible": eligible,
                            "values": values.tolist(),
                        }
                    )
                    + "\n"
                )
            print("validation", step, score, "eligible", eligible, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=792)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    train(args.run, args.steps)
