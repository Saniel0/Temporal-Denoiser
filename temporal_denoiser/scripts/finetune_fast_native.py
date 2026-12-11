"""Fit the native student on paired noise draws and fresh read-only training windows."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from temporal_denoiser.inference import Stage4Denoiser
from temporal_denoiser.model.fast_native import CompactNativeFilter, FastNativeFilter
from temporal_denoiser.model.precision import inference_model
from temporal_denoiser.model.temporal_filter import frame_scale
from temporal_denoiser.scripts.prepare_paired_clips import ROOT, SPLIT
from temporal_denoiser.scripts.train_fast_detail import (
    EXTRA,
    PARENT_SHA,
    detail_metrics,
    validate,
)
from temporal_denoiser.scripts.train_fast_temporal import TEACHER, TEACHER_SHA, pack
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


def train(source, run, steps, compact_start=None):
    seed = 97511
    config = json.loads((source.parent / "config.json").read_text())
    split = json.loads(SPLIT.read_text())
    parent = torch.load(source, map_location="cpu", weights_only=True)
    if (
        parent.get("architecture") != "fast_native_v1"
        or parent["parent_sha256"] != PARENT_SHA
        or hashlib.sha256(SPLIT.read_bytes()).hexdigest() != config["split_sha256"]
        or hashlib.sha256(TEACHER.read_bytes()).hexdigest() != TEACHER_SHA
    ):
        raise ValueError("Unexpected calibration lineage, teacher, or data split")
    run.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    if compact_start:
        initial = torch.load(compact_start, map_location="cpu", weights_only=True)
        if (
            initial.get("architecture") != "fast_native_compact_v1"
            or initial.get("native_source_sha256")
            != hashlib.sha256(source.read_bytes()).hexdigest()
        ):
            raise ValueError("Compact initializer and native source disagree")
        model = CompactNativeFilter()
    else:
        initial = parent
        model = FastNativeFilter()
    model.to(device="cuda", memory_format=torch.channels_last)
    model.load_state_dict(initial["model"])
    teacher = Stage4Denoiser(TEACHER, "cuda").model
    rates = (0.002, 0.00010) if compact_start else (0.0004, 0.000045)
    optimizer = torch.optim.AdamW(
        [
            {
                "params": [
                    p for k, p in model.named_parameters() if not k.startswith("prior.")
                ]
            },
            {"params": model.prior.parameters()},
        ],
        weight_decay=0.0001,
    )
    names = (*NAMES, *EXTRA)
    weights = torch.tensor(
        [1, 0.5, 0.25, 0.6, 1, 1.4, 0.9, 0.55, 1.7, 2.4, 0], device="cuda"
    )
    detail_weights = torch.tensor([1.0, 0.10, 0.15], device="cuda")
    selection = {
        "contrast_edge": 0.23,
        "flash_tail": 0.18,
        "warp": 0.12,
        "lag4": 0.12,
        "lag1": 0.10,
        "pair_change": 0.10,
        "log_rgb": 0.10,
        "bright_error": 0.05,
    }
    baseline = torch.tensor(config["fast02_validation_1_4"])
    (run / "config.json").write_text(
        json.dumps(
            {
                "seed": seed,
                "compact_start_sha256": hashlib.sha256(
                    compact_start.read_bytes()
                ).hexdigest()
                if compact_start
                else None,
                "steps": steps,
                "warm_start_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "teacher_sha256": TEACHER_SHA,
                "split_sha256": config["split_sha256"],
                "rates": rates,
                "metrics": names,
                "score_weights": selection,
                "fast02_validation_1_4": baseline.tolist(),
                "weights": weights.tolist() + detail_weights.tolist(),
                "cached_crop": 128,
                "fresh_crop": 160,
                "teacher_average_patch_weight": 0.8,
                "teacher_average_change_weight": 0.5,
            },
            indent=2,
        )
    )
    cached = [ROOT / "train" / f"{n}_{j}.npz" for n in split["train"] for j in (0, 1)]
    fresh = stream_sequences(split["train"], seed, 1, max(1, steps // 2))
    best = float("inf")
    for step in range(1, steps + 1):
        rng = np.random.default_rng([seed, step])
        if step % 2:
            epoch, index = divmod((step - 1) // 2, len(cached))
            if index == 0:
                order = np.random.default_rng([seed, epoch]).permutation(len(cached))
            frames, ref = load_pair(
                cached[order[index]], int(rng.choice([1, 1, 2, 3, 4, 4])), rng
            )
        else:
            _, seq = next(fresh)
            frames, ref = fresh_clip(seq, rng, 160, paired_only=True)
        frames, ref = orient(frames, ref, rng)
        unit = frame_scale(ref[:1])
        with torch.no_grad():
            target = (
                (predict(teacher, frames, False) / unit).log1p().mean(0, keepdim=True)
            )
        optimizer.zero_grad(set_to_none=True)
        out = predict(model, frames, True)
        log = (out / unit).log1p()
        residual = log - target
        patch = F.avg_pool2d(residual.flatten(0, 1), 4, 4).unflatten(0, log.shape[:2])
        loss = (
            weights.dot(metrics(out, frames, ref))
            + detail_weights.dot(detail_metrics(log, (ref / unit).log1p()))
            + 0.7 * residual.abs().mean()
            + 0.8 * patch.abs().mean()
            + 0.5 * patch.diff(dim=1).abs().mean()
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        scale = min(step / 20, 1) * (
            0.15 + 0.85 * (1 + math.cos(math.pi * step / steps)) / 2
        )
        for group, lr in zip(optimizer.param_groups, rates):
            group["lr"] = scale * lr
        optimizer.step()
        if step == 1 or step % 100 == 0:
            print("update", step, "loss", loss.item(), flush=True)
        if step in (96, 264, 528, 792, steps):
            checkpoint = dict(
                pack(model, step),
                architecture=initial["architecture"],
                parent_sha256=PARENT_SHA,
                temporal_start_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            )
            values = validate(inference_model(checkpoint, "cuda"), split)
            ratio = values / baseline.clamp_min(1e-10)
            score = sum(
                w * float(ratio[:, names.index(k)].mean()) for k, w in selection.items()
            )
            if score < best:
                atomic_save(checkpoint, run / "fp16.pt")
                best = score
            with (run / "validation.jsonl").open("a") as stream:
                stream.write(
                    json.dumps(
                        {"step": step, "score": score, "values": values.tolist()}
                    )
                    + "\n"
                )
            print(
                "validation",
                step,
                score,
                "pair change",
                ratio[:, names.index("pair_change")].tolist(),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1056)
    parser.add_argument(
        "--compact-start",
        type=Path,
        help="Calibrated checkpoint with the eight-channel native layers",
    )
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    train(args.weights, args.run, args.steps, args.compact_start)
