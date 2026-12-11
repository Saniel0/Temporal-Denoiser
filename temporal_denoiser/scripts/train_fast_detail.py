"""Fit the native-detail student on the existing paired crops. Run from the repo root."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from temporal_denoiser.inference import Stage4Denoiser
from temporal_denoiser.model.fast_detail import FastDetailFilter
from temporal_denoiser.model.fast_native import FastNativeFilter
from temporal_denoiser.model.precision import inference_model
from temporal_denoiser.model.temporal_filter import frame_scale
from temporal_denoiser.scripts.prepare_paired_clips import ROOT, SPLIT
from temporal_denoiser.scripts.train_fast_temporal import (
    CONFIG,
    TEACHER,
    TEACHER_SHA,
    pack,
)
from temporal_denoiser.scripts.train_full_temporal import (
    NAMES,
    metrics,
    orient,
    predict,
)
from temporal_denoiser.scripts.train_paired_temporal import load_pair
from temporal_denoiser.scripts.train_stage4 import atomic_save

PARENT = Path("temporal_denoiser/runs/fast02/fp16.pt")
PARENT_SHA = "b8a7974d0f19bbd2926db1d91d8dd424850d52012094fea0387a1142d07dc477"
EXTRA = ("contrast_edge", "flash_tail", "bright_error")


def detail_metrics(log_out, log_ref):
    """Log-domain, reference-calibrated errors. Shapes [B,T,3,H,W] and [T,3,H,W]."""
    err = log_out - log_ref
    edges = []
    for axis in (-2, -1):
        magnitude = log_ref.diff(dim=axis).abs().mean(-3, keepdim=True)
        weight = magnitude / (0.15 + magnitude)
        edges.append(
            (err.diff(dim=axis).abs() * weight).sum()
            / (log_out.shape[0] * 3 * weight.sum()).clamp_min(1)
        )
    # Positive one-frame peaks after subtracting the same change in the reference.
    # The tail is measured separately per frame to retain rare flashes in dark scenes.
    excess = (-0.5 * err.mean(2).diff(n=2, dim=1)).clamp_min(0).flatten(-2)
    flash = excess.topk(
        max(1, excess.shape[-1] // 1000), dim=-1, sorted=False
    ).values.mean()
    light = log_ref.mean(-3, keepdim=True).square()
    bright = (err.abs() * light).sum() / (log_out.shape[0] * 3 * light.sum()).clamp_min(
        1
    )
    return torch.stack((torch.stack(edges).mean(), flash, bright))


@torch.inference_mode()
def validate(model, split):
    rows = []
    for spp in (1, 4):
        clips = []
        for name in split["validation"]:
            frames, ref = load_pair(ROOT / "validation" / f"{name}_1.npz", spp)
            unit = frame_scale(ref[:1])
            out = predict(model, frames, False)
            clips.append(
                torch.cat(
                    (
                        metrics(out, frames, ref, evaluate=True),
                        detail_metrics((out / unit).log1p(), (ref / unit).log1p()),
                    )
                )
            )
        rows.append(torch.stack(clips).mean(0))
    result = torch.stack(rows).cpu()
    if not result.isfinite().all():
        raise FloatingPointError("Non-finite validation metric")
    return result


def train(run, steps, warm_start=None, detail_only=False, native_prior=None):
    seed = 80621 if warm_start is None else 80622
    config = json.loads(CONFIG.read_text())
    if (
        hashlib.sha256(PARENT.read_bytes()).hexdigest() != PARENT_SHA
        or hashlib.sha256(SPLIT.read_bytes()).hexdigest() != config["split_sha256"]
    ):
        raise ValueError("Unexpected parent checkpoint or data split")
    split = json.loads(SPLIT.read_text())
    run.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    base = Stage4Denoiser(PARENT, "cuda").model
    baseline = validate(base, split)
    del base
    if native_prior:
        model = FastNativeFilter()
    else:
        model = FastDetailFilter(
            spread_excess=warm_start is not None, detail_only=detail_only
        )
    model.to(device="cuda", memory_format=torch.channels_last)
    distill = detail_only or native_prior is not None
    if distill:
        if hashlib.sha256(TEACHER.read_bytes()).hexdigest() != TEACHER_SHA:
            raise ValueError("Unexpected FP16 teacher")
        teacher = Stage4Denoiser(TEACHER, "cuda").model
    source = warm_start or PARENT
    parent = torch.load(source, map_location="cpu", weights_only=True)
    if warm_start and (
        parent.get("architecture") != "fast_detail_v1"
        or parent.get("parent_sha256") != PARENT_SHA
        or parent.get("spread_excess")
    ):
        raise ValueError("Expected the first detail student as the warm start")
    inherited = parent["model"]
    if native_prior:
        calibrated = torch.load(native_prior, map_location="cpu", weights_only=True)
        if (
            calibrated["teacher_sha256"] != TEACHER_SHA
            or calibrated["split_sha256"] != config["split_sha256"]
        ):
            raise ValueError("Unexpected calibration checkpoint")
        model.prior.load_state_dict(calibrated["prior"])
        inherited = {k: v for k, v in inherited.items() if not k.startswith("prior.")}
    model.load_state_dict({**model.state_dict(), **inherited})
    rates = (0.002, 0.00055, 0.000012) if not warm_start else (0.001, 0.00040, 0.000010)
    if native_prior:
        rates = (0.0015, 0.00055, 0.0001)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.native.parameters()},
            {
                "params": [
                    p
                    for k, p in model.named_parameters()
                    if not k.startswith(("prior.", "native."))
                ]
            },
            {"params": model.prior.parameters()},
        ],
        weight_decay=0.0001,
    )
    weights = torch.tensor(config["weights"], device="cuda")
    extra_weights = torch.tensor([1.0, 0.10, 0.12], device="cuda")
    # Equal weight to both budgets. Include response to true changes and HDR bias.
    score_weights = {
        "contrast_edge": 0.35,
        "flash_tail": 0.30,
        "log_rgb": 0.15,
        "bright_error": 0.08,
        "warp": 0.06,
        "lag4": 0.06,
    }
    names = (*NAMES, *EXTRA)
    (run / "config.json").write_text(
        json.dumps(
            {
                "parent_sha256": PARENT_SHA,
                "split_sha256": config["split_sha256"],
                "seed": seed,
                "warm_start_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "spread_excess": model.spread_excess,
                "detail_only": detail_only,
                "native_prior_sha256": hashlib.sha256(
                    native_prior.read_bytes()
                ).hexdigest()
                if native_prior
                else None,
                "teacher_log_weight": 0.7 if distill else 0,
                "teacher_change_weight": 0.35 if native_prior else 0,
                "pair_tail_weight": 0.10
                if warm_start
                else (0.025 if native_prior else 0),
                "steps": steps,
                "rates": rates,
                "metrics": names,
                "training_weights": [*config["weights"], *extra_weights.tolist()],
                "score_weights": score_weights,
                "fast02_validation_1_4": baseline.tolist(),
            },
            indent=2,
        )
    )
    paths = [
        ROOT / "train" / f"{name}_{i}.npz" for name in split["train"] for i in (0, 1)
    ]
    best = float("inf")
    for step in range(1, steps + 1):
        epoch, index = divmod(step - 1, len(paths))
        if index == 0:
            order = np.random.default_rng([seed, epoch]).permutation(len(paths))
        rng = np.random.default_rng([seed, step])
        frames, ref = load_pair(
            paths[order[index]], int(rng.choice([1, 1, 2, 3, 4, 4])), rng
        )
        frames, ref = orient(frames, ref, rng)
        rate = min(step / 20, 1.0) * (
            0.15 + 0.85 * (1 + math.cos(math.pi * step / steps)) / 2
        )
        for group, lr in zip(optimizer.param_groups, rates):
            group["lr"] = rate * lr
        optimizer.zero_grad(set_to_none=True)
        out = predict(model, frames, True)
        unit = frame_scale(ref[:1])
        log_out = (out / unit).log1p()
        loss = weights.dot(metrics(out, frames, ref)) + extra_weights.dot(
            detail_metrics(log_out, (ref / unit).log1p())
        )
        if distill:
            with torch.no_grad():
                target = (predict(teacher, frames[:1], False) / unit).log1p()
            teacher_error = log_out[:1] - target
            loss = loss + 0.7 * teacher_error.abs().mean()
            if native_prior:
                loss = loss + 0.35 * teacher_error.diff(dim=1).abs().mean()
        if warm_start or native_prior:
            # Independent views share the same moving edges and highlights.
            # Penalize the worst disagreements in frame-to-frame brightness.
            noise = (log_out[0] - log_out[1]).mean(1).diff(dim=0).abs().flatten(1)
            loss = (
                loss
                + (0.10 if warm_start else 0.025)
                * noise.topk(
                    max(1, noise.shape[-1] // 1000), dim=-1, sorted=False
                ).values.mean()
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % 100 == 0:
            print(f"update {step} loss {loss.item():.4f}", flush=True)
        if step in (96, 264, 528, 792, 1056, steps):
            checkpoint = pack(model, step)
            checkpoint.update(
                architecture="fast_native_v1" if native_prior else "fast_detail_v1",
                parent_sha256=PARENT_SHA,
                spread_excess=model.spread_excess,
                detail_only=detail_only,
            )
            measured = validate(inference_model(checkpoint, "cuda"), split)
            ratio = measured / baseline.clamp_min(1e-10)
            score = sum(
                w * float(ratio[:, names.index(k)].mean())
                for k, w in score_weights.items()
            )
            if score < best:
                atomic_save(checkpoint, run / "fp16.pt")
                best = score
            with (run / "validation.jsonl").open("a") as stream:
                stream.write(
                    json.dumps(
                        {"step": step, "score": score, "values": measured.tolist()}
                    )
                    + "\n"
                )
            print(
                f"validation {step} score {score:.5f} edge/flash/bright ratios {ratio[:, -3:].tolist()}",
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="New run directory")
    parser.add_argument("--steps", type=int, default=792)
    parser.add_argument(
        "--warm-start",
        type=Path,
        help="Enable coarse excess recovery and fine-tune the first candidate",
    )
    parser.add_argument(
        "--detail-only",
        action="store_true",
        help="Preserve raw energy in the spatial prior and supervise one view with the full DaND teacher",
    )
    parser.add_argument(
        "--native-prior",
        type=Path,
        help="Fit the native-resolution student with a calibrated compact DaND prior",
    )
    args = parser.parse_args()
    if (
        sum(
            bool(value)
            for value in (args.detail_only, args.warm_start, args.native_prior)
        )
        > 1
    ):
        parser.error("Choose one candidate architecture")
    if args.steps < 1:
        parser.error("--steps must be positive")
    train(args.run, args.steps, args.warm_start, args.detail_only, args.native_prior)
