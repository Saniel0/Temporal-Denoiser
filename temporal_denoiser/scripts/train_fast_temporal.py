"""Distill the FP16 release on paired 16-frame clips with its original stability loss."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from temporal_denoiser.inference import Stage4Denoiser
from temporal_denoiser.model.fast_temporal import FastTemporalFilter
from temporal_denoiser.model.temporal_filter import frame_scale
from temporal_denoiser.scripts.prepare_paired_clips import ROOT, SPLIT
from temporal_denoiser.scripts.train_full_temporal import (
    NAMES,
    metrics,
    orient,
    predict,
)
from temporal_denoiser.scripts.train_paired_temporal import load_pair
from temporal_denoiser.scripts.train_stage4 import atomic_save

TEACHER = Path("temporal_denoiser/runs/precision01/fp16.pt")
TEACHER_SHA = "37b7ca6aea96003904438be12fb5ade660a528e5638c2293df8ba5082f189c21"
CONFIG = Path("temporal_denoiser/runs/full_temporal01/config.json")


@torch.no_grad()
def validate(model, paths):
    model.eval()
    rows = []
    for spp in (1, 4):
        clips = []
        for path in paths:
            frames, ref = load_pair(path, spp)
            out = predict(model, frames, False)
            clips.append(metrics(out, frames, ref, evaluate=True))
        rows.append(torch.stack(clips).mean(0))
    return torch.stack(rows).cpu()


def pack(model, step):
    return {
        "architecture": "fast_temporal_v1",
        "precision_version": 1,
        "spatial_stride": model.spatial_stride,
        "local_detail": model.local_detail,
        "narrow_prior": model.narrow_prior,
        "with_prior": True,
        "storage": "fp16",
        "scales": {},
        "teacher_sha256": TEACHER_SHA,
        "step": step,
        "model": {
            k: v.detach().to(device="cpu", dtype=torch.float16)
            for k, v in model.state_dict().items()
        },
    }


def train(run, steps, stride, warm_start=None, local_detail=False, narrow_prior=False):
    if run.exists() and any(run.glob("*.json*")):
        raise FileExistsError(f"Existing run records in {run}")
    run.mkdir(exist_ok=True, parents=True)
    config = json.loads(CONFIG.read_text())
    if (
        hashlib.sha256(TEACHER.read_bytes()).hexdigest() != TEACHER_SHA
        or hashlib.sha256(SPLIT.read_bytes()).hexdigest() != config["split_sha256"]
    ):
        raise ValueError("Unexpected release or split fingerprint")
    split = json.loads(SPLIT.read_text())
    train_paths = [
        ROOT / "train" / f"{n}_{j}.npz" for n in split["train"] for j in (0, 1)
    ]
    val_paths = [ROOT / "validation" / f"{n}_1.npz" for n in split["validation"]]
    seed = 42031 if warm_start is None else 75143
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    teacher = Stage4Denoiser(TEACHER, "cuda").model.eval()
    model = FastTemporalFilter(stride, local_detail, narrow_prior).to(
        device="cuda", memory_format=torch.channels_last
    )
    if warm_start is None:
        model.prior.load_state_dict(teacher.model.prior.state_dict())
    else:
        previous = torch.load(warm_start, map_location="cpu", weights_only=True)
        if previous.get("teacher_sha256") != TEACHER_SHA:
            raise ValueError("Warm start and release fingerprint differ")
        state = model.state_dict()
        if local_detail and not previous.get("local_detail"):
            previous["model"].update(
                {
                    k: state[k]
                    for k in (
                        "retention",
                        "change_slope",
                        "local_mix.bias",
                        "local_mix.weight",
                    )
                }
            )
        model.load_state_dict(previous["model"])
    rates = (0.0015, 0.000025) if warm_start is None else (0.0006, 0.000012)
    optimizer = torch.optim.AdamW(
        [
            {
                "params": [
                    p for k, p in model.named_parameters() if not k.startswith("prior.")
                ],
                "lr": rates[0],
            },
            {"params": model.prior.parameters(), "lr": rates[1]},
        ],
        weight_decay=0.0001,
    )
    weights = torch.tensor(config["weights"], device="cuda")
    reference = validate(teacher, val_paths)
    if not torch.isfinite(reference).all():
        raise FloatingPointError("Nonfinite teacher validation")
    (run / "config.json").write_text(
        json.dumps(
            {
                "teacher_sha256": TEACHER_SHA,
                "seed": seed,
                "steps": steps,
                "spatial_stride": stride,
                "local_detail": local_detail,
                "narrow_prior": narrow_prior,
                "warm_start_sha256": hashlib.sha256(warm_start.read_bytes()).hexdigest()
                if warm_start
                else None,
                "peak_learning_rates": rates,
                "split_sha256": config["split_sha256"],
                "metrics": NAMES,
                "release_loss_weights": config["weights"],
                "teacher_validation": reference.tolist(),
                "distillation_weights": {"log": 0.7, "edge": 0.2},
            },
            indent=2,
        )
    )
    atomic_save(pack(model, 0), run / "initial.pt")
    best = float("inf")
    start = time.monotonic()
    for step in range(1, steps + 1):
        epoch, index = divmod(step - 1, len(train_paths))
        if index == 0:
            order = np.random.default_rng([seed, epoch]).permutation(len(train_paths))
        rng = np.random.default_rng([seed, step])
        frames, ref = load_pair(
            train_paths[order[index]], int(rng.choice([1, 1, 2, 3, 4, 4])), rng
        )
        frames, ref = orient(frames, ref, rng)
        with torch.no_grad():
            unit = frame_scale(ref[:1])
            target = torch.log1p(predict(teacher, frames[:1], False) / unit)
        rate = min(step / 30, 1) * (
            0.12 + 0.88 * (1 + math.cos(math.pi * (step - 1) / max(1, steps - 1))) / 2
        )
        for group, lr in zip(optimizer.param_groups, rates):
            group["lr"] = rate * lr
        model.train()
        optimizer.zero_grad(set_to_none=True)
        out = predict(model, frames, True)
        delta = torch.log1p(out[:1] / unit) - target
        teacher_loss = 0.7 * delta.abs().mean() + 0.2 * (
            delta.diff(dim=-1).abs().mean() + delta.diff(dim=-2).abs().mean()
        )
        loss = weights.dot(metrics(out, frames, ref)) + teacher_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % 50 == 0:
            print(
                f"step={step} loss={loss.item():.5f} elapsed={time.monotonic() - start:.1f}",
                flush=True,
            )
        if step in (64, 264, 528, 792, steps):
            # Score the actual rounded deployment pack against the frozen FP16 teacher.
            temp = run / "candidate.pt"
            atomic_save(pack(model, step), temp)
            measured = validate(Stage4Denoiser(temp, "cuda").model, val_paths)
            ratio = measured / reference.clamp_min(1e-10)
            mean = ratio.mean(0)
            score = float(
                0.50 * mean[5:8].mean()
                + 0.20 * mean[3]
                + 0.20 * mean[10]
                + 0.10 * mean[0]
                + 2 * (ratio[:, [0, 2, 10]] - 1).clamp_min(0).mean(1).max()
            )
            if not math.isfinite(score):
                raise FloatingPointError(f"Nonfinite validation at {step}")
            if score < best:
                best = score
                temp.replace(run / "fp16.pt")
            with (run / "validation.jsonl").open("a") as f:
                f.write(
                    json.dumps(
                        {
                            "step": step,
                            "score": score,
                            "values": measured.tolist(),
                            "ratio": ratio.tolist(),
                        }
                    )
                    + "\n"
                )
            print(
                f"validation step={step} score={score:.4f} lag={mean[5:8].tolist()} best={best:.4f}",
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=1056)
    parser.add_argument(
        "--run", type=Path, default=Path("results/cache/fast_temporal_training")
    )
    parser.add_argument("--stride", type=int, choices=(2, 3, 4), default=4)
    parser.add_argument("--warm-start", type=Path)
    parser.add_argument("--local-detail", action="store_true")
    parser.add_argument(
        "--narrow-prior",
        action="store_true",
        help="Use a calibrated narrow spatial-prior warm start",
    )
    args = parser.parse_args()
    if args.narrow_prior and not args.warm_start:
        parser.error("--narrow-prior requires a calibrated --warm-start")
    train(
        args.run,
        args.steps,
        args.stride,
        args.warm_start,
        args.local_detail,
        args.narrow_prior,
    )
