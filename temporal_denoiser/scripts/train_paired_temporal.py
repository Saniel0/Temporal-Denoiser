"""Fit the causal correction on matched, independent noisy clips."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from temporal_denoiser.scripts.prepare_paired_clips import ROOT, SPLIT
from temporal_denoiser.model.paired_correction import PairedTemporalFilter
from temporal_denoiser.model.temporal_filter import frame_scale, model_from_checkpoint

BASE = Path("results/weights/temporal_base.ckpt")
FINGERPRINT = "ee8aa2c6d485d27e490d8f138685e2387f458281e149372536e4dd8bebba9c85"
RUN = Path("temporal_denoiser/runs/paired01")


def load_pair(path, spp, rng=None):
    with np.load(path, allow_pickle=False) as archive:
        return make_pair(archive, spp, rng)


def make_pair(archive, spp, rng=None, native_qmc=False):
    def image(key):
        arr = archive[key]
        if arr.ndim == 3:
            arr = arr[..., None]
        return torch.from_numpy(arr).to("cuda", torch.float32).permute(0, 3, 1, 2)

    rays = (
        torch.from_numpy(archive["samples_8spp"])
        .to("cuda", torch.float32)
        .permute(0, 1, 4, 2, 3)
    )
    guides = torch.cat(
        [
            image(k)
            for k in ("albedo", "normal", "depth", "roughness", "motion_vectors")
        ],
        1,
    )
    target = image("reference")
    t, _, _, h, w = rays.shape
    if rng is None:
        a = rays[:, :spp].mean(1)
        b = rays[:, 4 : 4 + spp].mean(1)
    else:
        per_pixel = rng.random() < 0.65
        indices = torch.rand(
            t, 8, h if per_pixel else 1, w if per_pixel else 1, device=rays.device
        ).argsort(1)

        def average(indices):
            return rays.gather(1, indices.unsqueeze(2).expand(t, spp, 3, h, w)).mean(1)

        a, b = average(indices[:, :spp]), average(indices[:, spp : 2 * spp])
        if native_qmc:
            if spp != 4:
                raise ValueError("The separately seeded QMC pass is 4 spp")
            b = image("color_4spp_qmc")
        tint = torch.tensor(
            np.exp2(rng.uniform(-1.5, 1.5) + rng.uniform(-0.4, 0.4, 3)),
            device=rays.device,
            dtype=torch.float32,
        )[None, :, None, None]
        a, b, target = a * tint, b * tint, target * tint
        if rng.random() < 0.5:
            a, b, target, guides = [x.flip(-1) for x in (a, b, target, guides)]
            guides[:, 8].neg_()
    frames = torch.stack([torch.cat([view, guides], 1) for view in (a, b)])
    return frames, target


def run_pair(model, frames):
    state = model.initial_state(frames[:, 0])
    outputs, baselines = [], []
    for frame in frames.unbind(1):
        output, state = model(frame, state)
        outputs.append(output)
        baselines.append(state[:, 3:6].detach())
    return torch.stack(outputs, 1), torch.stack(baselines, 1)


def measures(out, target):
    scale = frame_scale(target[:1]).clamp_min(1e-8)
    pred = out / scale
    ref = target / scale
    error = torch.log1p(pred) - torch.log1p(ref)
    spatial = error.abs().mean()
    relative = ((pred - ref).abs() / (0.12 + pred.detach() + ref)).mean()
    grad = error.diff(dim=-1).abs().mean() + error.diff(dim=-2).abs().mean()
    patches = F.avg_pool2d(error.flatten(0, 1), 8, 8).unflatten(0, out.shape[:2])[:, 2:]
    lags, agreements = [], []
    for lag in (1, 4):
        delta = patches[:, lag:] - patches[:, :-lag]
        lags.append(delta.abs().mean())
        agreements.append((delta[0] - delta[1]).abs().mean())
    return torch.stack(
        (spatial, relative, grad, patches.abs().mean(), *lags, sum(agreements) * 0.5)
    )


def objective(metrics):
    spatial, relative, grad, coarse, lag1, lag4, pair = metrics
    return (
        spatial
        + 0.5 * relative
        + 0.2 * grad
        + 0.4 * coarse
        + 0.7 * lag1
        + 0.7 * lag4
        + 0.35 * pair
    )


@torch.no_grad()
def validate(model, paths):
    sums = []
    for spp in (1, 4):
        rows = []
        for path in paths:
            frames, target = load_pair(path, spp)
            pred, base = run_pair(model, frames)
            rows.append(torch.stack([measures(x, target) for x in (pred, base)]))
        sums.append(torch.stack(rows).mean(0))
    return torch.stack(sums).cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--validate-every", type=int, default=150)
    parser.add_argument(
        "--gate-only",
        action="store_true",
        help="Train the history gate with fixed zero RGB residuals",
    )
    args = parser.parse_args()
    run = RUN.with_name("paired_gate01") if args.gate_only else RUN
    run.mkdir(exist_ok=True, parents=True)
    if hashlib.sha256(BASE.read_bytes()).hexdigest() != FINGERPRINT:
        raise ValueError("Frozen baseline fingerprint mismatch")
    if (run / "last.ckpt").exists():
        raise FileExistsError(run / "last.ckpt")
    torch.manual_seed(7719)
    rng = np.random.default_rng(7719)
    torch.cuda.set_per_process_memory_fraction(0.16)
    torch.backends.cudnn.allow_tf32 = True
    model = PairedTemporalFilter(
        model_from_checkpoint(torch.load(BASE, map_location="cpu", weights_only=True))
    ).cuda()
    learning_rate = 0.004 if args.gate_only else 0.0006
    opt = torch.optim.AdamW(
        model.head.parameters(), lr=learning_rate, weight_decay=1e-4
    )
    split = json.loads(SPLIT.read_text())
    train = [
        ROOT / "train" / f"{name}_{window}.npz"
        for name in split["train"]
        for window in (0, 1)
    ]
    val = [ROOT / "validation" / f"{name}_0.npz" for name in split["validation"]]
    with torch.no_grad():
        frames, _ = load_pair(val[0], 4)
        pred, base = run_pair(model, frames)
        assert torch.equal(pred, base)
    print(
        "Zero-initialized head reproduced baseline exactly. Trainable parameters:",
        sum(p.numel() for p in model.parameters() if p.requires_grad),
        flush=True,
    )
    best = math.inf
    for step in range(1, args.steps + 1):
        index = (step - 1) % len(train)
        if index == 0:
            order = rng.permutation(len(train))
        frames, target = load_pair(
            train[order[index]], int(rng.choice([1, 1, 2, 3, 4, 4])), rng
        )
        opt.zero_grad(set_to_none=True)
        pred, base = run_pair(model, frames)
        metrics = measures(pred, target)
        original = measures(base, target)
        # Penalize clip-level spatial regressions as well as mean reconstruction error.
        loss = objective(metrics) + 2.0 * (metrics[:3] - original[:3]).relu().sum()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Loss at step {step}")
        loss.backward()
        if args.gate_only:
            model.head[-1].weight.grad[1:].zero_()
            model.head[-1].bias.grad[1:].zero_()
        torch.nn.utils.clip_grad_norm_(
            model.head.parameters(), 1.0, error_if_nonfinite=True
        )
        opt.param_groups[0]["lr"] = learning_rate * (
            0.15 + 0.85 * (1 + math.cos(math.pi * step / args.steps)) / 2
        )
        opt.step()
        if step % 50 == 0:
            print(f"step={step} loss={loss.item():.6f}", flush=True)
        if step % args.validate_every == 0 or step == args.steps:
            totals = validate(model, val)
            ratio = totals[:, 0] / totals[:, 1].clip(1e-9)
            # Balance temporal gains against deterioration at either sample budget.
            score = float(
                ratio[:, [0, 2, 4, 5, 6]].mean()
                + 2 * np.maximum(ratio[:, :3] - 1, 0).sum(axis=1).max()
            )
            print(
                "validation",
                step,
                "ratios",
                ratio.round(4).tolist(),
                "score",
                score,
                flush=True,
            )
            payload = {
                "model": model.state_dict(),
                "with_prior": True,
                "paired_correction": True,
                "step": step,
                "parent_sha256": FINGERPRINT,
                "validation": score,
                "gate_only": args.gate_only,
            }
            for name in ["best", "last"] if score < best else ["last"]:
                temp = run / f"{name}.partial"
                torch.save(payload, temp)
                temp.replace(run / f"{name}.ckpt")
            best = min(best, score)


if __name__ == "__main__":
    main()
