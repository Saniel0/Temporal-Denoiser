"""Rank held-out noise and resolved detail while protecting response to real changes."""

import argparse
import csv
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F

from temporal_denoiser.model.temporal_filter import frame_scale, reprojection, warp
from temporal_denoiser.runs.hybrid2ms01.boiling import measure_clips
from temporal_denoiser.runs.hybrid2ms01.model import load_model
from temporal_denoiser.runs.hybrid2ms01.noise import (
    aligned_drift,
    extra_metrics,
    noise_terms,
    windows,
)
from temporal_denoiser.runs.hybrid2ms01.reflections import (
    ResidentCorpus,
    finish_monitor,
    loss_one,
    monitor_gpu,
    pack,
    training_coefficients,
)
from temporal_denoiser.runs.hybrid2ms01.temporal_memory import (
    warm_start,
)
from temporal_denoiser.runs.hybrid2ms01.train import RUN, SPLIT, denoise, snapshot

PARENT = RUN / "noise_core_528.pt"
SEED = 47351
STEPS = 792
BATCH = 16


def detail_loss(pred, target):
    # Signed contrast along genuine reference edges; seed consistency is scored separately.
    def smooth(x):
        return F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), 3, 1)

    r = smooth(target.mean(1, True))
    p = smooth(pred.mean(0).mean(1, True))
    edge, projection, energy = 0, 0, 0
    for axis in (-1, -2):
        a, b = p.diff(dim=axis), r.diff(dim=axis)
        weight = ((b.abs() - 0.025) / 0.1).clamp(0, 1)
        edge = edge + ((a - b).abs() * weight).sum() / weight.sum().clamp_min(1)
        projection = projection + (a * b * weight).sum()
        energy = energy + (b.square() * weight).sum()
    return 0.5 * edge, (
        (0.90 * energy - projection).clamp_min(0) / energy.clamp_min(1)
    ).clamp_max(2)


def change_loss(pred, target, guides):
    r = F.avg_pool2d(target, 4, 4)
    p = F.avg_pool2d(pred.mean(0), 4, 4)
    grid, inside = reprojection(F.avg_pool2d(guides[1:, 11:13], 4, 4) / 4)
    z = F.avg_pool2d(guides[:, 9:10].clamp(0, 10000).log1p(), 4, 4)
    valid = inside * (-8 * (z[1:] - warp(z[:-1], grid)).abs()).exp()
    dr = r[1:] - warp(r[:-1], grid)
    err = (p[1:] - warp(p[:-1], grid)) - dr
    w = valid * (dr.abs() / 0.15).clamp_max(1)
    return (
        (err.abs() + 0.5 * (-dr.sign() * err).relu()) * w
    ).sum() / w.sum().clamp_min(1)


def objective(out, frames, ref, coef, glossy, noise):
    unit = frame_scale(ref[:1]).clamp_min(1e-8)
    p, r = (out / unit).log1p(), (ref / unit).log1p()
    edge, under = detail_loss(p, r)
    return (
        loss_one(out, frames, ref, coef, glossy)
        + noise_terms(p, r) @ noise
        + aligned_drift(p, r, frames[0])
        + 2.4 * edge
        + 0.36 * under
        + 1.25 * change_loss(p, r, frames[0])
    )


def light_steps(frames, refs, rng):
    # A local soft shadow or light turns on mid-clip. Guides and geometric flow stay valid.
    # Both independent inputs and the reference receive the same multiplicative change.
    b, _, t, _, h, w = frames.shape
    x = torch.linspace(-1, 1, w, device=frames.device)[None, None, None, :]
    y = torch.linspace(-1, 1, h, device=frames.device)[None, None, :, None]

    def scalar(a):
        return torch.as_tensor(a, device=frames.device, dtype=torch.float32).reshape(
            b, 1, 1, 1
        )

    theta = rng.uniform(0, 2 * np.pi, b)
    region = (
        7
        * (
            x * scalar(np.cos(theta))
            + y * scalar(np.sin(theta))
            - scalar(rng.uniform(-0.45, 0.45, b))
        )
    ).sigmoid()
    start = scalar(rng.integers(4, t - 4, b))
    active = torch.arange(t, device=frames.device)[None, :, None, None] >= start
    amp = scalar(
        (np.exp2(rng.choice([-1.6, -0.9, 0.8, 1.4], b)) - 1) * (rng.random(b) < 0.35)
    )
    multiplier = (1 + amp * active * region)[:, :, None]
    frames[:, :, :, :3].mul_(multiplier[:, None])
    refs.mul_(multiplier)


def train(split, corpus, choices, prefix="memory"):
    torch.manual_seed(SEED)
    parent = load_model(PARENT, "cpu")
    models = {
        k: (load_model(PARENT, "cpu") if k == "control" else warm_start(k, parent))
        .cuda()
        .train()
        for k in choices
    }
    opts = {
        k: torch.optim.AdamW(m.parameters(), lr=0.00045, weight_decay=0.0001)
        for k, m in models.items()
    }
    coefs = (
        *training_coefficients(),
        torch.tensor([1.8, 5.6, 1.3, 4, 0.65], device="cuda"),
    )
    rng = np.random.default_rng(SEED)
    source = windows(split, corpus, BATCH, STEPS, seed=SEED)
    monitor = monitor_gpu()
    torch.cuda.reset_peak_memory_stats()
    tick = time.perf_counter()
    try:
        with ThreadPoolExecutor(1) as pool:
            future = pool.submit(next, source)
            for i in range(1, STEPS + 1):
                items = future.result()
                if i < STEPS:
                    future = pool.submit(next, source)
                f, r = pack(items)
                light_steps(f, r, rng)
                for k, m in models.items():
                    opt = opts[k]
                    opt.zero_grad(set_to_none=True)
                    opt.param_groups[0]["lr"] = 0.00045 * (
                        0.18 + 0.82 * (1 + math.cos(math.pi * (i - 1) / STEPS)) / 2
                    )
                    # Accumulate the same 16-clip update when full-pixel activations
                    # and histories would exceed VRAM on 24-frame windows.
                    micro = (
                        8
                        if k == "native_spatial"
                        else 4
                        if k in ("native_luma", "native_history")
                        else len(f)
                    )
                    for inputs, targets in zip(
                        f.split(micro), r.split(micro), strict=True
                    ):
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            pred = denoise(m, inputs.flatten(0, 1)).unflatten(
                                0, inputs.shape[:2]
                            )
                        loss = torch.vmap(
                            objective, in_dims=(0, 0, 0, None, None, None)
                        )(pred, inputs, targets, *coefs).sum() / len(f)
                        loss.backward()
                        del pred, loss
                    torch.nn.utils.clip_grad_norm_(
                        m.parameters(), 1, error_if_nonfinite=True
                    )
                    opt.step()
                if i in (STEPS // 2, STEPS):
                    for k, m in models.items():
                        snapshot(m, RUN / f"memory_{k}_{i}.pt", i)
                if i == 1 or i % 66 == 0:
                    print("trained", i, "/", STEPS, choices, flush=True)
    finally:
        activity, power = finish_monitor(monitor)
        source.close()
    elapsed = time.perf_counter() - tick
    stats = {
        "steps": STEPS,
        "batch": BATCH,
        "clips_per_model": BATCH * STEPS,
        "seconds": elapsed,
        "gpu_pct": activity,
        "watts": power,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        "choices": choices,
    }
    (RUN / f"{prefix}_training_stats.json").write_text(json.dumps(stats, indent=2))


def quality_score(entry, parent):
    rel = {
        n: np.array([entry[s][n] / parent[s][n] for s in ("1", "4")])
        for n in entry["1"]
    }
    noise = (
        0.42 * rel["flat_mottle"]
        + 0.36 * rel["seed_noise"]
        + 0.12 * rel["quiet_drift"]
        + 0.10 * rel["flat_grain"]
    )
    detail = 0.50 * rel["strong_edge"] + 0.50 / rel["contrast_transfer"]
    score = float((0.52 * noise + 0.48 * detail).mean())
    allowed = bool(
        noise.max() < 1
        and detail.max() < 1
        and rel["changing_drift"].max() <= 1.035
        and rel["reveal"].max() <= 1.04
    )
    return score, allowed


@torch.inference_mode()
def measure(split, corpus, choices, prefix="memory"):
    names = [f"{k}_{n}" for k in choices for n in (STEPS // 2, STEPS)]
    models = {"parent": load_model(PARENT, half=True)}
    for k in names:
        models[k] = load_model(RUN / f"memory_{k}.pt", half=True)
    rows = measure_clips(models, split, extra_metrics, corpus=corpus)
    with (RUN / f"{prefix}_regions.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    metrics = [k for k in rows[0] if k not in ("model", "sequence", "spp")]
    summary = {}
    for k in models:
        summary[k] = {}
        for s in (1, 4):
            group = [r for r in rows if r["spp"] == s and r["model"] == k]
            summary[k][str(s)] = {
                n: float(np.mean([r[n] for r in group if r[n] is not None]))
                for n in metrics
            }
    ranked = []
    for k in names:
        score, allowed = quality_score(summary[k], summary["parent"])
        summary[k].update(score=score, passes=allowed)
        if allowed:
            ranked.append((score, k))
    summary["ranking"] = [k for _, k in sorted(ranked)]
    (RUN / f"{prefix}_validation.json").write_text(json.dumps(summary, indent=2))
    if prefix != "memory":
        initial_path = RUN / "memory_validation.json"
        initial = json.loads(initial_path.read_text())
        for s in ("1", "4"):
            for n in metrics:
                if not math.isclose(
                    initial["parent"][s][n],
                    summary["parent"][s][n],
                    rel_tol=0.0001,
                    abs_tol=0.000001,
                ):
                    raise ValueError(
                        f"Different validation targets or inputs for {s} spp {n}"
                    )
        initial.update({k: summary[k] for k in names})
        initial["ranking"] = sorted(
            (k for k, v in initial.items() if isinstance(v, dict) and v.get("passes")),
            key=lambda k: initial[k]["score"],
        )
        initial_path.write_text(json.dumps(initial, indent=2))
    print("held-out ranking", summary["ranking"], flush=True)


def experiment(split, corpus):
    choices = json.loads((RUN / "memory_architectures.json").read_text())["train"]
    train(split, corpus, choices)
    torch.cuda.empty_cache()
    measure(split, corpus, choices)


if __name__ == "__main__":
    torch.set_num_threads(3)
    split = json.loads(SPLIT.read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-guides", action="store_true")
    args = parser.parse_args()
    if args.full_guides:
        prefix = "memory_extended"
        choices = ["phase4_memory", "native_spatial", "native_luma", "native_history"]
        corpus = ResidentCorpus(split, RUN / f"{prefix}_resident.json")
        train(split, corpus, choices, prefix)
        torch.cuda.empty_cache()
        measure(split, corpus, choices, prefix)
    else:
        experiment(split, ResidentCorpus(split, RUN / "memory_resident.json"))
