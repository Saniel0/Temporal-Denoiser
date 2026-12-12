"""Train two hybrid filters on matched independent views with direct residual-noise supervision."""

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
from temporal_denoiser.runs.hybrid2ms01.model import HybridFilter, load_model
from temporal_denoiser.runs.hybrid2ms01.reflections import (
    ResidentCorpus,
    finish_monitor,
    loss_one,
    masked,
    monitor_gpu,
    pack,
    training_coefficients,
)
from temporal_denoiser.runs.hybrid2ms01.sharpness import edge_metrics
from temporal_denoiser.runs.hybrid2ms01.train import (
    RUN,
    SPLIT,
    denoise,
    snapshot,
    validate,
)

ANCHOR = RUN / "sharpness_gain_kernel.pt"
NOISE_FIELDS = ("flat_grain", "flat_mottle", "flat_bias", "seed_noise", "edge_loss")
SEED = 99273
CLIPS = 12672


def pool(x, side):
    return F.avg_pool2d(x.flatten(0, 1), side, side).unflatten(0, x.shape[:2])


def resize(x, like, mode):
    args = {"align_corners": False} if mode == "bilinear" else {}
    return F.interpolate(
        x.flatten(0, 1), size=like.shape[-2:], mode=mode, **args
    ).unflatten(0, x.shape[:2])


def noise_terms(pred, target):
    """Signed errors and seed disagreement in normalized log RGB, at three spatial scales."""
    ref = target[None]
    error = pred - ref
    low4 = pool(error, 4)
    low16 = pool(low4, 4)
    grain = error - resize(low4, error, "bilinear")
    mottle = low4 - resize(low16, low4, "bilinear")
    ref4 = pool(ref, 4)[0]

    def neighborhood(x):
        return F.avg_pool2d(x, 3, 1, 1, count_include_pad=False)

    variance = (neighborhood(ref4.square()) - neighborhood(ref4).square()).clamp_min(0)
    flat4 = (1 / (1 + variance.mean(1, True) / 0.0064))[None]
    flat1 = resize(flat4, error, "nearest")
    flat16 = pool(flat4, 4)
    independent = error.new_zeros(())
    if len(pred) == 2:
        independent = 0.25 * masked(grain[:1] - grain[1:], flat1) + 0.75 * masked(
            low4[:1] - low4[1:], flat4
        )
    edges = []
    for axis in (-2, -1):
        weight = (ref4.diff(dim=axis).abs().mean(1, True) / 0.12).clamp_max(1)
        edges.append(masked(low4.diff(dim=axis), weight[None]))
    return torch.stack(
        (
            masked(grain, flat1),
            masked(mottle, flat4),
            masked(low16, flat16),
            independent,
            torch.stack(edges).mean(),
        )
    )


def aligned_drift(pred, target, guides):
    # Compose backward coordinates by doubling the interval to 2, 4 and 8 frames.
    error = pool(pred - target, 8)
    ref = F.avg_pool2d(target, 8, 8)
    flow = F.avg_pool2d(guides[:, 11:13], 8, 8) / 8
    geo = F.avg_pool2d(
        torch.cat((guides[:, 6:9], guides[:, 9:10].clamp(0, 10000).log1p()), 1), 8, 8
    )
    grid, valid = reprojection(flow[1:])
    diff = geo[1:] - warp(geo[:-1], grid)
    valid = (
        valid * (-3 * diff[:, :3].square().sum(1, True) - 6 * diff[:, 3:].abs()).exp()
    )
    for lag in (1, 2, 4):
        step = grid[lag:]
        valid = valid[lag:] * warp(valid[:-lag], step)
        grid = warp(grid[:-lag].permute(0, 3, 1, 2), step).permute(0, 2, 3, 1)
    delta_ref = ref[8:] - warp(ref[:-8], grid)
    weight = valid * (0.25 + 0.75 * (-8 * delta_ref.abs().mean(1, True)).exp())
    previous = warp(
        error[:, :-8].flatten(0, 1), grid.repeat(len(pred), 1, 1, 1)
    ).unflatten(0, error[:, 8:].shape[:2])
    return masked(error[:, 8:] - previous, weight[None])


def objective(out, frames, ref, base_weights, glossy_weights, noise_weights):
    base = loss_one(out, frames, ref, base_weights, glossy_weights)
    scale = frame_scale(ref[:1]).clamp_min(1e-8)
    pred, target = (out / scale).log1p(), (ref / scale).log1p()
    return (
        base
        + noise_terms(pred, target) @ noise_weights
        + 0.8 * aligned_drift(pred, target, frames[0])
    )


def noise_crop(seq, rng, length):
    total, h, w = seq["reference"].shape[:3]
    side = 160
    t = int(rng.integers(total - length + 1))
    # Half of fresh crops are uniform. For the other half select measured blotchy
    # noise on training rays without rewarding high contrast in the reference.
    count = 3 if rng.random() < 0.5 else 1
    best = -1
    for _ in range(count):
        y, x = int(rng.integers(h - side + 1)), int(rng.integers(w - side + 1))
        ys, xs = slice(y, y + side), slice(x, x + side)
        rays = seq["samples_8spp"][t + length // 2, (0, 4), ys, xs].astype("f4")
        pooled = rays.reshape(2, side // 8, 8, side // 8, 8, 3).mean((2, 4))
        ref = seq["reference"][t + length // 2, ys, xs]
        score = np.abs(
            np.diff(np.log1p(pooled / max(float(ref.mean(dtype="f4")), 1e-6)), axis=0)
        ).mean()
        if score > best:
            best, ybest, xbest = score, ys, xs
    time_slice = slice(t, t + length)
    return {
        k: (
            v[time_slice, :, ybest, xbest]
            if k == "samples_8spp"
            else v[time_slice, ybest, xbest]
        )
        for k, v in seq.items()
    }


def windows(split, corpus, batch, steps, seed=SEED):
    rng = np.random.default_rng(seed)
    names = []
    for step in range(steps):
        length = 24 if rng.random() < 0.25 else 16
        raw = []
        for _ in range(batch):
            if not names:
                names = list(rng.permutation(split["train"]))
            name = names.pop()
            a = (
                noise_crop(corpus.data[name], rng, length)
                if step % 2
                else corpus.window(name, int(rng.integers(2)))
            )
            raw.append((a, int(rng.integers(2**32))))
        yield raw


def initialize(key):
    source = load_model(ANCHOR, "cpu")
    if key == "core":
        return source.cuda().train()
    m = HybridFilter("wide_noise")
    state = source.state_dict()
    for k in ("head.weight", "head.bias"):
        expanded = torch.zeros_like(m.state_dict()[k])
        expanded[:-1].copy_(state[k])
        if k == "head.bias":
            expanded[-1].fill_(-1.5)
        state[k] = expanded
    m.load_state_dict(state)
    return m.cuda().train()


def coefficients():
    return (
        *training_coefficients(),
        torch.tensor([1.2, 3.2, 1.0, 2.6, 0.8], device="cuda"),
    )


def update(m, opt, frames, ref, coefs):
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = denoise(m, frames.flatten(0, 1)).unflatten(0, frames.shape[:2])
    loss = torch.vmap(objective, in_dims=(0, 0, 0, None, None, None))(
        out, frames, ref, *coefs
    ).mean()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1, error_if_nonfinite=True)
    opt.step()


def probe_batch(split, corpus):
    rng = np.random.default_rng(SEED + 1)
    items = [
        (noise_crop(corpus.data[name], rng, 24), i + SEED)
        for i, name in enumerate(split["train"][:24])
    ]
    large, targets = pack(items)
    coefs = coefficients()
    trials = []
    for batch in (12, 24):
        rates = []
        peak = 0
        try:
            for length, side in ((16, 128), (24, 160)):
                f = large[:batch, :, :length, :, :side, :side].contiguous()
                r = targets[:batch, :length, :, :side, :side].contiguous()
                m = initialize("wide")
                opt = torch.optim.AdamW(m.parameters(), lr=0.0004)
                for _ in range(2):
                    update(m, opt, f, r, coefs)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                for _ in range(5):
                    update(m, opt, f, r, coefs)
                torch.cuda.synchronize()
                rates.append(5 * batch / (time.perf_counter() - start))
                peak = max(peak, torch.cuda.max_memory_reserved() / 2**30)
                del m, opt, f, r
        except torch.OutOfMemoryError:
            rates = []
        torch.cuda.empty_cache()
        row = {
            "batch": batch,
            "clips_s": rates,
            "peak_reserved_gib": peak,
            "score": 2 / sum(1 / v for v in rates)
            if len(rates) == 2 and peak < 21
            else 0,
        }
        trials.append(row)
        print("batch probe", row, flush=True)
    best = max(trials, key=lambda r: r["score"])
    if best["score"] == 0:
        raise RuntimeError("No training batch fit the memory budget")
    (RUN / "noise_batches.json").write_text(
        json.dumps({"selected": best["batch"], "trials": trials}, indent=2)
    )
    return best["batch"]


def train(split, corpus, batch, steps):
    torch.manual_seed(SEED)
    models = {k: initialize(k) for k in ("core", "wide")}
    opts = {
        k: torch.optim.AdamW(m.parameters(), lr=0.0004, weight_decay=0.0001)
        for k, m in models.items()
    }
    coefs = coefficients()
    source = windows(split, corpus, batch, steps)
    torch.cuda.reset_peak_memory_stats()
    monitor = monitor_gpu()
    start = time.perf_counter()
    try:
        with ThreadPoolExecutor(1) as pool:
            pending = pool.submit(next, source)
            for step in range(1, steps + 1):
                items = pending.result()
                if step != steps:
                    pending = pool.submit(next, source)
                frames, ref = pack(items)
                for k, m in models.items():
                    opt = opts[k]
                    opt.param_groups[0]["lr"] = 0.00040 * (
                        0.18 + 0.82 * (1 + math.cos(math.pi * (step - 1) / steps)) / 2
                    )
                    update(m, opt, frames, ref, coefs)
                if step in (steps // 2, steps):
                    for k, m in models.items():
                        snapshot(m, RUN / f"noise_{k}_{step}.pt", step)
                if step == 1 or step % 66 == 0:
                    print(
                        "trained",
                        step,
                        "independent clips/model",
                        step * batch,
                        flush=True,
                    )
    finally:
        util, watts = finish_monitor(monitor)
        source.close()
    sec = time.perf_counter() - start
    stats = {
        "steps": steps,
        "clips_per_model": steps * batch,
        "batch": batch,
        "elapsed_s": sec,
        "model_clips_s": 2 * steps * batch / sec,
        "gpu_pct": util,
        "watts": watts,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
    }
    (RUN / "noise_training_stats.json").write_text(json.dumps(stats, indent=2))
    print("training stats", stats, flush=True)


def extra_metrics(pred, ref):
    vals = dict(zip(NOISE_FIELDS, noise_terms(pred, ref).tolist(), strict=True))
    vals.update(edge_metrics(pred, ref))
    return vals


@torch.inference_mode()
def measure(split, corpus, steps):
    candidates = [f"{k}_{n}" for k in ("core", "wide") for n in (steps // 2, steps)]
    models = {
        "parent": load_model(ANCHOR, half=True),
        **{k: load_model(RUN / f"noise_{k}.pt", half=True) for k in candidates},
    }
    rows = measure_clips(models, split, extra_metrics, corpus=corpus)
    with (RUN / "noise_regions.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for k in models:
        summary[k] = {}
        for s in (1, 4):
            group = [r for r in rows if r["spp"] == s and r["model"] == k]
            summary[k][str(s)] = {
                n: float(np.mean([r[n] for r in group if r[n] is not None]))
                for n in group[0]
                if n not in ("model", "sequence", "spp")
            }
    rank = []
    with (RUN / "sharpness_hdr_gain_kernel.csv").open() as f:
        old = list(csv.DictReader(f))
    for s in ("1", "4"):
        summary["parent"][s]["hdr_flip"] = float(
            np.mean([float(r["hdr_flip"]) for r in old if r["spp"] == s])
        )
    for k in candidates:
        hdr = validate(
            models[k],
            split,
            "noise_hdr_" + k,
            validation_reader=corpus.validation_pair if corpus else None,
        )
        for s in ("1", "4"):
            summary[k][s]["hdr_flip"] = hdr[s]["hdr_flip"]
        ratios = {
            n: np.array(
                [summary[k][s][n] / summary["parent"][s][n] for s in ("1", "4")]
            )
            for n in summary["parent"]["1"]
        }
        weights = {
            "flat_mottle": 0.28,
            "seed_noise": 0.22,
            "flat_grain": 0.1,
            "quiet_drift": 0.12,
            "strong_edge": 0.1,
            "hdr_flip": 0.12,
            "changing_drift": 0.06,
        }
        score = float(sum(w * ratios[n].mean() for n, w in weights.items()))
        allowed = all(
            max(ratios[n]) <= limit
            for n, limit in (
                ("strong_edge", 1.03),
                ("color", 1.03),
                ("changing_drift", 1.04),
                ("quiet_drift", 1.03),
                ("reveal", 1.05),
                ("hdr_flip", 1.025),
            )
        )
        allowed = (
            allowed
            and min(ratios["contrast_transfer"]) >= 0.95
            and max(ratios["seed_noise"]) < 1
            and max(ratios["flat_mottle"]) < 1
        )
        noise_priority = (
            max(ratios["flat_mottle"]) < 0.95
            and max(ratios["seed_noise"]) < 0.95
            and max(ratios["hdr_flip"]) <= 1.02
            and max(ratios["quiet_drift"]) <= 1
            and max(ratios["strong_edge"]) <= 1.08
            and min(ratios["contrast_transfer"]) >= 0.85
            and max(ratios["changing_drift"]) <= 1.08
        )
        summary[k].update(
            score=score,
            eligible=bool(allowed and score < 1),
            noise_priority=bool(noise_priority and score < 1),
        )
        if summary[k]["eligible"] or summary[k]["noise_priority"]:
            rank.append((not summary[k]["eligible"], score, k))
    summary["ranking"] = [k for _, _, k in sorted(rank)]
    (RUN / "noise_validation.json").write_text(json.dumps(summary, indent=2))
    print("noise validation", summary["ranking"], flush=True)


def experiment(split, corpus):
    batch = probe_batch(split, corpus)
    steps = CLIPS // batch
    torch.cuda.empty_cache()
    train(split, corpus, batch, steps)
    torch.cuda.empty_cache()
    measure(split, corpus, steps)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--measure-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(3)
    split = json.loads(SPLIT.read_text())
    assert (
        len(split["train"]) == 204
        and len(split["validation"]) == 15
        and set(split["train"]).isdisjoint(split["validation"])
    )
    if args.measure_only:
        steps = json.loads((RUN / "noise_training_stats.json").read_text())["steps"]
        measure(split, None, steps)
    else:
        experiment(split, ResidentCorpus(split, RUN / "noise_resident.json"))
