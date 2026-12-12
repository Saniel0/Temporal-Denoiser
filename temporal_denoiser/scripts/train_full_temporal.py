"""Fine-tune the original hybrid with paired realizations and reference-calibrated motion."""

import argparse
import fcntl
import hashlib
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from temporal_denoiser.scripts.prepare_paired_clips import ROOT, SPLIT
from temporal_denoiser.scripts.train_paired_temporal import BASE, FINGERPRINT, load_pair, make_pair
from temporal_denoiser.scripts.train_stage4 import atomic_save
from temporal_denoiser.data.training_clips import crop_clip, load_fields
from temporal_denoiser.model.temporal_filter import (
    frame_scale,
    model_from_checkpoint,
    reprojection,
    warp,
)

NAMES = (
    "log_rgb",
    "relative",
    "edge",
    "warp",
    "patch",
    "lag1",
    "lag4",
    "lag8",
    "pair_color",
    "pair_change",
    "changing",
)


def stream_sequences(names, seed, first, last, reader=load_fields):
    # Mix draws from six full archives with independent cached crops at every update.
    # Prefetch six more archives while the GPU trains on the current group.
    group_size, repeats = 6, 4
    assert len(names) % group_size == 0
    block_steps = group_size * repeats

    def paths(block):
        epoch, start = divmod(block * group_size, len(names))
        order = np.random.default_rng([seed, epoch]).permutation(len(names))
        return [
            Path("data/train_rtx3090") / f"{names[i]}.npz"
            for i in order[start : start + group_size]
        ]

    first_block = (first - 1) // block_steps
    last_block = (last - 1) // block_steps
    with ThreadPoolExecutor(4) as pool:
        pending = [pool.submit(reader, p) for p in paths(first_block)]
        for block in range(first_block, last_block + 1):
            sequences = [job.result() for job in pending]
            pending = (
                [pool.submit(reader, p) for p in paths(block + 1)]
                if block < last_block
                else []
            )
            begin = block * block_steps + 1
            for step in range(max(first, begin), min(last + 1, begin + block_steps)):
                yield step, sequences[(step - begin) % group_size]
            del sequences


def fresh_clip(seq, rng, size, paired_only=False):
    spp = int(
        rng.choice(
            [1, 1, 2, 3, 4, 4] if paired_only else [1, 1, 1, 2, 3, 4, 4, 4, 8, 12]
        )
    )
    if spp > 4:
        pack = torch.from_numpy(crop_clip(seq, 16, size, rng, True, spp)).cuda()
        return pack[None, :, :13], pack[:, 13:16]
    time, y, x = [
        int(rng.integers(n - s + 1))
        for n, s in zip(seq["reference"].shape[:3], (16, size, size))
    ]
    t, y, x = slice(time, time + 16), slice(y, y + size), slice(x, x + size)
    window = {
        k: (v[t, :, y, x] if k == "samples_8spp" else v[t, y, x])
        for k, v in seq.items()
    }
    return make_pair(window, spp, rng, native_qmc=spp == 4 and rng.random() < 0.5)


def orient(frames, ref, rng):
    if rng.random() < 0.5:
        frames, ref = frames.flip(-2), ref.flip(-2)
        frames[:, :, 12].neg_()
    if rng.random() < 0.5:
        frames, ref = frames.transpose(-1, -2).contiguous(), ref.transpose(-1, -2)
        frames[:, :, 11:13] = frames[:, :, [12, 11]]
    return frames, ref


def predict(model, frames, amp):
    state = model.initial_state(frames[:, 0])
    outputs = []
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        for frame in frames.unbind(1):
            out, state = model(frame, state)
            outputs.append(out.float())
    return torch.stack(outputs, dim=1)


def metrics(out, frames, ref, evaluate=False):
    unit = frame_scale(ref[:1]).clamp_min(1e-8)
    p, r = out / unit, ref / unit
    logref = torch.log1p(r)
    error = torch.log1p(p) - logref
    batch, length = out.shape[:2]
    edge = error.diff(dim=-1).abs().mean() + error.diff(dim=-2).abs().mean()
    # Guides are shared by the two views. Assess predicted changes relative to the reference.
    guides = frames[0]
    grid, inside = reprojection(guides[1:, 11:13])
    geometry = torch.cat(
        (guides[:, 6:9], torch.log1p(guides[:, 9:10].clamp(0, 10000))), 1
    )
    discrepancy = geometry[1:] - warp(geometry[:-1], grid)
    valid = inside * torch.exp(
        -2 * discrepancy[:, :3].square().sum(1, keepdim=True)
        - 6 * discrepancy[:, 3:].abs()
    )
    grids = grid.repeat(batch, 1, 1, 1)
    diff = error[:, 1:] - warp(error[:, :-1].flatten(0, 1), grids).unflatten(
        0, (batch, length - 1)
    )
    warped = (diff.abs() * valid).sum() / (3 * batch * valid.sum()).clamp_min(1)
    changed = out.new_zeros(())
    if evaluate:
        change = (logref[1:] - warp(logref[:-1], grid)).abs().mean(1, keepdim=True)
        # Per-frame thresholds preserve representation of slower and faster clip sections.
        threshold = torch.quantile(change.flatten(1), 0.90, dim=1)[:, None, None, None]
        region = inside * (change >= threshold)
        changed = (diff.abs() * region).sum() / (3 * batch * region.sum()).clamp_min(1)
    coarse, temporal, pairs, pair_lags = [], [], [], []
    for size in (4, 16):
        patches = F.avg_pool2d(error.flatten(0, 1), size, size).unflatten(
            0, (batch, length)
        )[:, 2:]
        coarse.append(patches.abs().mean())
        differences = [patches[:, k:] - patches[:, :-k] for k in (1, 4, 8)]
        temporal.append(torch.stack([v.abs().mean() for v in differences]))
        if batch == 2:
            pairs.append((patches[0] - patches[1]).abs().mean())
            pair_lags.extend((v[0] - v[1]).abs().mean() for v in differences)
    lags = torch.stack(temporal).mean(0)
    return torch.stack(
        (
            error.abs().mean(),
            ((p - r).abs() / (0.12 + p.detach() + r)).mean(),
            edge,
            warped,
            torch.stack(coarse).mean(),
            *lags,
            torch.stack(pairs).mean() if pairs else out.new_zeros(()),
            torch.stack(pair_lags).mean() if pair_lags else out.new_zeros(()),
            changed,
        )
    )


@torch.no_grad()
def validate(model, paths):
    model.eval()
    rows = []
    for spp in (1, 4):
        clips = []
        for path in paths:
            frames, ref = load_pair(path, spp)
            clips.append(metrics(predict(model, frames, False), frames, ref, True))
        rows.append(torch.stack(clips).mean(0))
    model.train()
    values = torch.stack(rows).cpu()
    if not values.isfinite().all():
        raise FloatingPointError("Non-finite validation result")
    return values


def resident_pairs(cache, seed, first, last):
    count = len(cache)
    for step in range(first, last + 1):
        epoch, index = divmod(step - 1, count)
        if step == first or index == 0:
            order = np.random.default_rng([seed, epoch]).permutation(count)
        offset = np.random.default_rng([seed, step, 91]).integers(1, count)
        yield step, (cache[order[index]], cache[order[(index + offset) % count]])


def train(args, cache=None):
    run = args.run
    split = json.loads(SPLIT.read_text())
    config = {
        "steps": args.steps,
        "crop": args.crop,
        "seed": args.seed,
        "pair_strength": args.pair_strength,
        "lr_temporal": 0.00010,
        "lr_prior": 0.000004,
        "clip_length": 16,
        "parent_sha256": FINGERPRINT,
        "weights": [
            1.0,
            0.5,
            0.18,
            0.30,
            0.35,
            0.75,
            0.50,
            0.35,
            0.55 * args.pair_strength,
            0.8 * args.pair_strength,
            0.0,
        ],
        "split_sha256": hashlib.sha256(SPLIT.read_bytes()).hexdigest(),
    }
    if hashlib.sha256(BASE.read_bytes()).hexdigest() != FINGERPRINT:
        raise ValueError("Frozen checkpoint fingerprint changed")
    if args.resume:
        if json.loads((run / "config.json").read_text()) != config:
            raise ValueError("Configuration differs from the original run")
    else:
        with (run / "config.json").open("x") as f:
            json.dump(config, f, indent=2)
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(0.94 if cache is not None else 0.18)
    weights = torch.tensor(config["weights"], device="cuda")
    state = torch.load(
        run / "last.ckpt" if args.resume else BASE,
        map_location="cpu",
        weights_only=True,
    )
    model = model_from_checkpoint(state).to(
        device="cuda", memory_format=torch.channels_last
    )
    prior = list(model.prior.parameters())
    temporal = [p for k, p in model.named_parameters() if not k.startswith("prior.")]
    optimizer = torch.optim.AdamW(
        [
            {"params": temporal, "lr": config["lr_temporal"]},
            {"params": prior, "lr": config["lr_prior"]},
        ],
        weight_decay=0.0001,
    )
    print(
        "trainable parameters",
        sum(v.numel() for v in temporal),
        "temporal +",
        sum(v.numel() for v in prior),
        "spatial prior",
        flush=True,
    )
    fixed = [
        ROOT / "train" / f"{name}_{i}.npz" for name in split["train"] for i in (0, 1)
    ]
    val = [ROOT / "validation" / f"{name}_1.npz" for name in split["validation"]]
    if args.resume:
        optimizer.load_state_dict(state["optimizer"])
        first, best, baseline = state["step"] + 1, state["best"], state["baseline"]
    else:
        first, best = 1, 1.0
        baseline = validate(model, val)
        atomic_save(
            {
                "model": model.state_dict(),
                "with_prior": True,
                "step": 0,
                "validation": best,
                "parent_sha256": FINGERPRINT,
            },
            run / "best.ckpt",
        )
        print(
            "baseline validation",
            dict(zip(NAMES, baseline.mean(0).tolist())),
            flush=True,
        )
    resident = cache is not None
    print(
        f"runtime mode={'resident' if resident else 'streamed'} first_step={first} crop={args.resident_crop if resident else args.crop}",
        flush=True,
    )
    start = time.monotonic()
    stream = (
        resident_pairs(cache, args.seed, first, args.steps)
        if resident
        else stream_sequences(split["train"], args.seed, first, args.steps)
    )
    for step, seq in stream:
        phase = (step - 1) / max(1, args.steps - 1)
        rate = min(step / 50, 1) * (0.15 + 0.85 * (1 + math.cos(math.pi * phase)) / 2)
        for group, lr in zip(
            optimizer.param_groups, (config["lr_temporal"], config["lr_prior"])
        ):
            group["lr"] = rate * lr
        optimizer.zero_grad(set_to_none=True)
        total = 0.0
        pair_batch = []
        for micro in (0, 1):
            rng = np.random.default_rng([args.seed, step, micro])
            torch.cuda.manual_seed(int(rng.integers(2**31)))
            if resident:
                frames, ref = fresh_clip(
                    seq[micro], rng, args.resident_crop, paired_only=micro == 1
                )
            elif micro == 0:
                frames, ref = fresh_clip(seq, rng, args.crop)
            else:
                path = fixed[int(rng.integers(len(fixed)))]
                frames, ref = load_pair(path, int(rng.choice([1, 1, 2, 3, 4, 4])), rng)
            frames, ref = orient(frames, ref, rng)
            if resident:
                pair_batch.append((frames, ref))
                continue
            vals = metrics(predict(model, frames, True), frames, ref)
            loss = (weights * vals).sum() / 2
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at {step}")
            loss.backward()
            total += loss.item()
        if resident:
            all_frames = torch.cat([f for f, _ in pair_batch])
            output = predict(model, all_frames, True)
            views = output.split([len(f) for f, _ in pair_batch], dim=0)
            loss = (
                sum(
                    (weights * metrics(view, f, r)).sum()
                    for view, (f, r) in zip(views, pair_batch)
                )
                / 2
            )
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at {step}")
            loss.backward()
            total = loss.item()
            del output, views, pair_batch, all_frames, loss
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step == first or step % 25 == 0:
            print(
                f"step={step} clip_loss={total:.6f} seconds={time.monotonic() - start:.1f} "
                f"peak_allocated_GiB={torch.cuda.max_memory_allocated() / 2**30:.2f}",
                flush=True,
            )
        if step == 50 or step % 200 == 0 or step == args.steps:
            measured = validate(model, val)
            ratios = measured / baseline.clamp_min(1e-10)
            mean = ratios.mean(0)
            score = float(
                0.50 * mean[5:8].mean()
                + 0.20 * mean[3]
                + 0.20 * mean[10]
                + 0.10 * mean[0]
                + 2 * (ratios[:, [0, 2, 10]] - 1).clamp_min(0).mean(1).max()
            )
            checkpoint = {
                "model": model.state_dict(),
                "with_prior": True,
                "step": step,
                "validation": score,
                "parent_sha256": FINGERPRINT,
            }
            if score < best:
                best = score
                atomic_save(checkpoint, run / "best.ckpt")
            atomic_save(
                dict(
                    **checkpoint,
                    optimizer=optimizer.state_dict(),
                    best=best,
                    baseline=baseline,
                ),
                run / "last.ckpt",
            )
            row = {
                "step": step,
                "score": score,
                "best": best,
                "ratio": {
                    str(s): dict(zip(NAMES, r.tolist())) for s, r in zip((1, 4), ratios)
                },
            }
            with (run / "validation.jsonl").open("a") as f:
                f.write(json.dumps(row) + "\n")
            print(
                f"validation step={step} score={score:.6f} best={best:.6f} "
                f"lag1={mean[5]:.5f} lag4={mean[6]:.5f} lag8={mean[7]:.5f} "
                f"edge={mean[2]:.5f} changing={mean[10]:.5f}",
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run", type=Path, default=Path("temporal_denoiser/runs/full_temporal01")
    )
    parser.add_argument("--steps", type=int, default=3600)
    parser.add_argument("--crop", type=int, default=160)
    parser.add_argument("--seed", type=int, default=8311)
    parser.add_argument("--pair-strength", type=float, default=1.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--resident", action="store_true")
    parser.add_argument("--resident-crop", type=int, default=256)
    args = parser.parse_args()
    args.run.mkdir(parents=True, exist_ok=True)
    if args.resident:
        # A separate lock lets a replacement preload while the current trainer is writing.
        with (args.run / "resident.lock").open("a") as resident_lock:
            fcntl.flock(resident_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            names = json.loads(SPLIT.read_text())["train"]
            paths = [Path("data/train_rtx3090") / f"{name}.npz" for name in names]
            cache = []
            with ThreadPoolExecutor(12) as pool:
                for seq in pool.map(load_fields, paths):
                    cache.append(seq)
                    if len(cache) % 32 == 0:
                        print(f"preload={len(cache)}/{len(paths)}", flush=True)
            print(
                f"resident ready sequences={len(cache)} GiB={sum(a.nbytes for seq in cache for a in seq.values()) / 2**30:.2f}",
                flush=True,
            )
            with (args.run / "trainer.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                train(args, cache)
    else:
        with (args.run / "trainer.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            train(args)
