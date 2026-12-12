"""Train a stride-one recurrent model from scratch using the existing training scenes."""

import argparse
import csv
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from temporal_denoiser.runs.hybrid2ms01.boiling import measure_clips
from temporal_denoiser.runs.hybrid2ms01.model import load_model, make_model
from temporal_denoiser.runs.hybrid2ms01.noise import extra_metrics
from temporal_denoiser.runs.hybrid2ms01.reflections import pack, training_coefficients
from temporal_denoiser.runs.hybrid2ms01.temporal_detail import (
    light_steps,
    objective,
    quality_score,
)
from temporal_denoiser.runs.hybrid2ms01.train import RUN, denoise, snapshot
from temporal_denoiser.scripts.prepare_paired_clips import ROOT, SPLIT

SEED = 7824
BATCH = 8
TOTAL = 1584


def window(job):
    path, side, length, seed = job
    rng = np.random.default_rng(seed)
    t, y, x = (
        int(rng.integers(n - m + 1))
        for n, m in ((16, length), (128, side), (128, side))
    )
    crop = {}
    with np.load(path) as a:
        for k in a.files:
            v = a[k][t : t + length]
            if k == "samples_8spp":
                v = v[:, :, y : y + side, x : x + side]
            else:
                v = v[:, y : y + side, x : x + side]
            crop[k] = np.ascontiguousarray(v)
    return crop, seed


def jobs(split, step):
    paths = [
        ROOT / "train" / f"{name}_{j}.npz" for name in split["train"] for j in (0, 1)
    ]
    epoch, offset = divmod((step - 1) * BATCH, len(paths))
    indices = np.random.default_rng(SEED + epoch).permutation(len(paths))[
        offset : offset + BATCH
    ]
    assert len(indices) == BATCH
    rng = np.random.default_rng(SEED + 100000 + step)
    side = int(rng.choice((96, 112, 128)))
    length = int(rng.choice((12, 16)))
    return [(paths[i], side, length, int(rng.integers(2**32))) for i in indices]


def train(split, args):
    torch.manual_seed(SEED)
    m = make_model(args.setup).cuda().train()
    opt = torch.optim.AdamW(m.parameters(), lr=0.0015, weight_decay=0.0001)
    coefs = (
        *training_coefficients(),
        torch.tensor([1.8, 5.6, 1.3, 4, 0.65], device="cuda"),
    )
    statefile = RUN / (
        "full_native_optimizer.pt"
        if args.setup == "full_native8"
        else args.setup + "_optimizer.pt"
    )
    start = 1
    if args.resume or args.from_pilot:
        source = RUN / "full_native_optimizer.pt" if args.from_pilot else statefile
        d = torch.load(source, map_location="cpu", weights_only=True)
        m.load_state_dict(d["weights"])
        opt.load_state_dict(d["optimizer"])
        start = int(d["step"]) + 1
    tick = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    with ThreadPoolExecutor(4) as readers:
        for i in range(start, args.steps + 1):
            # Seeding per update makes the same sample and augmentation draws reproducible on resume.
            torch.manual_seed(SEED + i)
            rng = np.random.default_rng(SEED + 300000 + i)
            items = list(readers.map(window, jobs(split, i)))
            opt.zero_grad(set_to_none=True)
            opt.param_groups[0]["lr"] = 0.0015 * (
                0.1 + 0.9 * (1 + math.cos(math.pi * (i - 1) / TOTAL)) / 2
            )
            for k in range(0, BATCH, args.micro):
                f, r = pack(items[k : k + args.micro])
                light_steps(f, r, rng)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pred = denoise(m, f.flatten(0, 1)).unflatten(0, f.shape[:2])
                loss = (
                    torch.vmap(objective, in_dims=(0, 0, 0, None, None, None))(
                        pred, f, r, *coefs
                    ).sum()
                    / BATCH
                )
                loss.backward()
                del f, r, pred, loss
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1, error_if_nonfinite=True)
            opt.step()
            if i in (132, 264, 528, 792, 1056, TOTAL, args.steps):
                snapshot(m, RUN / f"memory_{args.setup}_{i}.pt", i)
                tmp = statefile.with_suffix(".partial")
                torch.save(
                    {
                        "weights": m.state_dict(),
                        "optimizer": opt.state_dict(),
                        "step": i,
                    },
                    tmp,
                )
                tmp.replace(statefile)
            if i == start or i % 66 == 0:
                print("full native trained", i, "of", args.steps, flush=True)
    stats = {
        "start": start,
        "end": args.steps,
        "clips": (args.steps - start + 1) * BATCH,
        "seconds": time.perf_counter() - tick,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
    }
    prefix = "full_native" if args.setup == "full_native8" else args.setup
    (RUN / f"{prefix}_training_{args.steps}.json").write_text(
        json.dumps(stats, indent=2)
    )


@torch.inference_mode()
def validate(split, steps, setup, results_file="full_native_validation.json"):
    models = {
        f"{setup}_{i}": load_model(RUN / f"memory_{setup}_{i}.pt", half=True)
        for i in steps
    }
    rows = measure_clips(models, split, extra_metrics)
    with (RUN / f"{setup}_regions.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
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
    parent = json.loads((RUN / "memory_validation.json").read_text())["parent"]
    for entry in summary.values():
        score, passes = quality_score(entry, parent)
        entry.update(score=score, passes=passes)
    path = RUN / results_file
    combined = json.loads(path.read_text()) if path.is_file() else {}
    combined.update(summary)
    path.write_text(json.dumps(combined, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--setup",
        choices=("full_native8", "full_native_atrous8"),
        default="full_native8",
    )
    p.add_argument("--from-pilot", action="store_true")
    p.add_argument("--steps", type=int, default=528)
    p.add_argument("--micro", type=int, default=2)
    p.add_argument("--memory-fraction", type=float, default=0.18)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--validate", nargs="+", type=int)
    args = p.parse_args()
    torch.set_num_threads(2)
    if not 0 < args.steps <= TOTAL or BATCH % args.micro:
        raise ValueError("Invalid training schedule")
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    split = json.loads(SPLIT.read_text())
    if args.validate:
        validate(split, args.validate, args.setup)
    else:
        train(split, args)
