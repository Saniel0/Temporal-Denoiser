"""Matched reference-supervised follow-ups focused on first-hit glossy surfaces."""

import argparse
import csv
import gc
import json
import math
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from temporal_denoiser.data.training_clips import load_fields, preload
from temporal_denoiser.model.temporal_filter import frame_scale
from temporal_denoiser.runs.hybrid2ms01.model import HybridFilter, load_model
from temporal_denoiser.runs.hybrid2ms01.train import (
    ROOT,
    RUN,
    SPLIT,
    crop_window,
    denoise,
    metrics,
    orient,
    snapshot,
    stream_sequences,
    validate,
)
from temporal_denoiser.scripts.prepare_paired_clips import FIELDS as PAIRED_FIELDS
from temporal_denoiser.scripts.prepare_paired_clips import crop_windows
from temporal_denoiser.scripts.train_paired_temporal import load_pair, make_pair

PARENT = RUN / "extended_tile3wide_best.pt"
SETUPS = ("tile3wide", "reflection_detail")
NAMES = ("color", "gradient", "flicker", "pair_change")
SEED = 33481


def glossy_mask(depth, rough):
    return (depth > 0) & (depth < 9999) & (rough <= 0.30)


def masked(error, valid):
    # Each mask has shape [1,T,1,H,W]. Model data have shape [views,T,3,H,W].
    return (error.abs() * valid).sum() / (
        error.shape[0] * error.shape[2] * valid.sum()
    ).clamp_min(1)


def terms(error, valid):
    gradients = []
    for k in (1, 3):
        x = error[..., k:] - error[..., :-k]
        y = error[..., k:, :] - error[..., :-k, :]
        gradients.extend(
            (
                masked(x, valid[..., k:] & valid[..., :-k]),
                masked(y, valid[..., k:, :] & valid[..., :-k, :]),
            )
        )
    flicker = masked(
        error.diff(n=2, dim=1), valid[:, 2:] & valid[:, 1:-1] & valid[:, :-2]
    )
    pair = error.new_zeros(())
    if error.shape[0] == 2:
        disagreement = error[:1] - error[1:]
        pair = masked(disagreement.diff(dim=1), valid[:, 1:] & valid[:, :-1])
    return torch.stack(
        (masked(error, valid), torch.stack(gradients).mean(), flicker, pair)
    )


def start_model(setup):
    d = torch.load(PARENT, map_location="cpu", weights_only=True)
    m = HybridFilter(setup)
    weights = m.state_dict()
    for key, old in d["weights"].items():
        if weights[key].shape == old.shape:
            weights[key].copy_(old)
        else:
            assert (
                setup == "reflection_detail"
                and key in ("head.bias", "head.weight")
                and weights[key].shape[0] == old.shape[0] + 1
            )
            weights[key].zero_()
            weights[key][:-1].copy_(old)
    m.load_state_dict(weights)
    return m.cuda()


def submetrics(out, frames, ref):
    valid = glossy_mask(frames[:1, :, 9:10], frames[:1, :, 10:11])
    unit = frame_scale(ref[:1]).clamp_min(1e-8)
    error = (out / unit).log1p() - (ref / unit).log1p()
    return terms(error, valid), valid


class ResidentCorpus:
    def __init__(self, split, record_path=None):
        names = [*split["train"], *split["validation"]]
        paths = [Path("data/train_rtx3090") / (name + ".npz") for name in names]
        started = time.perf_counter()
        print("loading 286 sequences into host RAM", flush=True)
        self.data = dict(zip(names, preload(paths, workers=6), strict=True))
        self.windows = {
            name: crop_windows(part, i)
            for part in ("train", "validation")
            for i, name in enumerate(split[part])
        }
        # Check the transformation from the full archives to the stored paired windows.
        for part in ("train", "validation"):
            for name in split[part][:: max(1, len(split[part]) // 3)][:3]:
                for j in (0, 1):
                    with np.load(ROOT / part / f"{name}_{j}.npz") as disk:
                        for k, view in self.window(name, j).items():
                            if not np.array_equal(disk[k], view):
                                raise ValueError(
                                    f"Cached and resident windows differ: {name}/{j}/{k}"
                                )
        size = sum(a.nbytes for d in self.data.values() for a in d.values()) / 2**30
        mem = {
            p[0].rstrip(":"): int(p[1])
            for line in Path("/proc/meminfo").read_text().splitlines()
            if (p := line.split())
        }
        record = {
            "train": len(split["train"]),
            "validation": len(split["validation"]),
            "resident_gib": size,
            "elapsed_s": time.perf_counter() - started,
            "available_gib_after_load": mem["MemAvailable"] / 2**20,
            "verified_windows": 12,
        }
        (record_path or RUN / "resident_corpus.json").write_text(
            json.dumps(record, indent=2)
        )
        print("resident corpus ready", record, flush=True)

    def read(self, path):
        return self.data[path.stem]

    def window(self, name, index):
        t, y, x = self.windows[name][index]
        seq = self.data[name]
        return {
            k: (seq[k][t, :, y, x] if k == "samples_8spp" else seq[k][t, y, x])
            for k in PAIRED_FIELDS
        }

    def validation_pair(self, name, spp):
        return make_pair(self.window(name, 1), spp)


def batches(split, steps, batch, resident=None):
    rng = np.random.default_rng(SEED)
    fresh = stream_sequences(
        split["train"],
        SEED,
        1,
        (steps // 2) * batch,
        reader=resident.read if resident else load_fields,
    )
    position = 0
    order = rng.permutation(split["train"])
    for step in range(1, steps + 1):
        length = 24 if rng.random() < 0.25 else 16
        items = []
        for _ in range(batch):
            if step % 2:
                if position == len(order):
                    order = rng.permutation(split["train"])
                    position = 0
                variant = rng.integers(2)
                if resident:
                    archive = resident.window(order[position], variant)
                else:
                    with np.load(
                        ROOT / "train" / f"{order[position]}_{variant}.npz"
                    ) as f:
                        archive = {k: f[k] for k in f.files}
                position += 1
            else:
                _, seq = next(fresh)
                window = crop_window(
                    seq, rng, glossy=rng.random() < 0.65, length=length
                )
                archive = {k: np.ascontiguousarray(v) for k, v in window.items()}
            items.append((archive, int(rng.integers(2**32))))
        yield items


def pack(items):
    inputs, refs = [], []
    for a, seed in items:
        rng = np.random.default_rng(seed)
        spp = int(rng.choice((1, 1, 1, 2, 4, 4, 4)))
        f, r = make_pair(
            a,
            spp,
            rng,
            native_qmc=spp == 4 and "color_4spp_qmc" in a and rng.random() < 0.5,
        )
        f, r = orient(f, r, rng)
        inputs.append(f)
        refs.append(r)
    return torch.stack(inputs), torch.stack(refs)


def edge_flash_terms(out, frames, ref):
    unit = frame_scale(ref[:1]).clamp_min(1e-8)
    target = (ref / unit).log1p()
    error = (out / unit).log1p() - target
    luminance = target.mean(1, keepdim=True)
    smooth = F.avg_pool2d(luminance, 3, 1, 1, count_include_pad=False)
    geo = torch.cat(
        (frames[0, :, 6:9], frames[0, :, 9:10].clamp(0, 10000).log1p()), dim=1
    )
    edges = []
    for axis in (-1, -2):
        support = (
            smooth.diff(dim=axis).abs() * 6
            + geo.diff(dim=axis).abs().mean(1, keepdim=True) * 4
        ).clamp_max(1)
        edges.append(masked(error.diff(dim=axis), support[None]))
    changes = luminance.diff(dim=0).abs()
    quiet = (changes[1:] < 0.1) & (changes[:-1] < 0.1)
    spikes = error.diff(n=2, dim=1).abs().mean(2, keepdim=True) * quiet
    patches = F.avg_pool2d(spikes.flatten(0, 1), 4, 4).flatten(1)
    tail = patches.topk(
        max(1, patches.shape[1] // 100), dim=1, sorted=False
    ).values.mean()
    return torch.stack((torch.stack(edges).mean(), tail))


def loss_one(out, frames, ref, coef, extra, kind="glossy"):
    base = metrics(out, frames, ref) @ coef
    if kind == "original_loss":
        return base
    spec, valid = submetrics(out, frames, ref)
    loss = base + (spec @ extra) * (valid.float().mean() / 0.03).clamp_max(1)
    if kind == "edge_flash":
        edge, flash = edge_flash_terms(out, frames, ref)
        loss = loss + 0.35 * edge + 0.22 * flash
    return loss


def update(model, optimizer, frames, ref, coef, extra, amp, kind="glossy"):
    optimizer.zero_grad(set_to_none=True)
    # Flatten independent clips and noise views for the convolution only. Each element
    # has its own recurrent state. Reference scales, warps and paired losses stay per clip.
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        out = denoise(model, frames.flatten(0, 1)).unflatten(0, frames.shape[:2])
    if len(frames) == 1:
        loss = loss_one(out[0], frames[0], ref[0], coef, extra, kind)
    else:
        loss = torch.vmap(loss_one, in_dims=(0, 0, 0, None, None, None))(
            out, frames, ref, coef, extra, kind
        ).mean()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
    optimizer.step()


def training_coefficients():
    return (
        torch.tensor(
            [1, 0.32, 0.23, 0.35, 0.32, 0.55, 0.55, 0.55, 0.10, 0.38, 0], device="cuda"
        ),
        torch.tensor([0.45, 0.75, 0.65, 0.25], device="cuda"),
    )


def monitor_gpu():
    samples = tempfile.TemporaryFile(mode="w+")  # noqa: SIM115 - closed by finish_monitor
    proc = subprocess.Popen(
        [
            "nvidia-smi",
            "--query-gpu=utilization.gpu,power.draw",
            "--format=csv,noheader,nounits",
            "-lms",
            "500",
        ],
        stdout=samples,
        text=True,
    )
    return proc, samples


def finish_monitor(monitor):
    proc, samples = monitor
    proc.terminate()
    proc.wait()
    samples.seek(0)
    stdout = samples.read()
    samples.close()
    values = [
        tuple(float(x) for x in line.split(","))
        for line in stdout.splitlines()
        if "," in line
    ]
    return np.mean(values[1:] or values, axis=0).tolist() if values else [None, None]


def qualify(split):
    # Real cropped inputs with the largest training unroll bound activation memory.
    rng = np.random.default_rng(SEED)
    seq = load_fields(Path("data/train_rtx3090") / (split["train"][0] + ".npz"))
    clips = [(crop_window(seq, rng, length=24), i + SEED) for i in range(8)]
    large, ref = pack(clips)
    del clips, seq
    coef, extra = training_coefficients()
    rows = []
    for batch, amp in ((1, False), (1, True), (2, True), (4, True), (8, True)):
        ok = True
        group = []
        for t, h in ((16, 128), (24, 160)):
            try:
                f = large[:batch, :, :t, :, :h, :h].contiguous()
                r = ref[:batch, :t, :, :h, :h].contiguous()
                m = start_model("reflection_detail")
                opt = torch.optim.AdamW(m.parameters(), lr=0.00055)
                for _ in range(2):
                    update(m, opt, f, r, coef, extra, amp)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                proc = monitor_gpu()
                try:
                    start = time.perf_counter()
                    for _ in range(8):
                        update(m, opt, f, r, coef, extra, amp)
                    torch.cuda.synchronize()
                    elapsed = time.perf_counter() - start
                finally:
                    util, power = finish_monitor(proc)
                peak = torch.cuda.max_memory_reserved() / 2**30
                group.append(
                    {
                        "batch": batch,
                        "bf16": amp,
                        "frames": t,
                        "side": h,
                        "clips_s": 8 * batch / elapsed,
                        "gpu_pct": util,
                        "watts": power,
                        "reserved_gib": peak,
                    }
                )
                if peak > 20.5:
                    ok = False
            except torch.OutOfMemoryError:
                ok = False
            finally:
                m = opt = f = r = None
                gc.collect()
                torch.cuda.empty_cache()
            if not ok:
                break
        rows.extend(group)
        if ok and len(group) == 2:
            # Equal mean step times for cached and full-archive batches; use the
            # 24-frame measurement conservatively for all fresh windows.
            score = 2 / sum(1 / r["clips_s"] for r in group)
            for row in group:
                row["rate_score"] = score
        print("batch probe", batch, amp, group, flush=True)
        if not ok and amp:
            break
    qualified = [r for r in rows if "rate_score" in r]
    winner = max(qualified, key=lambda r: r["rate_score"])
    result = {"trials": rows, "batch": winner["batch"], "bf16": winner["bf16"]}
    (RUN / "reflection_batches.json").write_text(json.dumps(result, indent=2))
    return result


def train(steps, split, config, loss_study=False, resident=None):
    torch.manual_seed(SEED)
    batch = config["batch"]
    amp = config["bf16"]
    models = {k: start_model(k) for k in SETUPS}
    if loss_study:
        models = dict(
            zip(("original_loss", "edge_flash"), models.values(), strict=True)
        )
    opts = {
        k: torch.optim.AdamW(m.parameters(), lr=0.00055, weight_decay=0.0001)
        for k, m in models.items()
    }
    coef, extra = training_coefficients()
    source = batches(split, steps, batch, resident)
    torch.cuda.reset_peak_memory_stats()
    proc = monitor_gpu()
    started = time.perf_counter()
    try:
        with ThreadPoolExecutor(1) as pool:
            pending = pool.submit(next, source)
            for step in range(1, steps + 1):
                raw = pending.result()
                if step < steps:
                    pending = pool.submit(next, source)
                frames, ref = pack(raw)
                del raw
                if step == 1:
                    with torch.no_grad():
                        a, b = (denoise(m, frames[0]) for m in models.values())
                        torch.testing.assert_close(a, b, rtol=3e-4, atol=2e-5)
                for k, m in models.items():
                    o = opts[k]
                    o.param_groups[0]["lr"] = 0.00055 * (
                        0.2 + 0.8 * (1 + math.cos(math.pi * (step - 1) / steps)) / 2
                    )
                    update(
                        m,
                        o,
                        frames,
                        ref,
                        coef,
                        extra,
                        amp,
                        k if loss_study else "glossy",
                    )
                if step % 66 == 0 or step == steps:
                    for k, m in models.items():
                        snapshot(m, RUN / f"reflection_{k}.pt", step)
                    print(
                        "trained reflection candidates",
                        step,
                        "independent clips/model",
                        step * batch,
                        flush=True,
                    )
    finally:
        util, power = finish_monitor(proc)
        source.close()
    elapsed = time.perf_counter() - started
    record = {
        "steps": steps,
        "batch": batch,
        "bf16": amp,
        "clips_per_model": steps * batch,
        "elapsed_s": elapsed,
        "model_clips_s": 2 * steps * batch / elapsed,
        "gpu_pct": util,
        "watts": power,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
    }
    name = (
        "loss_training_stats.json" if loss_study else "reflection_training_stats.json"
    )
    (RUN / name).write_text(json.dumps(record, indent=2))
    print("training stats", record, flush=True)


@torch.inference_mode()
def measure(split, loss_study=False, resident=None):
    setups = (*SETUPS, "original_loss", "edge_flash") if loss_study else SETUPS
    candidates = {"parent": PARENT, **{k: RUN / f"reflection_{k}.pt" for k in setups}}
    rows = []
    all_scores = {}
    global_terms = {}
    for k, path in candidates.items():
        m = load_model(path, half=True)
        for spp in (1, 4):
            edge_flash = []
            for name in split["validation"]:
                f, r = (
                    resident.validation_pair(name, spp)
                    if resident
                    else load_pair(ROOT / "validation" / f"{name}_1.npz", spp)
                )
                out = denoise(m, f)
                vals, mask = submetrics(out, f, r)
                if loss_study:
                    edge_flash.append(edge_flash_terms(out, f, r).tolist())
                coverage = mask.float().mean().item()
                if coverage >= 0.01:
                    rows.append(
                        {
                            "model": k,
                            "spp": spp,
                            "sequence": name,
                            "coverage": coverage,
                            **dict(zip(NAMES, vals.tolist())),
                        }
                    )
            if loss_study:
                global_terms[k, spp] = np.mean(edge_flash, axis=0).tolist()
        if k == "parent":
            all_scores[k] = json.loads(
                (RUN / "extended_tile3wide_2112.json").read_text()
            )
        elif loss_study and k in SETUPS:
            with (RUN / f"reflection_validation_{k}.csv").open() as file:
                old = list(csv.DictReader(file))
            all_scores[k] = {
                str(s): {
                    "hdr_flip": np.mean(
                        [float(r["hdr_flip"]) for r in old if int(r["spp"]) == s]
                    )
                }
                for s in (1, 4)
            }
        else:
            all_scores[k] = validate(
                m,
                split,
                "reflection_validation_" + k,
                validation_reader=resident.validation_pair if resident else None,
            )
    prefix = "loss" if loss_study else "reflection"
    with (RUN / (prefix + "_regions.csv")).open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for k in candidates:
        summary[k] = {}
        for spp in (1, 4):
            group = [r for r in rows if r["model"] == k and r["spp"] == spp]
            summary[k][str(spp)] = {
                n: float(np.mean([r[n] for r in group])) for n in NAMES
            }
            summary[k][str(spp)].update(
                scenes=len(group), hdr_flip=all_scores[k][str(spp)]["hdr_flip"]
            )
            if loss_study:
                summary[k][str(spp)].update(
                    zip(("edge", "flash"), global_terms[k, spp], strict=True)
                )
    eligible = []
    weights = {"gradient": 0.35, "flicker": 0.30, "color": 0.20, "hdr_flip": 0.15}
    if loss_study:
        weights = {
            "gradient": 0.25,
            "flicker": 0.20,
            "color": 0.10,
            "hdr_flip": 0.20,
            "edge": 0.10,
            "flash": 0.15,
        }
    for k in setups:
        ratios = {
            n: np.array(
                [summary[k][s][n] / summary["parent"][s][n] for s in ("1", "4")]
            )
            for n in weights
        }
        score = float(sum(w * ratios[n].mean() for n, w in weights.items()))
        ok = bool(
            ratios["gradient"].mean() < 1
            and ratios["flicker"].mean() < 1
            and max(ratios["hdr_flip"]) <= 1.02
            and (not loss_study or ratios["flash"].mean() <= 1.02)
            and score < 1
        )
        summary[k].update(score=score, eligible=ok)
        if ok:
            eligible.append((score, k))
    summary["ranking"] = [k for _, k in sorted(eligible)]
    (RUN / (prefix + "_validation.json")).write_text(json.dumps(summary, indent=2))
    print("reflection validation", json.dumps(summary), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=528)
    p.add_argument("--measure-only", action="store_true")
    p.add_argument("--loss-study", action="store_true")
    p.add_argument("--resident", action=argparse.BooleanOptionalAction, default=None)
    args = p.parse_args()
    torch.set_num_threads(3)
    split = json.loads(SPLIT.read_text())
    assert (
        len(split["train"]) == 264
        and len(split["validation"]) == 22
        and not set(split["train"]).intersection(split["validation"])
    )
    use_ram = args.loss_study if args.resident is None else args.resident
    corpus = ResidentCorpus(split) if use_ram else None
    if not args.measure_only:
        config = (
            json.loads((RUN / "reflection_batches.json").read_text())
            if args.loss_study
            else qualify(split)
        )
        train(args.steps, split, config, args.loss_study, corpus)
    measure(split, args.loss_study, corpus)
