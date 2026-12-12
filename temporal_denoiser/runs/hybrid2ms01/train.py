"""Matched pilots and continuation on independent paired crops. Run from the repository root."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch

from temporal_denoiser.inference import Stage4Denoiser
from temporal_denoiser.model.temporal_filter import frame_scale
from temporal_denoiser.runs.hybrid2ms01.model import HybridFilter
from temporal_denoiser.runs.latency2ms_scout01.latency_probe import Probe, up
from temporal_denoiser.scripts.prepare_paired_clips import ROOT, SPLIT
from temporal_denoiser.scripts.train_full_temporal import (
    NAMES,
    metrics,
    orient,
    predict,
    stream_sequences,
)
from temporal_denoiser.scripts.train_paired_temporal import load_pair, make_pair

RUN = Path(__file__).parent
SEED = 261211
PASS_CHANNELS = (3, 3, 3, 1, 1, 2)
SCORE = {
    "hdr_flip": 0.40,
    "log_rgb": 0.15,
    "edge": 0.15,
    "warp": 0.15,
    "pair_change": 0.15,
}


def denoise(model, frames, fixed=False):
    state = model.empty_state(frames[:, 0])
    outputs = []
    for frame in frames.unbind(1):
        output, state = model(*frame.split(PASS_CHANNELS, 1), state)
        outputs.append(up(state[:, :3]) if fixed else output)
    return torch.stack(outputs, 1)


def snapshot(model, path, step):
    data = {"setup": model.setup, "step": step, "weights": model.state_dict()}
    temp = path.with_suffix(".partial")
    torch.save(data, temp)
    temp.replace(path)


@torch.inference_mode()
def validate(model, split, label, fixed=False, validation_reader=None):
    import flip_evaluator

    from src.metrics.evaluator import auto_exposure_for_reference

    rows = []
    for spp in (1, 4):
        for name in split["validation"]:
            if validation_reader is None:
                frames, ref = load_pair(ROOT / "validation" / f"{name}_1.npz", spp)
            else:
                frames, ref = validation_reader(name, spp)
            out = denoise(model, frames, fixed)
            v = metrics(out, frames, ref, evaluate=True)
            unit = frame_scale(ref[:1]).clamp_min(1e-8)
            logerr = (out / unit).log1p() - (ref / unit).log1p()
            flicker = logerr.diff(n=2, dim=1).abs().mean().item()
            clean = ref.permute(0, 2, 3, 1).contiguous().cpu().numpy()
            expo = auto_exposure_for_reference(clean)
            selected = out[0, ::4].permute(0, 2, 3, 1).contiguous().cpu().numpy()
            scores = [
                flip_evaluator.evaluate(
                    clean[4 * i] * expo,
                    image * expo,
                    "HDR",
                    inputsRGB=False,
                    applyMagma=False,
                    computeMeanError=True,
                )[1]
                for i, image in enumerate(selected)
            ]
            row = dict(
                spp=spp,
                sequence=name,
                hdr_flip=float(np.mean(scores)),
                flicker=flicker,
                **dict(zip(NAMES, v.tolist())),
            )
            if not np.isfinite([row[k] for k in (*NAMES, "hdr_flip", "flicker")]).all():
                raise FloatingPointError(label)
            rows.append(row)
    path = RUN / (label + ".csv")
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    means = {
        str(spp): {
            k: float(np.mean([r[k] for r in rows if r["spp"] == spp]))
            for k in (*SCORE, "flicker")
        }
        for spp in (1, 4)
    }
    print(label, json.dumps(means), flush=True)
    return means


def val_checkpoint(model, split, stage, step, best, baseline):
    model.eval()
    # Score the actual FP16 convolution weights while retaining FP32 optimizer weights.
    inference = HybridFilter(model.setup).cuda().half().eval()
    inference.load_state_dict(model.state_dict())
    label = f"{stage}_{model.setup}_{step}"
    summary = validate(inference, split, label)
    score = np.mean(
        [
            sum(w * summary[s][k] / baseline[s][k] for k, w in SCORE.items())
            for s in ("1", "4")
        ]
    )
    summary["score"] = float(score)
    (RUN / (label + ".json")).write_text(json.dumps(summary, indent=2))
    if score < best:
        snapshot(model, RUN / f"{stage}_{model.setup}_best.pt", step)
    model.train()
    return min(best, score)


def crop_window(seq, rng, *, glossy=False, length=None):
    reference = seq["reference"]
    total, h, w = reference.shape[:3]
    if length is None:
        length = 24 if rng.random() < 0.25 else 16
    first = int(rng.integers(total - length + 1))
    # Keep most windows uniform. Occasionally give a detailed training region more weight.
    candidates = 3 if rng.random() < 1 / 3 else 1
    if glossy:
        candidates = 4
    best = -1.0
    for _ in range(candidates):
        y0, x0 = int(rng.integers(h - 159)), int(rng.integers(w - 159))
        patch = reference[first + length // 2, y0 : y0 + 160, x0 : x0 + 160].astype(
            "f4"
        )
        log = np.log1p(patch / max(float(patch.mean()), 1e-6))
        contrast = (
            np.abs(np.diff(log, axis=0)).mean() + np.abs(np.diff(log, axis=1)).mean()
        )
        if glossy:
            rough = seq["roughness"][first + length // 2, y0 : y0 + 160, x0 : x0 + 160]
            depth = seq["depth"][first + length // 2, y0 : y0 + 160, x0 : x0 + 160]
            contrast *= 0.1 + ((rough <= 0.30) & (depth > 0) & (depth < 9999)).mean()
        if contrast > best:
            best, y, x = contrast, slice(y0, y0 + 160), slice(x0, x0 + 160)
    t = slice(first, first + length)
    return {
        k: (v[t, :, y, x] if k == "samples_8spp" else v[t, y, x])
        for k, v in seq.items()
    }


def training_window(seq, rng, spp, *, glossy=False):
    window = crop_window(seq, rng, glossy=glossy)
    return make_pair(
        window, min(4, spp), rng, native_qmc=spp == 4 and rng.random() < 0.5
    )


def train(args):
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED if args.stage == "pilot" else SEED + 1)
    split = json.loads(SPLIT.read_text())
    assert len(split["train"]) == 264 and len(split["validation"]) == 22
    assert not set(split["train"]).intersection(split["validation"])
    baseline_path = RUN / "fixed.json"
    if baseline_path.is_file():
        baseline = json.loads(baseline_path.read_text())
    else:
        baseline = validate(Probe(2).cuda().eval(), split, "fixed", fixed=True)
        baseline_path.write_text(json.dumps(baseline, indent=2))
    models = {}
    optimizers = {}
    for name in args.models:
        torch.manual_seed(SEED)
        m = HybridFilter(name).cuda()
        if args.start:
            d = torch.load(args.start, map_location="cpu", weights_only=True)
            assert d["setup"] == name
            m.load_state_dict(d["weights"])
        models[name] = m
        optimizers[name] = torch.optim.AdamW(
            m.parameters(), lr=args.lr, weight_decay=0.0001
        )
    torch.manual_seed(SEED + (args.stage != "pilot"))
    best = {k: float("inf") for k in models}
    coef = torch.tensor(
        [1, 0.32, 0.23, 0.35, 0.32, 0.55, 0.55, 0.55, 0.10, 0.38, 0], device="cuda"
    )
    teacher = None
    if args.teacher:
        teacher = Stage4Denoiser(
            "temporal_denoiser/runs/precision01/fp16.pt", "cuda"
        ).model.eval()
    resume_path = RUN / (args.stage + "_progress.pt")
    settings = {k: v for k, v in vars(args).items() if k != "resume"}
    start = 1
    if args.resume:
        record = torch.load(resume_path, map_location="cpu", weights_only=True)
        if record["settings"] != settings:
            raise ValueError("The continuation settings differ from the saved schedule")
        for k, m in models.items():
            m.load_state_dict(record["models"][k])
            optimizers[k].load_state_dict(record["optimizers"][k])
        rng.bit_generator.state = record["numpy"]
        torch.set_rng_state(record["torch"])
        torch.cuda.set_rng_state(record["cuda"])
        best = record["best"]
        order = record["order"]
        start = record["step"] + 1
    elif resume_path.exists():
        raise FileExistsError(
            f"Existing training stage {resume_path}. Use --resume to continue."
        )
    fresh = (
        stream_sequences(
            split["train"], SEED + 1, (start - 1) // 2 + 1, args.steps // 2
        )
        if args.fresh
        else None
    )
    for step in range(start, args.steps + 1):
        index = (step - 1) % len(split["train"])
        if index == 0:
            order = rng.permutation(split["train"])
        spp = (
            (1 if step % 2 else 4)
            if not args.fresh
            else int(rng.choice([1, 1, 1, 1, 2, 3, 4, 4, 4, 8]))
        )
        if fresh is not None and step % 2 == 0:
            _, seq = next(fresh)
            frames, ref = training_window(seq, rng, spp)
        else:
            crop = rng.integers(2)
            frames, ref = load_pair(
                ROOT / "train" / f"{order[index]}_{crop}.npz", min(spp, 4), rng
            )
        if spp == 8:
            frames = frames.mean(0, keepdim=True)
        frames, ref = orient(frames, ref, rng)
        lr = args.lr * (
            0.18 + 0.82 * (1 + math.cos(math.pi * (step - 1) / args.steps)) / 2
        )
        teacher_log = None
        if teacher is not None:
            with torch.no_grad():
                unit = frame_scale(ref[:1]).clamp_min(1e-8)
                teacher_log = (predict(teacher, frames, False).mean(0) / unit).log1p()
        for k, m in models.items():
            optimizer = optimizers[k]
            optimizer.param_groups[0]["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            out = denoise(m, frames)
            values = metrics(out, frames, ref)
            obj = values @ coef
            if teacher_log is not None:
                # The teacher supplies an auxiliary spatial and temporal estimate.
                # All original 1024-spp ground-truth terms retain their weights.
                delta = (out / unit).log1p() - teacher_log
                obj = (
                    obj
                    + 0.25 * delta.abs().mean()
                    + 0.10 * delta.diff(dim=1).abs().mean()
                )
            obj.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1, error_if_nonfinite=True)
            optimizer.step()
        if step % 132 == 0:
            print("trained", args.stage, step, flush=True)
        if step % args.interval == 0 or step == args.steps:
            for k, m in models.items():
                snapshot(m, RUN / f"{args.stage}_{k}_last.pt", step)
                best[k] = float(
                    val_checkpoint(m, split, args.stage, step, best[k], baseline)
                )
        if args.fresh and (step % 132 == 0 or step == args.steps):
            record = {
                "settings": settings,
                "step": step,
                "best": best,
                "order": list(map(str, order)),
                "numpy": rng.bit_generator.state,
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state(),
                "models": {k: m.state_dict() for k, m in models.items()},
                "optimizers": {k: o.state_dict() for k, o in optimizers.items()},
            }
            temp = resume_path.with_suffix(".partial")
            torch.save(record, temp)
            temp.replace(resume_path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="+")
    p.add_argument("--steps", type=int, default=264)
    p.add_argument("--interval", type=int, default=528)
    p.add_argument("--lr", type=float, default=0.0015)
    p.add_argument("--stage", default="pilot")
    p.add_argument("--start")
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--teacher", action="store_true")
    train(p.parse_args())
