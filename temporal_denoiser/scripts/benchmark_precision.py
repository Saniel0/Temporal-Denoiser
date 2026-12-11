"""Time GPU-resident streaming inference or compare recurrent test sequences."""

import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from temporal_denoiser.inference import Stage4Denoiser
from temporal_denoiser.model.temporal_filter import reprojection, warp

VARIANTS = ("release", "fp16", "int8", "fp8", "int8_native")
GUIDES = ("albedo", "normal", "depth", "roughness", "motion_vectors")


def load(variant, args):
    if variant == "trt":
        from temporal_denoiser.scripts.tensorrt_stage4 import TensorRTFrame

        return TensorRTFrame(args.engine)
    native = variant == "int8_native"
    storage = {"int8_native": "int8", "fp16_optimized": "fp16"}.get(variant, variant)
    path = args.weights if variant == "release" else args.packs / f"{storage}.pt"
    if variant != "release":
        pack = torch.load(path, weights_only=True, map_location="cpu")
        parent = pack.get("source_sha256", pack.get("teacher_sha256"))
        if parent != args.source_sha256:
            raise ValueError(f"{path} came from a different release")
    return Stage4Denoiser(
        path, "cuda", native_int8=native, optimize_fp16=variant == "fp16_optimized"
    ).model


def latency(args):
    size = args.size
    if size is None and "trt" in args.variants:
        size = load("trt", args).shape[-2:]
    sizes = [size] if size else ((512, 512), (720, 1280), (1080, 1920))
    for h, w in sizes:
        torch.manual_seed(923)
        frame = torch.rand(1, h, w, 13, device="cuda").permute(0, 3, 1, 2)
        frame[:, 11:] = frame[:, 11:] * 4 - 2
        for variant in args.variants:
            model = load(variant, args)
            state = model.initial_state(frame)
            for _ in range(8):
                pred, state = model(frame, state)
            torch.cuda.synchronize()
            ticks = [torch.cuda.Event(enable_timing=True) for _ in range(41)]
            ticks[0].record()
            for tick in ticks[1:]:
                pred, state = model(frame, state)
                tick.record()
            ticks[-1].synchronize()
            if not (pred.isfinite().all() and state.isfinite().all()):
                raise FloatingPointError(f"Non-finite {variant} at {h} x {w}")
            ms = [a.elapsed_time(b) for a, b in itertools.pairwise(ticks)]
            yield {
                "variant": variant,
                "width": w,
                "height": h,
                "samples": len(ms),
                "median_ms": np.median(ms),
                "p95_ms": np.percentile(ms, 95),
            }
            del model, state, pred


def device_image(array):
    if array.ndim == 3:
        array = array[..., None]
    return torch.as_tensor(array, device="cuda", dtype=torch.float32).permute(
        0, 3, 1, 2
    )


def predict(model, frames):
    state = model.initial_state(frames[:1])
    predictions = []
    finite = torch.tensor(True, device=frames.device)
    for frame in frames.split(1):
        prediction, state = model(frame, state)
        predictions.append(prediction)
        finite &= state.isfinite().all()
    result = torch.cat(predictions)
    if not (finite and result.isfinite().all()):
        raise FloatingPointError("Non-finite recurrent output")
    return result


def quality(args):
    models = {v: load(v, args) for v in args.variants}
    yield from compare_sequences(args.scenes, models, control_name="release")


def compare_sequences(scenes, models, control_name):
    if next(iter(models)) != control_name:
        raise ValueError("The comparison control must be evaluated first")
    import flip_evaluator

    from src.metrics.evaluator import auto_exposure_for_reference

    for scene in scenes:
        with np.load(Path("data/test") / f"{scene}.npz", allow_pickle=False) as archive:
            guides = torch.cat([device_image(archive[k]) for k in GUIDES], dim=1)
            reference = archive["reference"].astype("f4")
            ref_log = device_image(reference).log1p()
            exposure = auto_exposure_for_reference(reference)
            rays = archive["samples_4spp"]
            valid = torch.as_tensor(~archive["disocclusion"][1:], device="cuda")[
                :, None
            ]
        grid, _ = reprojection(guides[1:, -2:])
        for spp in (1, 4):
            rgb = rays[:, :spp].mean(axis=1, dtype="f4")
            frames = torch.cat((device_image(rgb), guides), dim=1)
            for variant, model in models.items():
                pred = predict(model, frames)
                log = pred.log1p()
                if variant == control_name:
                    control = log
                err = log - ref_log
                warped = err[1:] - warp(err[:-1], grid)
                warp_mae = (warped.abs() * valid).sum() / (3 * valid.sum()).clamp_min(1)
                flip = []
                for t in range(0, len(pred), 16):
                    image = pred[t].permute(1, 2, 0).contiguous().cpu().numpy()
                    _, score, _ = flip_evaluator.evaluate(
                        reference[t] * exposure,
                        image * exposure,
                        "HDR",
                        inputsRGB=False,
                        applyMagma=False,
                        computeMeanError=True,
                    )
                    flip.append(float(score))
                yield {
                    "scene": scene,
                    "spp": spp,
                    "variant": variant,
                    "frames": len(pred),
                    "log_l1": err.abs().mean().item(),
                    "hdr_flip": np.mean(flip),
                    "tWarp_gt": warp_mae.item(),
                    "tFlicker": err.diff(n=2, dim=0).abs().mean().item(),
                    "log_mae_to_release": (control - log).abs().mean().item(),
                }


def validation(args):
    from temporal_denoiser.scripts.prepare_paired_clips import ROOT, SPLIT
    from temporal_denoiser.scripts.train_full_temporal import NAMES, metrics
    from temporal_denoiser.scripts.train_paired_temporal import load_pair

    models = {v: load(v, args) for v in args.variants}
    for seed in json.loads(SPLIT.read_text())["validation"]:
        for spp in (1, 4):
            frames, reference = load_pair(ROOT / "validation" / f"{seed}_1.npz", spp)
            for name, model in models.items():
                # Both disjoint ray draws carry their own recurrent states.
                output = torch.stack([predict(model, stream) for stream in frames])
                values = metrics(output, frames, reference, evaluate=True)
                yield {
                    "seed": seed,
                    "spp": spp,
                    "variant": name,
                    **dict(zip(NAMES, values.tolist(), strict=True)),
                }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    checks = {"latency": latency, "quality": quality, "validation": validation}
    parser.add_argument("mode", choices=checks)
    parser.add_argument(
        "--weights", type=Path, default=Path("results/weights/temporal_finetuned.ckpt")
    )
    parser.add_argument("--packs", type=Path, required=True)
    parser.add_argument(
        "--size",
        type=int,
        nargs=2,
        metavar=("HEIGHT", "WIDTH"),
        help="Measure latency at a single render resolution",
    )
    parser.add_argument(
        "--engine", type=Path, help="Local TensorRT engine for the trt variant"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=(*VARIANTS, "int8_fit", "fp8_fit", "fp16_optimized", "trt"),
        default=VARIANTS,
    )
    parser.add_argument(
        "--scenes",
        nargs="+",
        default=[
            "03_moving_light_shadows",
            "04_glossy_specular_reflections",
            "12_volumetric_fog_godrays",
            "13_moving_hair_strands",
        ],
    )
    args = parser.parse_args()
    if "trt" in args.variants and args.engine is None:
        parser.error("The trt variant needs --engine")
    if args.mode == "quality" and args.variants[0] != "release":
        parser.error("Quality comparisons require release as the first variant")
    args.source_sha256 = hashlib.sha256(args.weights.read_bytes()).hexdigest()
    with args.output.open("x", newline="") as out:
        writer = None
        for row in checks[args.mode](args):
            if not np.isfinite(
                [v for v in row.values() if not isinstance(v, str)]
            ).all():
                raise FloatingPointError(str(row))
            if writer is None:
                writer = csv.DictWriter(out, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            out.flush()
            print(*row.values(), flush=True)


if __name__ == "__main__":
    main()
