"""Compare the release, fast02 and a frozen candidate on untouched test sequences."""

import argparse
import csv
from pathlib import Path

import flip_evaluator
import numpy as np
import torch

from src.metrics.evaluator import (
    SequenceEvaluator,
    auto_exposure_for_reference,
    hdr_to_srgb,
)
from temporal_denoiser.inference import Stage4Denoiser
from temporal_denoiser.model.temporal_filter import frame_scale, reprojection, warp
from temporal_denoiser.scripts.benchmark_precision import GUIDES, predict
from temporal_denoiser.scripts.train_fast_detail import EXTRA, PARENT, detail_metrics


def artifact_errors(error, ref_log, instance):
    """Measure errors across true object boundaries and flashes in quiet regions."""
    total = error.new_zeros(())
    count = error.new_zeros(())
    for axis in (-2, -1):
        boundary = instance.diff(dim=axis) != 0
        total += (error.diff(dim=axis).abs().mean(1) * boundary).sum()
        count += boundary.sum()
    delta = ref_log.mean(1).diff(dim=0).abs()
    quiet = (delta[1:] < 0.1) & (delta[:-1] < 0.1)
    spikes = (-0.5 * error.mean(1).diff(n=2, dim=0)).clamp_min(0)
    flat = (spikes * quiet).flatten(1)
    tail = flat.topk(max(1, flat.shape[1] // 1000), dim=1, sorted=False).values.mean()
    return (total / count.clamp_min(1)).item(), tail.item()


def stream_to_host(model, frames):
    output = frames.new_empty((len(frames), 3, *frames.shape[-2:]))
    state = model.initial_state(frames[:1].cuda())
    finite = torch.tensor(True, device="cuda")
    for t, frame in enumerate(frames.split(1)):
        rgb, state = model(frame.cuda(), state)
        finite &= state.isfinite().all()
        output[t].copy_(rgb[0])
    if not (finite and output.isfinite().all()):
        raise FloatingPointError("Non-finite sequence or recurrent state")
    return output


def previews(path, scene, spp, outputs, exposure):
    import imageio_ffmpeg
    from PIL import Image, ImageDraw, ImageFont

    path.mkdir(exist_ok=True, parents=True)
    dest = path / f"{scene}_{spp}spp.mp4"
    if dest.exists():
        raise FileExistsError(dest)
    h, w = outputs["Reference"].shape[-3:-1]
    strip = Image.new("RGB", (len(outputs) * w, 32), "#17202a")
    font = ImageFont.load_default(size=17)
    for i, name in enumerate(outputs):
        ImageDraw.Draw(strip).text(
            (i * w + 10, 5),
            f"{name}   |   {spp} spp"
            if name != "Reference"
            else "Reference   |   1024 spp",
            font=font,
            fill="white",
        )
    writer = imageio_ffmpeg.write_frames(
        str(dest),
        (len(outputs) * w, h + 32),
        fps=24,
        codec="libx264",
        quality=9,
        macro_block_size=1,
        output_params=["-threads", "4", "-preset", "fast"],
    )
    writer.send(None)
    try:
        for t in range(len(outputs["Reference"])):
            panels = [
                np.rint(hdr_to_srgb(v[t], exposure) * 255).astype("u1")
                for v in outputs.values()
            ]
            writer.send(
                np.concatenate(
                    (np.asarray(strip), np.concatenate(panels, axis=1))
                ).tobytes()
            )
    finally:
        writer.close()
    if scene == "05_high_freq_textures_thin_geo":
        # Choose the crop from the reference alone, identically for both budgets.
        t, size = 60, 128
        ref = hdr_to_srgb(outputs["Reference"][t], exposure)
        regions = []
        for y in range(32, h - size, 32):
            for x in range(32, w - size, 32):
                crop = ref[y : y + size, x : x + size]
                score = (
                    np.abs(np.diff(crop, axis=0)).mean()
                    + np.abs(np.diff(crop, axis=1)).mean()
                )
                regions.append((score, y, x))
        _, y, x = max(regions)
        tile = 2 * size
        image = Image.new("RGB", (len(outputs) * tile, tile + 62), "#17202a")
        pen = ImageDraw.Draw(image)
        pen.text(
            (9, 3),
            f"Thin geometry   |   {spp} spp   |   Frame {t}   |   2x pixel view   |   ({x}, {y})",
            font=font,
            fill="white",
        )
        for i, (name, frames) in enumerate(outputs.items()):
            pixels = np.rint(
                255 * hdr_to_srgb(frames[t, y : y + size, x : x + size], exposure)
            ).astype("u1")
            panel = Image.fromarray(pixels).resize(
                (tile, tile), Image.Resampling.NEAREST
            )
            image.paste(panel, (i * tile, 62))
            pen.text((i * tile + 9, 33), name, font=font, fill="white")
        image.save(dest.with_suffix(".png"))


@torch.inference_mode()
def evaluate(args):
    models = {"Fast02": Stage4Denoiser(PARENT, "cuda").model}
    for path in [args.weights, *(args.alternate or [])]:
        candidate = Stage4Denoiser(path, "cuda")
        if candidate.name in models:
            raise ValueError(f"Duplicate model name {candidate.name}")
        models[candidate.name] = candidate.model
    models["DaND"] = Stage4Denoiser(
        "temporal_denoiser/runs/precision01/fp16.pt", "cuda"
    ).model
    for label, path in args.engine or []:
        from temporal_denoiser.scripts.tensorrt_stage4 import TensorRTFrame

        if label in models:
            raise ValueError(f"Duplicate model name {label}")
        models[label] = TensorRTFrame(path)
    if args.only:
        missing = set(args.only) - models.keys()
        if missing:
            raise ValueError(f"Unknown models: {sorted(missing)}")
        models = {name: models[name] for name in args.only}
    torch.set_num_threads(2)
    device = "cpu" if args.host_diagnostics else "cuda"

    def device_image(array):
        if array.ndim == 3:
            array = array[..., None]
        return torch.as_tensor(array, dtype=torch.float32, device=device).permute(
            0, 3, 1, 2
        )

    official = SequenceEvaluator(fvvdp_device="cuda", fps=24) if args.official else None
    scenes = args.scenes or sorted(p.stem for p in Path("data/test").glob("*.npz"))
    with args.output.open("x", newline="") as stream:
        writer = None
        for scene in scenes:
            with np.load(
                Path("data/test") / f"{scene}.npz", allow_pickle=False
            ) as archive:
                guides = torch.cat([device_image(archive[k]) for k in GUIDES], dim=1)
                motion = archive["motion_vectors"] if official else None
                reference = archive["reference"].astype("f4")
                rays = archive["samples_4spp"]
                instance = torch.as_tensor(
                    archive["instance_id"].astype("i4"), device=device
                )
                disocclusion = archive["disocclusion"]
                valid = torch.as_tensor(~disocclusion[1:], device=device)[:, None]
            grid, _ = reprojection(guides[1:, -2:])
            ref = device_image(reference)
            unit = frame_scale(ref[:1])
            ref_log = (ref / unit).log1p()
            exposure = auto_exposure_for_reference(reference)
            for spp in (1, 4):
                frames = torch.cat(
                    (device_image(rays[:, :spp].mean(axis=1, dtype="f4")), guides), 1
                )
                outputs = {}
                for name, model in models.items():
                    pred = (
                        stream_to_host(model, frames)
                        if args.host_diagnostics
                        else predict(model, frames)
                    )
                    err = pred.log1p() - ref.log1p()
                    warp_error = err[1:] - warp(err[:-1], grid)
                    log_out = (pred / unit).log1p()
                    detail = detail_metrics(log_out[None], ref_log)
                    boundary, quiet = artifact_errors(
                        log_out - ref_log, ref_log, instance
                    )
                    sampled = pred[::16].permute(0, 2, 3, 1).contiguous().cpu().numpy()
                    flip = [
                        flip_evaluator.evaluate(
                            reference[16 * t] * exposure,
                            image * exposure,
                            "HDR",
                            inputsRGB=False,
                            applyMagma=False,
                            computeMeanError=True,
                        )[1]
                        for t, image in enumerate(sampled)
                    ]
                    row = {
                        "scene": scene,
                        "spp": spp,
                        "model": name,
                        "frames": len(pred),
                        "hdr_flip": np.mean(flip),
                        "log_l1": err.abs().mean().item(),
                        "tWarp_gt": (
                            (warp_error.abs() * valid).sum()
                            / (3 * valid.sum()).clamp_min(1)
                        ).item(),
                        "tFlicker": err.diff(n=2, dim=0).abs().mean().item(),
                        "object_edge": boundary,
                        "quiet_flash": quiet,
                        **dict(zip(EXTRA, detail.tolist(), strict=True)),
                    }
                    if official:
                        image = pred.permute(0, 2, 3, 1).contiguous().cpu().numpy()
                        del err, warp_error, log_out
                        torch.cuda.empty_cache()
                        # The frozen Stage 4 benchmark uses every fourth FLIP frame
                        # for 120-frame clips and the full sequence for video metrics.
                        row.update(
                            official.evaluate(
                                image,
                                reference,
                                motion,
                                disocclusion,
                                exposure=exposure,
                                flip_stride=4 if len(ref) >= 64 else 2,
                            )
                        )
                    if not np.isfinite(list(row.values())[3:]).all():
                        raise FloatingPointError(str(row))
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=row)
                        writer.writeheader()
                    writer.writerow(row)
                    stream.flush()
                    if args.previews and scene in args.preview_scenes:
                        outputs[name] = (
                            pred.permute(0, 2, 3, 1).contiguous().cpu().numpy()
                        )
                if outputs:
                    outputs["Reference"] = reference
                    previews(args.previews, scene, spp, outputs, exposure)
                print(scene, spp, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument(
        "--engine",
        nargs=2,
        action="append",
        metavar=("NAME", "PLAN"),
        help="Evaluate a compiled engine with the test frame dimensions",
    )
    parser.add_argument(
        "--host-diagnostics",
        action="store_true",
        help="Keep full-clip metric arrays in host RAM and stream frames through the GPU",
    )
    parser.add_argument(
        "--official",
        action="store_true",
        help="Also run the full original Stage 4 benchmark protocol",
    )
    parser.add_argument(
        "--only", nargs="+", help="Score only these named models when splitting a run"
    )
    parser.add_argument(
        "--alternate",
        type=Path,
        nargs="+",
        help="Additional frozen candidate architectures",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--scenes", nargs="+", help="Defaults to all active test archives"
    )
    parser.add_argument("--previews", type=Path)
    parser.add_argument(
        "--preview-scenes",
        nargs="+",
        default=[
            "05_high_freq_textures_thin_geo",
            "06_glass_caustics_fireflies",
            "13_kinetic_mirror_gallery",
        ],
    )
    evaluate(parser.parse_args())
