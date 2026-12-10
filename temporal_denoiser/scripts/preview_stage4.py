"""Encode synchronized denoiser comparisons from existing benchmark sequences."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import imageio_ffmpeg
from matplotlib import get_data_path
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from src.baselines import NPPDDenoiser, OptiXTemporalDenoiser
from src.data.dataset import albedo_guide_version, compatible_prediction_cache
from temporal_denoiser.inference import Stage4Denoiser
from src.metrics.evaluator import auto_exposure_for_reference, hdr_to_srgb


def video_label_font():
    """Use a bundled font with the accented glyphs in the method names."""
    return ImageFont.truetype(str(Path(get_data_path()) / "fonts/ttf/DejaVuSans.ttf"), size=17)


def encode(path, panels, exposure, crf=16, columns=2):
    frames, h, w, _ = panels[0][1].shape
    header = 30
    rows = (len(panels) + columns - 1) // columns
    canvas = Image.new("RGB", (columns * w, rows * (h + header)), (22, 23, 24))
    draw = ImageDraw.Draw(canvas)
    font = video_label_font()
    for i, (label, images) in enumerate(panels):
        if images.shape != panels[0][1].shape:
            raise ValueError(f"Comparison panel shape differs for {label}")
        draw.text((i % columns * w + 10, i // columns * (h + header) + 4), label, font=font)
    ffmpeg = shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe()
    temp = path.with_suffix(".partial.mp4")
    command = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{canvas.width}x{canvas.height}", "-r", "24",
        "-i", "-", "-an", "-c:v", "libx264", "-crf", str(crf), "-preset", "fast",
        "-threads", "6", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temp),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        for t in range(frames):
            for i, (_, images) in enumerate(panels):
                hdr = images[t].astype(np.float32, copy=False)
                if not np.isfinite(hdr).all():
                    raise ValueError(f"Invalid frame {t} in panel {i}")
                rgb = np.rint(255 * hdr_to_srgb(hdr, exposure)).astype(np.uint8)
                canvas.paste(Image.fromarray(rgb), (i % columns * w, i // columns * (h + header) + header))
            proc.stdin.write(canvas.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError(f"Encoder failed for {path}")
    temp.replace(path)


def patch_change_errors(images, reference):
    """Measure changes in signed log-RGB error on native 8x8 screen-space patches."""
    blocks = []
    for prediction, target in zip(images, reference, strict=True):
        error = np.log1p(prediction) - np.log1p(target.astype(np.float32))
        h, w, channels = error.shape
        blocks.append(error.reshape(h // 8, 8, w // 8, 8, channels).mean(axis=(1, 3)))
    blocks = np.stack(blocks)
    return {f"lag{k}": float(np.abs(blocks[k:] - blocks[:-k]).mean()) for k in (1, 4, 8)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--compare-to", type=Path, help="Show this frozen checkpoint on the left and --weights on the right")
    parser.add_argument("--six-way", action="store_true", help="Include reference, noisy input, both checkpoints, OptiX and NPPD")
    parser.add_argument("--output", type=Path, help="Defaults to the candidate run's previews/stepNNNNN directory")
    parser.add_argument("--scenes", nargs="+", required=True)
    parser.add_argument("--spps", type=int, choices=(1, 4), nargs="+", default=[4, 1])
    args = parser.parse_args()
    if args.six_way and args.compare_to is None:
        parser.error("--six-way requires the frozen checkpoint via --compare-to")
    step = torch.load(args.weights, map_location="cpu", weights_only=True)["step"]
    if args.output is None:
        run = args.weights.parent
        released = {
            "temporal_base.ckpt": "long01",
            "temporal_finetuned.ckpt": "full_temporal01",
        }
        if run.resolve() == Path("results/weights").resolve() and args.weights.name in released:
            run = Path("temporal_denoiser/runs") / released[args.weights.name]
        elif run.name == "preview_snapshots":
            run = run.parent
        args.output = run / "previews" / f"step{step:05d}"
        if args.six_way:
            args.output /= "six_way"
    args.output.mkdir(parents=True, exist_ok=True)
    if args.compare_to:
        if not args.six_way:
            torch.cuda.set_per_process_memory_fraction(0.13)
        parent = Stage4Denoiser(args.compare_to, "cuda")
        parent_step = torch.load(args.compare_to, map_location="cpu", weights_only=True)["step"]
    model = Stage4Denoiser(args.weights, "cuda")
    optix = None
    nppd_models = {}
    for scene in args.scenes:
        data = Path("data/test") / f"{scene}.npz"
        ref_spp = json.loads(data.with_suffix(".json").read_text())["reference_spp"]
        with np.load(data, allow_pickle=False) as archive:
            seq = {key: archive[key] for key in ("normal", "albedo", "depth", "roughness", "motion_vectors")}
            ref = archive["reference"]
            rays = archive["samples_4spp"]
            if args.compare_to:
                fixed_exposure = auto_exposure_for_reference(ref.astype(np.float32))
            for spp in args.spps:
                seq["color"] = rays[:, :spp].mean(axis=1, dtype=np.float32)
                ours = model.denoise_sequence(seq)
                if args.compare_to and not args.six_way:
                    old = parent.denoise_sequence(seq)
                    output = args.output / f"{scene}_{spp}spp.mp4"
                    encode(output, [
                        (f"Frozen baseline  |  step {parent_step:,}  |  {spp} spp", old),
                        (f"Full temporal fine-tune  |  update {step:,}  |  {spp} spp", ours),
                    ], fixed_exposure, crf=13)
                    print(json.dumps(dict(video=str(output), exposure=fixed_exposure,
                                          baseline=patch_change_errors(old, ref),
                                          candidate=patch_change_errors(ours, ref))), flush=True)
                    del old, ours
                    continue
                cache = Path("results/cache") / f"{scene}_{spp}spp.npz"
                nppd = "NPPD-Large" if spp == 4 else "NPPD-Small"
                if compatible_prediction_cache(cache, albedo_guide_version(archive)):
                    with np.load(cache, allow_pickle=False) as baseline:
                        exposure = float(baseline["exposure"][0])
                        ox = baseline["pred_OptiX_Temporal"]
                        nn = baseline["pred_" + nppd.replace("-", "_")]
                else:
                    exposure = fixed_exposure if args.six_way else auto_exposure_for_reference(ref.astype(np.float32))
                    if "position" not in seq:
                        seq["position"] = archive["position"].astype(np.float32, copy=False)
                        seq["c2w"] = archive["c2w"].astype(np.float32, copy=False)
                    seq["samples_4spp"] = rays
                    if optix is None:
                        optix = OptiXTemporalDenoiser()
                    if spp not in nppd_models:
                        variant = "large_8_spp" if spp == 4 else "small_2_spp"
                        nppd_models[spp] = NPPDDenoiser(variant=variant)
                    ox = optix.denoise_sequence(seq)
                    nn = nppd_models[spp].denoise_sequence(seq, spp=spp)
                output = args.output / f"{scene}_{spp}spp.mp4"
                if args.six_way:
                    old = parent.denoise_sequence(seq)
                    encode(output, [
                        (f"Reference  |  {ref_spp} spp", ref),
                        (f"Frozen model  |  step {parent_step:,}", old),
                        (f"New model  |  update {step:,}", ours),
                        (f"Noisy input  |  {spp} spp", seq["color"]),
                        ("OptiX-Temporal", ox), (nppd, nn),
                    ], fixed_exposure, crf=13, columns=3)
                    del old
                else:
                    encode(output, [
                        (f"Our model  |  step {step:,}  |  {spp} spp", ours),
                        (f"Reference  |  {ref_spp} spp", ref),
                        ("OptiX-Temporal", ox), (nppd, nn),
                    ], exposure)
                print(output, flush=True)
                del ours, ox, nn


if __name__ == "__main__":
    main()
