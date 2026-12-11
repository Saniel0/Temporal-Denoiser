"""Render synchronized native-resolution model comparisons in playback and lossless formats."""

import argparse
import hashlib
import json
import math
import subprocess
from pathlib import Path

import numpy as np

SCENES = ("15_kinetic_mirror_gallery", "16_chromatic_lightwell")
HEIGHT, WIDTH, LENGTH = 1080, 1920, 120


def make_playback(ffmpeg, master, playback):
    # Panels already contain display-referred sRGB. Preserve their transfer
    # curve and explicitly convert only the matrix, range and chroma sampling.
    subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-n",
            "-threads",
            "4",
            "-i",
            str(master),
            "-vf",
            (
                "scale=iw:ih:in_range=pc:out_range=tv:out_color_matrix=bt709,format=yuv420p,setsar=1,"
                "setparams=range=limited:color_primaries=bt709:color_trc=iec61966-2-1:colorspace=bt709"
            ),
            "-c:v",
            "libx264",
            "-x264-params",
            "colorprim=bt709:transfer=iec61966-2-1:colormatrix=bt709",
            "-profile:v",
            "high",
            "-level:v",
            "5.1",
            "-crf",
            "10",
            "-maxrate",
            "90M",
            "-bufsize",
            "120M",
            "-preset",
            "fast",
            "-threads",
            "6",
            "-color_range",
            "tv",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "iec61966-2-1",
            "-movflags",
            "+faststart+write_colr",
            str(playback),
        ],
        check=True,
    )


def verify_outputs(master, playback, expected_digest, size):
    import imageio_ffmpeg

    def frames(path):
        reader = imageio_ffmpeg.read_frames(
            str(path),
            pix_fmt="rgb24",
            input_params=["-threads", "4"],
            output_params=["-threads", "2"],
        )
        meta = next(reader)
        if meta["size"] != size or meta["fps"] != 24:
            raise ValueError(f"Unexpected video dimensions or rate in {path}: {meta}")
        return reader

    digest = hashlib.sha256()
    rgb_abs_error = np.zeros(3, dtype=np.float64)
    count = 0
    for source, decoded in zip(frames(master), frames(playback), strict=True):
        digest.update(source)
        delta = np.frombuffer(decoded, "u1").astype("i2") - np.frombuffer(source, "u1")
        frame_error = np.abs(delta).reshape(-1, 3).mean(axis=0)
        if frame_error.max() > 2:
            raise ValueError(
                f"Unexpected playback color error at frame {count}: {frame_error}"
            )
        rgb_abs_error += frame_error
        count += 1
    if count != LENGTH or digest.digest() != expected_digest:
        raise ValueError(
            f"Lossless RGB master disagrees with the source frames: {master}, {count}"
        )
    return (rgb_abs_error / count).tolist()


def widescreen_scene(scene_name):
    import mitsuba as mi

    from src.rendering.scenarios import build_scenario

    scene, update, roughness, meta = build_scenario(scene_name, WIDTH, HEIGHT, LENGTH)
    # These scenes were composed on a square film. Keep its full vertical FOV
    # and expose the additional scenery on either side at widescreen aspect.
    camera = mi.traverse(scene.sensors()[0])
    square_fov = math.radians(np.asarray(camera["x_fov"]).item())
    camera["x_fov"] = math.degrees(
        2 * math.atan(WIDTH / HEIGHT * math.tan(square_fov / 2))
    )
    camera.update()
    return scene, update, roughness, meta


def render_rgb1(scene_name, frames_path):
    """Render one path per pixel at the original frame poses and first-sample seeds."""
    import mitsuba as mi

    scene, update, _, _ = widescreen_scene(scene_name)
    params = mi.traverse(scene)
    base_seed = int(scene_name[:2]) * 1000 + 42
    rgb = np.lib.format.open_memmap(
        frames_path, mode="w+", dtype="f2", shape=(LENGTH, HEIGHT, WIDTH, 3)
    )
    for t in range(LENGTH):
        update(scene, params, t)
        params.update()
        sample = np.array(
            mi.render(scene, spp=1, seed=base_seed + t * 1000), dtype="f4"
        )
        # Match the per-ray sanitization and storage in SequenceRenderer.
        np.nan_to_num(sample, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        rgb[t] = np.clip(sample, 0, 65504)
        if (t + 1) % 24 == 0:
            print(f"{scene_name}: rendered {t + 1}/{LENGTH} at 1 spp", flush=True)
    rgb.flush()


def render(scene_name, frames_path):
    from src.rendering.renderer import SequenceRenderer

    scene, update, roughness, meta = widescreen_scene(scene_name)
    renderer = SequenceRenderer(scene, WIDTH, HEIGHT, roughness_overrides=roughness)
    seq = renderer.render_sequence(
        LENGTH,
        reference_spp=1,
        base_seed=int(scene_name[:2]) * 1000 + 42,
        include_8spp=False,
        update_fn=update,
        custom_prev_pos_fn=meta.get("custom_prev_pos_fn"),
    )
    packed = np.lib.format.open_memmap(
        frames_path, mode="w+", dtype="f4", shape=(LENGTH, HEIGHT, WIDTH, 13)
    )
    for t, frame in enumerate(packed):
        frame[..., :3] = seq["samples_4spp"][t].mean(0, dtype="f4")
        frame[..., 3:6] = seq["albedo"][t]
        frame[..., 6:9] = seq["normal"][t]
        frame[..., 9] = seq["depth"][t]
        frame[..., 10] = seq["roughness"][t]
        frame[..., 11:] = seq["motion_vectors"][t]
    packed.flush()
    print(f"Prepared {LENGTH} native frames for {scene_name}", flush=True)


def encode(scene_name, frames_path, comparison="fp32_vs_fp16", rgb1_path=None):
    import imageio_ffmpeg
    import torch
    from matplotlib import get_data_path
    from PIL import Image, ImageDraw, ImageFont

    from src.metrics.evaluator import auto_exposure_for_reference, hdr_to_srgb
    from temporal_denoiser.inference import Stage4Denoiser
    from temporal_denoiser.scripts.tensorrt_stage4 import TensorRTFrame

    fast02 = comparison == "fp16_vs_fast02"
    run = "fast02" if fast02 else "fp16_speed01"
    output_dir = Path("results/videos") / run
    output_dir.mkdir(parents=True, exist_ok=True)
    spp = 1 if rgb1_path is not None else 4
    output = output_dir / f"{scene_name}_{spp}spp_fullframe_1080p_{comparison}.mp4"
    master = output.with_suffix(".mkv")
    for target in (output, master):
        if target.exists():
            raise FileExistsError(target)
    stage = output.with_suffix(".partial.mp4")
    master_stage = master.with_suffix(".partial.mkv")
    engine_path = Path("results/cache/fp16_speed01/folded-1080.plan")
    fingerprint = hashlib.sha256(engine_path.read_bytes()).hexdigest()
    if (
        fingerprint
        != "ae6235a6f39228cf1e78ca19e1576f772daa74b254f7c17e122d175a6b1bd6ba"
    ):
        raise ValueError(
            "This comparison requires the engine used for the 46.75 ms measurement"
        )
    release_fp16 = TensorRTFrame(engine_path)
    if fast02:
        student_path = Path("results/cache/fast02/fast02.plan")
        student_digest = hashlib.sha256(student_path.read_bytes()).hexdigest()
        if (
            student_digest
            != "0aa2b9f20eedee9737eac6c481db0dbcb2b42684d215120f78a54dbca3a22a90"
        ):
            raise ValueError("Unexpected fast02 engine fingerprint")
        models = [release_fp16, TensorRTFrame(student_path)]
        panel_labels = ("Release FP16", "fast02 FP16")
    else:
        models = [
            Stage4Denoiser("results/weights/temporal_finetuned.ckpt", "cuda").model,
            release_fp16,
        ]
        panel_labels = ("Release FP32", "Optimized FP16 · TensorRT")
    with np.load(
        Path("data/test") / f"{scene_name}.npz", allow_pickle=False
    ) as archive:
        exposure = auto_exposure_for_reference(archive["reference"].astype("f4"))
    frames = np.load(frames_path, mmap_mode="c", allow_pickle=False)
    if frames.shape != (LENGTH, HEIGHT, WIDTH, 13):
        raise ValueError(f"Unexpected frame pack shape {frames.shape}")
    rgb1 = None
    if rgb1_path is not None:
        rgb1 = np.load(rgb1_path, mmap_mode="c", allow_pickle=False)
        if rgb1.shape != (LENGTH, HEIGHT, WIDTH, 3) or rgb1.dtype != np.float16:
            raise ValueError(
                f"Unexpected single-sample RGB pack {rgb1.shape} {rgb1.dtype}"
            )
    header = 48
    labels = Image.new("RGB", (2 * WIDTH, header), (24, 25, 27))
    font = ImageFont.truetype(
        str(Path(get_data_path()) / "fonts/ttf/DejaVuSans.ttf"), 30
    )
    draw = ImageDraw.Draw(labels)
    for i, label in enumerate(panel_labels):
        draw.text(
            (i * WIDTH + 14, 4),
            f"{label}  |  {spp} spp",
            fill=(250, 250, 250),
            font=font,
        )
    canvas = np.empty((HEIGHT + header, WIDTH * 2, 3), dtype=np.uint8)
    canvas[:header] = np.asarray(labels)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{WIDTH * 2}x{HEIGHT + header}",
        "-r",
        "24",
        "-i",
        "-",
        "-an",
        "-vf",
        "format=bgr0,setsar=1,setparams=range=full:color_primaries=bt709:color_trc=iec61966-2-1:colorspace=gbr",
        "-c:v",
        "ffv1",
        "-level",
        "3",
        "-threads",
        "6",
        "-pix_fmt",
        "bgr0",
        "-color_range",
        "pc",
        "-colorspace",
        "rgb",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "iec61966-2-1",
        str(master_stage),
    ]
    states = [None, None]
    source_hash = hashlib.sha256()
    over_one = 0
    log_errors = []
    with torch.inference_mode(), subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        try:
            for t, pixels in enumerate(frames):
                frame = torch.from_numpy(pixels).permute(2, 0, 1)[None].cuda()
                if rgb1 is not None:
                    frame[:, :3].copy_(torch.from_numpy(rgb1[t]).permute(2, 0, 1)[None])
                predictions = []
                for i, model in enumerate(models):
                    if states[i] is None:
                        states[i] = model.initial_state(frame)
                    pred, states[i] = model(frame, states[i])
                    hdr = pred[0].permute(1, 2, 0).contiguous().cpu().numpy()
                    if not np.isfinite(hdr).all():
                        raise FloatingPointError((scene_name, t, i))
                    predictions.append(pred)
                    canvas[header:, i * WIDTH : (i + 1) * WIDTH] = np.rint(
                        255 * hdr_to_srgb(hdr, exposure)
                    ).astype("u1")
                log_errors.append(
                    (predictions[0].log1p() - predictions[1].log1p())
                    .abs()
                    .mean()
                    .item()
                )
                left, right = np.split(canvas[header:], 2, axis=1)
                diff = np.abs(left.astype("i2") - right.astype("i2")).max(axis=2)
                over_one += np.count_nonzero(diff > 1)
                source_hash.update(canvas)
                proc.stdin.write(memoryview(canvas).cast("B"))
                if (t + 1) % 24 == 0:
                    print(f"{scene_name}: encoded {t + 1}/{LENGTH}", flush=True)
        finally:
            proc.stdin.close()
        if proc.wait():
            raise RuntimeError(f"Encoder failed for {master_stage}")
    make_playback(ffmpeg, master_stage, stage)
    size = (2 * WIDTH, HEIGHT + header)
    playback_mae = verify_outputs(master_stage, stage, source_hash.digest(), size)
    master_stage.rename(master)
    stage.rename(output)
    report = {
        "scene": scene_name,
        "spp": spp,
        "frames": LENGTH,
        "size": size,
        "panel_size": [WIDTH, HEIGHT],
        "panel_labels": panel_labels,
        "fps": 24,
        "bytes": output.stat().st_size,
        "exposure": exposure,
        "engine_sha256": fingerprint,
        "lossless_master_rgb_sha256": source_hash.hexdigest(),
        "lossless_master": str(master),
        "lossless_bytes": master.stat().st_size,
        "playback_rgb_mean_absolute_error_8bit": playback_mae,
        "log_mae_to_release_fp16" if fast02 else "log_mae_to_fp32": float(
            np.mean(log_errors)
        ),
        "fraction_pixels_any_channel_diff_gt_1_of_255": over_one
        / (LENGTH * HEIGHT * WIDTH),
        "video": str(output),
    }
    if fast02:
        report["fast02_engine_sha256"] = student_digest
    suffix = "_1spp" if rgb1 is not None else ""
    manifest = (
        Path("temporal_denoiser/runs")
        / run
        / f"{scene_name}{suffix}_fullframe_video.json"
    )
    manifest.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("render", "render-rgb1", "encode"))
    parser.add_argument("scene", choices=SCENES)
    parser.add_argument("frames", type=Path)
    parser.add_argument(
        "--rgb1", type=Path, help="Single-sample RGB for this scene's native guide pack"
    )
    parser.add_argument(
        "--comparison",
        choices=("fp32_vs_fp16", "fp16_vs_fast02"),
        default="fp32_vs_fp16",
    )
    args = parser.parse_args()
    if args.action in ("render", "render-rgb1"):
        if args.frames.exists():
            raise FileExistsError(args.frames)
        if args.action == "render-rgb1":
            render_rgb1(args.scene, args.frames)
        else:
            render(args.scene, args.frames)
    else:
        encode(args.scene, args.frames, args.comparison, args.rgb1)
