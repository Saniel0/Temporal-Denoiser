"""Generate a synchronized DaND kernel control with a signed reference-error map."""

import csv
import hashlib
from pathlib import Path

import numpy as np
import torch

from temporal_denoiser.scripts.measure_routing import (
    OUT,
    Stage4Denoiser,
    auto_exposure_for_reference,
    display,
    force_spatial_prior,
    load_sequence_npz,
    mute_disagreement,
    tensor,
)


def read_scores(path):
    with path.open() as f:
        return [float(r["full_mae"]) for r in csv.DictReader(f)]


@torch.inference_mode()
def capture(scene, model, directory):
    path = next(Path("data/test").glob(f"{scene}_*.npz"))
    seq = load_sequence_npz(path, spp=1)
    with np.load(path) as a:
        exp = (
            float(a["comparison_exposure"].item())
            if "comparison_exposure" in a
            else auto_exposure_for_reference(seq["reference"])
        )
    scores = np.array(
        [
            read_scores(folder / f"{scene}_1.csv")
            for folder in [OUT, OUT / "without_kernel"]
        ]
    )
    fusion = model.model.fusion
    for t, target in enumerate(seq["reference"]):
        parts = [
            seq[k][t]
            for k in (
                "color",
                "albedo",
                "normal",
                "depth",
                "roughness",
                "motion_vectors",
            )
        ]
        x = tensor(
            np.concatenate([v[..., None] if v.ndim == 2 else v for v in parts], axis=-1)
        )
        if t == 0:
            s0, s1 = model.initial_state(x), model.initial_state(x)
        full, s0 = model(x, s0)
        with (
            fusion.register_forward_pre_hook(mute_disagreement),
            fusion.register_forward_hook(force_spatial_prior),
        ):
            off, s1 = model(x, s1)
        stack = display(torch.cat([full, off, tensor(target)]), exp)
        errors = (stack[:2] - stack[2:]).abs().mean(1)
        np.testing.assert_allclose(
            errors.mean((1, 2)).cpu().numpy(), scores[:, t], atol=0.002
        )
        diff = (errors[1] - errors[0]).cpu().numpy().astype("float16")
        rgb = stack.permute(0, 2, 3, 1).round().byte().cpu().numpy()
        np.savez(directory / f"{scene}_{t}.npz", rgb=rgb, diff=diff)
        if t % 40 == 0:
            print(scene, t, flush=True)


def render(directory, lossless=False):
    import imageio_ffmpeg as ff
    import matplotlib
    from PIL import Image, ImageDraw, ImageFont

    out = Path("results/videos/dand_diagnostics")
    out.mkdir(exist_ok=True, parents=True)
    file = out / ("kernel_control_rgb.mkv" if lossless else "kernel_control.mp4")
    fonts = Path(matplotlib.get_data_path()) / "fonts/ttf"
    title = ImageFont.truetype(str(fonts / "DejaVuSans-Bold.ttf"), 32)
    label = ImageFont.truetype(str(fonts / "DejaVuSans.ttf"), 27)
    teal = (45, 241, 206)
    orange = (255, 151, 66)
    grey = (175, 193, 211)
    base = (12, 20, 31)
    writer = ff.write_frames(
        str(file),
        (2048, 680),
        fps=24,
        codec="libx264rgb" if lossless else "libx264",
        pix_fmt_out="rgb24" if lossless else "yuv420p",
        macro_block_size=1,
        quality=None,
        output_params=[
            "-crf",
            "0" if lossless else "12",
            "-preset",
            "fast",
            "-threads",
            "4",
            *([] if lossless else ["-movflags", "+faststart"]),
        ],
    )
    writer.send(None)
    hashes = []
    previews = []
    try:
        # Fixed crops cover the moving rings and the glass arch throughout each shot.
        scenes = {
            13: ("Mirror Gallery", 140, 126),
            14: ("Chromatic Lightwell", 40, 164),
        }
        for zoom in (False, True):
            for scene, (name, x, y) in scenes.items():
                for t in range(120):
                    with np.load(directory / f"{scene}_{t}.npz") as d:
                        rgb = d["rgb"]
                        gain = d["diff"].astype("float32")
                    strength = np.minimum(np.abs(gain) / 6, 1)[..., None]
                    tint = np.where(gain[..., None] > 0, teal, orange)
                    heat = (
                        (base * (1 - strength) + tint * strength)
                        .round()
                        .astype("uint8")
                    )
                    img = Image.new("RGB", (2048, 680), base)
                    pen = ImageDraw.Draw(img)
                    pen.text((20, 11), name, font=title)
                    pen.text(
                        (2026, 16),
                        f"1 spp    /    {'2× detail' if zoom else 'Full frame'}    /    Frame {t:03}    /    24 fps",
                        font=label,
                        fill=grey,
                        anchor="ra",
                    )
                    for j, (picture, caption) in enumerate(
                        zip(
                            [*rgb, heat],
                            [
                                "DaND",
                                "Kernel disabled",
                                "Reference  ·  1,024 spp",
                                "Change in absolute error",
                            ],
                            strict=True,
                        )
                    ):
                        pic = Image.fromarray(picture)
                        if zoom:
                            pic = pic.crop((x, y, x + 256, y + 256)).resize(
                                (512, 512), Image.Resampling.NEAREST
                            )
                        img.paste(pic, (512 * j, 108))
                        pen.text((512 * j + 18, 63), caption, font=label, fill=grey)
                    pen.text((20, 632), "Kernel on", font=title)
                    pen.text((245, 635), "Closer to reference", fill=teal, font=label)
                    pen.text(
                        (576, 635), "Farther from reference", fill=orange, font=label
                    )
                    pen.text(
                        (2026, 635),
                        "Dark = little change    /    Full color at 6 RGB levels of 255",
                        fill=grey,
                        font=label,
                        anchor="ra",
                    )
                    raw = img.tobytes()
                    hashes.append(hashlib.sha256(raw).digest())
                    writer.send(raw)
                    if lossless:
                        if t == 32 and not zoom:
                            img.save(OUT / f"control_{scene}.png")
                        continue
                    if t % 2 == 0:
                        previews.append(
                            img.resize((1152, 382), Image.Resampling.LANCZOS)
                        )
                    if t == 32 and not zoom:
                        img.save(OUT / f"control_{scene}.png")
    finally:
        writer.close()
    reader = ff.read_frames(str(file))
    meta = next(reader)
    assert meta["size"] == (2048, 680) and meta["fps"] == 24
    count = 0
    for raw in reader:
        if lossless:
            assert hashlib.sha256(raw).digest() == hashes[count], count
        count += 1
    assert count == len(hashes) == 480
    if lossless:
        print(file, file.stat().st_size, "All 480 decoded RGB frames match exactly.")
        return
    print(file, file.stat().st_size, flush=True)
    preview = OUT / "kernel_preview.webp"
    previews[0].save(
        preview,
        save_all=True,
        append_images=previews[1:],
        duration=[83, 84, 83] * 80,
        quality=84,
        method=3,
        loop=0,
    )
    with Image.open(preview) as check:
        assert check.n_frames == 240
    print(preview, preview.stat().st_size)


if __name__ == "__main__":
    import sys
    import tempfile

    with tempfile.TemporaryDirectory() as work:
        directory = Path(work)
        torch.cuda.set_per_process_memory_fraction(0.18)
        model = Stage4Denoiser(
            "temporal_denoiser/runs/precision01/fp16.pt", "cuda"
        ).model
        for scene in (13, 14):
            capture(scene, model, directory)
        render(directory, lossless="--lossless" in sys.argv)
