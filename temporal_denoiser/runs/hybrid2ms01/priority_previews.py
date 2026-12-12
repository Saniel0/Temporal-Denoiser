"""Make paired detail crops and four-panel playback copies for test scenes 13 and 14."""

import argparse
import subprocess
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def detailed_crop(image, size):
    image = image.astype("f4")
    options = []
    for y in range(32, image.shape[0] - size, 32):
        for x in range(32, image.shape[1] - size, 32):
            patch = image[y : y + size, x : x + size]
            score = (
                np.abs(np.diff(patch, axis=0)).mean()
                + np.abs(np.diff(patch, axis=1)).mean()
            )
            options.append((score, y, x))
    _, y, x = max(options)
    return y, x


def noisy_crop(scene, size):
    # Identify a lit, relatively smooth region where independent input rays disagree.
    # Crop selection uses only renderer inputs and reference, shared by every model.
    with np.load(Path("data/test") / (scene + ".npz")) as f:
        ref = f["reference"][60].astype("f4")
        ab = f["samples_4spp"][60, (0, 3)].astype("f4")
    scale = max(ref.mean(), 1e-6)

    def patches(v):
        return v.reshape(64, 8, 64, 8, 3).mean((1, 3))

    clean = np.log1p(patches(ref) / scale)
    gap = abs(np.log1p(patches(ab[0]) / scale) - np.log1p(patches(ab[1]) / scale)).mean(
        -1
    )
    options = []
    for y in range(32, ref.shape[0] - size, 32):
        for x in range(32, ref.shape[1] - size, 32):
            ys, xs = slice(y // 8, (y + size) // 8), slice(x // 8, (x + size) // 8)
            a = clean[ys, xs]
            structure = abs(np.diff(a, axis=0)).mean() + abs(np.diff(a, axis=1)).mean()
            options.append((gap[ys, xs].mean() / (0.08 + structure), y, x))
    _, y, x = max(options)
    return y, x


def main(source, output, sheet_path, refined=False, sharpness=False, noise=False):
    size = 160
    output.mkdir(parents=True, exist_ok=True)
    sheet = Image.new("RGB", (4 * 224, 36 + 4 * (224 + 30)), "#182128")
    pen = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=17)
    names = ("ReLAX", "Hybrid", "DaND (full-size)", "1,024-spp reference")
    if noise:
        names = ("Sharper hybrid", "Noise-trained hybrid", *names[2:])
    elif sharpness:
        names = ("Reflection refinement", "Sharpness refinement", *names[2:])
    elif refined:
        names = ("Original hybrid", "Reflection refinement", *names[2:])
    for i, label in enumerate(names):
        pen.text((224 * i + 6, 9), label, font=font, fill="white")
    for scene, title, first_row in (
        ("13_kinetic_mirror_gallery", "Kinetic Mirror Gallery", 0),
        ("14_chromatic_lightwell", "Chromatic Lightwell", 2),
    ):
        for spp in (1, 4):
            name = f"{scene}_{spp}spp.mp4"
            original = source / name
            reader = imageio_ffmpeg.read_frames(
                str(original), input_params=["-threads", "2"]
            )
            try:
                w, h = next(reader)["size"]
                tile = 512
                if w not in (4 * tile, 5 * tile) or h != tile + 32:
                    raise ValueError(f"Unexpected source dimensions {(w, h)}")
                for _ in range(61):
                    frame = next(reader)
                frame = np.frombuffer(frame, "u1").reshape(h, w, 3)[32:]
            finally:
                reader.close()
            left = tile if (refined or sharpness or noise) and w == 5 * tile else 0
            strip = np.concatenate(
                (frame[:, left : left + 2 * tile], frame[:, -2 * tile :]), axis=1
            )
            if spp == 1:
                y, x = (
                    noisy_crop(scene, size)
                    if noise
                    else detailed_crop(strip[:, -tile:], size)
                )
            top = 36 + (first_row + int(spp == 4)) * 254
            pen.text(
                (6, top + 4),
                f"{title}    {spp} spp    Frame 60    Crop ({x}, {y})",
                font=font,
                fill="white",
            )
            for i in range(4):
                start = i * tile + x
                a = strip[y : y + size, start : start + size]
                sheet.paste(
                    Image.fromarray(a).resize((224, 224), Image.Resampling.NEAREST),
                    (i * 224, top + 30),
                )
            dest = output / name
            layout = f"[0:v]split[a][b];[a]crop=1024:{h}:{left}:0[t];[b]crop=1024:{h}:{w - 1024}:0[b2];[t][b2]vstack[out]"
            if not dest.exists():
                temp = dest.with_suffix(".partial.mp4")
                subprocess.run(
                    [
                        imageio_ffmpeg.get_ffmpeg_exe(),
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-y",
                        "-threads",
                        "2",
                        "-i",
                        str(original),
                        "-filter_complex",
                        layout,
                        "-map",
                        "[out]",
                        "-c:v",
                        "libx264",
                        "-threads",
                        "4",
                        "-preset",
                        "fast",
                        "-crf",
                        "12",
                        "-pix_fmt",
                        "yuv420p",
                        "-movflags",
                        "+faststart",
                        str(temp),
                    ],
                    check=True,
                )
                temp.replace(dest)
            count, _ = imageio_ffmpeg.count_frames_and_secs(str(dest))
            if count != 120:
                raise ValueError(f"Incomplete preview {dest}: {count} frames")
    sheet.save(sheet_path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("sheet", type=Path)
    p.add_argument("--refined", action="store_true")
    p.add_argument("--sharpness", action="store_true")
    p.add_argument("--noise", action="store_true")
    args = p.parse_args()
    main(args.source, args.output, args.sheet, args.refined, args.sharpness, args.noise)
