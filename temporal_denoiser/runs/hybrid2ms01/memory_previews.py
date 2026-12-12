"""Frame-matched ReLAX, previous hybrid, candidate and reference crops."""

import argparse
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from temporal_denoiser.runs.hybrid2ms01.priority_previews import (
    detailed_crop,
    noisy_crop,
)


def main(source, output, checkpoints):
    size, tile = 160, 512
    names = ["ReLAX", "noise_core_528", *checkpoints, "DaND", "1,024-spp reference"]
    for mode in ("detail", "noise"):
        sheet = Image.new("RGB", (len(names) * 224, 36 + 4 * 254), "#182128")
        draw = ImageDraw.Draw(sheet)
        font = ImageFont.load_default(size=17)
        for k, name in enumerate(names):
            draw.text((k * 224 + 5, 9), name, fill="white", font=font)
        for k, scene in enumerate(
            ("13_kinetic_mirror_gallery", "14_chromatic_lightwell")
        ):
            for j, spp in enumerate((1, 4)):
                path = source / f"{scene}_{spp}spp.mp4"
                if imageio_ffmpeg.count_frames_and_secs(str(path))[0] != 120:
                    raise ValueError(f"Incomplete preview {path}")
                reader = imageio_ffmpeg.read_frames(
                    str(path), input_params=["-threads", "2"]
                )
                try:
                    w, h = next(reader)["size"]
                    if (w, h) != (len(names) * tile, tile + 32):
                        raise ValueError(f"Unexpected comparison size {(w, h)}")
                    for _ in range(61):
                        frame = next(reader)
                finally:
                    reader.close()
                a = np.frombuffer(frame, "u1").reshape(h, w, 3)[32:]
                if j == 0:
                    y, x = (
                        detailed_crop(a[:, -tile:], size)
                        if mode == "detail"
                        else noisy_crop(scene, size)
                    )
                top = 36 + (2 * k + j) * 254
                title = scene[3:].replace("_", " ").title()
                draw.text(
                    (6, top + 4),
                    f"{title}    {spp} spp    Frame 60    Crop ({x}, {y})",
                    fill="white",
                    font=font,
                )
                for col in range(len(names)):
                    left = col * tile + x
                    crop = Image.fromarray(a[y : y + size, left : left + size])
                    sheet.paste(
                        crop.resize((224, 224), Image.Resampling.NEAREST),
                        (col * 224, top + 30),
                    )
        sheet.save(output / f"scenes_13_14_memory_{mode}.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("--output", type=Path, default=Path(__file__).parent)
    p.add_argument(
        "--checkpoints",
        nargs="+",
        required=True,
        help="Model names in the order shown between the parent and DaND",
    )
    args = p.parse_args()
    main(args.source, args.output, args.checkpoints)
