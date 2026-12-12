"""Lossless stills and moving comparisons for fixed, held-out 192-pixel windows."""

import argparse
import json
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from src.metrics.evaluator import auto_exposure_for_reference, hdr_to_srgb
from temporal_denoiser.runs.hybrid2ms01.model import load_model
from temporal_denoiser.runs.hybrid2ms01.train import RUN, denoise
from temporal_denoiser.scripts.prepare_paired_clips import ROOT, SPLIT
from temporal_denoiser.scripts.train_paired_temporal import load_pair


@torch.inference_mode()
def main(args):
    chosen = json.loads(SPLIT.read_text())["validation"][::4]
    paths = [RUN / "noise_core_528.pt", *args.weights]
    labels = [
        "Previous hybrid",
        *(p.stem.removeprefix("memory_") for p in args.weights),
        "Reference",
    ]
    models = [load_model(p, half=True) for p in paths]
    side, row_height = 192, 220
    width = len(labels) * side
    font = ImageFont.load_default(size=13)
    for spp in (1, 4):
        sheet = Image.new("RGB", (width, len(chosen) * row_height), "#182128")
        args.videos.mkdir(exist_ok=True, parents=True)
        movie = imageio_ffmpeg.write_frames(
            str(args.videos / f"validation_{spp}spp.mp4"),
            (width, row_height),
            fps=24,
            codec="libx264",
            quality=9,
            macro_block_size=1,
            output_params=["-threads", "3"],
        )
        movie.send(None)
        try:
            for j, name in enumerate(chosen):
                frames, ref = load_pair(ROOT / "validation" / (name + "_1.npz"), spp)
                outputs = [denoise(m, frames[:1])[0] for m in models] + [ref]
                target = ref.permute(0, 2, 3, 1).cpu().numpy()
                exposure = auto_exposure_for_reference(target)
                arrays = [
                    np.rint(
                        255 * hdr_to_srgb(y.permute(0, 2, 3, 1).cpu().numpy(), exposure)
                    ).astype("u1")
                    for y in outputs
                ]
                for i in range(len(ref)):
                    row = Image.new("RGB", (width, row_height), "#182128")
                    draw = ImageDraw.Draw(row)
                    for c, (label, a) in enumerate(zip(labels, arrays, strict=True)):
                        draw.text((c * side + 4, 3), label, font=font, fill="white")
                        row.paste(Image.fromarray(a[i]), (c * side, 28))
                    draw.text(
                        (3, 15),
                        f"{name}, {spp} spp, frame {i}",
                        font=font,
                        fill="#d0dbe0",
                    )
                    movie.send(np.asarray(row).tobytes())
                    if i == 12:
                        sheet.paste(row, (0, j * row_height))
        finally:
            movie.close()
        sheet.save(RUN / f"{args.prefix}_{spp}spp.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path, nargs="+")
    p.add_argument(
        "--videos",
        type=Path,
        default=Path("results/videos/hybrid2ms01/memory_validation"),
    )
    p.add_argument("--prefix", default="memory_validation")
    main(p.parse_args())
