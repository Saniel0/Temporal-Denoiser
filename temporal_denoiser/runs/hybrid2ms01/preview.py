"""Reference-selected 1-spp detail crops and one full temporal comparison on the server."""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from src.metrics.evaluator import auto_exposure_for_reference, hdr_to_srgb
from temporal_denoiser.runs.hybrid2ms01.evaluate import GUIDES, cached, tensor
from temporal_denoiser.runs.hybrid2ms01.model import load_model

RUN = Path(__file__).parent
LABELS = ("Noisy 1 spp", "NRD RELAX", "Learned hybrid", "DaND-fast", "Reference")
SCENES = (
    ("03_moving_light_shadows", "Moving shadows"),
    ("05_high_freq_textures_thin_geo", "Thin geometry"),
    ("11_moving_hair_strands", "Moving hair"),
    ("13_kinetic_mirror_gallery", "Mirror gallery"),
)


@torch.inference_mode()
def main(args):
    import imageio_ffmpeg

    m = load_model(args.weights, half=True)
    crop_size = 128
    side = 192
    row_h = side + 26
    sheet = Image.new("RGB", (5 * side, 26 + len(SCENES) * row_h), "#19212b")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=16)
    for i, label in enumerate(LABELS):
        draw.text((i * side + 5, 4), label, fill="white", font=font)
    for j, (name, title) in enumerate(SCENES):
        fn = Path("data/test") / (name + ".npz")
        with np.load(fn) as f:
            rgb = f["samples_4spp"][:, 0].astype("f4")
            guides = [tensor(f[k], "cuda") for k in GUIDES]
            ref = f["reference"].astype("f4")
        raw = tensor(rgb, "cuda")
        state = m.empty_state(raw[:1])
        frames = []
        for i in range(len(ref)):
            pred, state = m(raw[i : i + 1], *(a[i : i + 1] for a in guides), state)
            frames.append(pred[0].permute(1, 2, 0).cpu().numpy())
        images = (
            rgb,
            cached(fn, "NRD-RELAX-Archive", 1),
            np.stack(frames),
            cached(fn, "DaND-fast", 1),
            ref,
        )
        exposure = auto_exposure_for_reference(ref)
        # Shared crop, selected using clean-reference gradients only.
        t = 60
        clean = hdr_to_srgb(ref[t], exposure)
        candidates = []
        for y in range(32, clean.shape[0] - crop_size, 32):
            for x in range(32, clean.shape[1] - crop_size, 32):
                tile = clean[y : y + crop_size, x : x + crop_size]
                score = (
                    np.abs(np.diff(tile, axis=0)).mean()
                    + np.abs(np.diff(tile, axis=1)).mean()
                )
                candidates.append((score, y, x))
        _, y, x = max(candidates)
        top = 26 + j * row_h
        draw.text(
            (5, top + 3),
            f"{title}   |   frame {t}   |   crop ({x}, {y})",
            fill="white",
            font=font,
        )
        for k, img in enumerate(images):
            tile = hdr_to_srgb(img[t, y : y + crop_size, x : x + crop_size], exposure)
            view = Image.fromarray(np.rint(tile * 255).astype("u1")).resize(
                (side, side), Image.Resampling.NEAREST
            )
            sheet.paste(view, (k * side, top + 26))
        if j == 0:
            video = Path("results/videos/hybrid2ms01")
            video.mkdir(parents=True, exist_ok=True)
            out = video / "03_moving_light_shadows_1spp.mp4"
            header = Image.new("RGB", (2560, 28), "#19212b")
            pen = ImageDraw.Draw(header)
            for k, label in enumerate(LABELS):
                pen.text((k * 512 + 6, 5), label, fill="white", font=font)
            writer = imageio_ffmpeg.write_frames(
                str(out),
                (2560, 540),
                fps=24,
                quality=8,
                codec="libx264",
                macro_block_size=1,
                output_params=["-threads", "4"],
            )
            writer.send(None)
            try:
                for t in range(len(ref)):
                    panels = [
                        np.rint(hdr_to_srgb(v[t], exposure) * 255).astype("u1")
                        for v in images
                    ]
                    writer.send(
                        np.concatenate(
                            (np.asarray(header), np.concatenate(panels, axis=1)), axis=0
                        ).tobytes()
                    )
            finally:
                writer.close()
    sheet.save(RUN / "details_1spp.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("weights")
    main(p.parse_args())
