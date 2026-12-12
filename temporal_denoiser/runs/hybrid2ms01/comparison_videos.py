"""Render and verify the four-panel playback suite for the frozen selection."""

import csv
import hashlib
import json
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from src.metrics.evaluator import auto_exposure_for_reference, hdr_to_srgb
from temporal_denoiser.inference import Stage4Denoiser
from temporal_denoiser.runs.hybrid2ms01.evaluate import GUIDES, RUN, cached, tensor
from temporal_denoiser.runs.hybrid2ms01.model import load_model

DEST = Path("results/videos/hybrid2ms01/memory_comparison")


def titles(names, spp):
    rows = []
    for pair in (names[:2], names[2:]):
        strip = Image.new("RGB", (1024, 32), "#17202a")
        pen = ImageDraw.Draw(strip)
        for col, name in enumerate(pair):
            label = name if name.startswith("Reference") else f"{name}   |   {spp} spp"
            pen.text(
                (col * 512 + 10, 5),
                label,
                fill="white",
                font=ImageFont.load_default(size=17),
            )
        rows.append(np.asarray(strip))
    return rows


def verify(path, headers):
    reader = imageio_ffmpeg.read_frames(str(path), input_params=["-threads", "2"])
    try:
        meta = next(reader)
        if meta["size"] != (1024, 1088) or abs(meta["fps"] - 24) > 0.01:
            raise ValueError(f"Incorrect playback dimensions or rate in {path}")
        frame = np.frombuffer(next(reader), "u1").reshape(1088, 1024, 3)
        for y, expected in zip((0, 544), headers, strict=True):
            actual = frame[y : y + 32]
            text = expected.mean(-1) > 115
            if np.mean(np.abs(actual[text].astype("f4") - expected[text])) > 18:
                raise ValueError(
                    f"Playback labels differ from the selected panels in {path}"
                )
    finally:
        reader.close()
    frames, seconds = imageio_ffmpeg.count_frames_and_secs(str(path))
    if frames != 120 or abs(seconds - 5) > 0.1:
        raise ValueError(f"Incomplete 24-fps test sequence in {path}")
    return frames


@torch.inference_mode()
def render(path, scene, spp, reference, rays, guides, exposure, models, headers):
    baseline = cached(scene, "NRD-RELAX-Archive", spp)
    if (
        len(reference) != 120
        or reference.shape[1:] != (512, 512, 3)
        or baseline.shape != reference.shape
    ):
        raise ValueError(f"Unexpected comparison inputs for {scene.stem}")
    temporary = path.with_suffix(".partial.mp4")
    writer = imageio_ffmpeg.write_frames(
        str(temporary),
        (1024, 1088),
        fps=24,
        codec="libx264",
        quality=9,
        macro_block_size=1,
        output_params=["-threads", "4", "-preset", "fast"],
    )
    writer.send(None)
    hybrid, dand = models
    state_h = state_d = None
    try:
        for i in range(len(reference)):
            color = tensor(rays[i : i + 1, :spp].mean(1, dtype="f4"), "cuda")
            inputs = (color, *(tensor(g[i : i + 1], "cuda") for g in guides))
            frame = torch.cat(inputs, dim=1)
            if state_h is None:
                state_h = hybrid.empty_state(color)
                state_d = dand.initial_state(frame)
            h, state_h = hybrid(*inputs, state_h)
            d, state_d = dand(frame, state_d)
            estimates = (
                torch.cat((h, d))
                .clamp(0, 65504)
                .half()
                .permute(0, 2, 3, 1)
                .cpu()
                .numpy()
            )
            panels = [
                np.rint(255 * hdr_to_srgb(x.astype("f4"), exposure)).astype("u1")
                for x in (baseline[i], estimates[0], estimates[1], reference[i])
            ]
            writer.send(
                np.concatenate(
                    (
                        headers[0],
                        np.concatenate(panels[:2], axis=1),
                        headers[1],
                        np.concatenate(panels[2:], axis=1),
                    )
                ).tobytes()
            )
    finally:
        writer.close()
    verify(temporary, headers)
    temporary.replace(path)


def main():
    selected = json.loads((RUN / "selected_memory.json").read_text())["selected"]
    models = (
        load_model(RUN / f"memory_{selected}.pt", half=True),
        Stage4Denoiser("temporal_denoiser/runs/precision01/fp16.pt", "cuda").model,
    )
    names = ("NRD ReLAX", selected, "DaND (final FP16)", "Reference   |   1,024 spp")
    DEST.mkdir(parents=True, exist_ok=True)
    scenes = sorted(
        Path("data/test").glob("*.npz"),
        key=lambda s: (s.stem[:2] not in ("13", "14"), s.stem),
    )
    if len(scenes) != 16:
        raise RuntimeError("The suite requires all 16 test archives")
    rows = []
    for scene in scenes:
        with np.load(scene) as source:
            ref, rays = source["reference"], source["samples_4spp"]
            guides = [source[k] for k in GUIDES]
        exposure = auto_exposure_for_reference(ref.astype("f4"))
        for spp in (1, 4):
            headers = titles(names, spp)
            path = DEST / f"{scene.stem}_{spp}spp.mp4"
            if not path.is_file():
                render(path, scene, spp, ref, rays, guides, exposure, models, headers)
            frames = verify(path, headers)
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            rows.append(
                {
                    "scene": scene.stem,
                    "spp": spp,
                    "checkpoint": selected,
                    "path": str(path),
                    "frames": frames,
                    "fps": 24,
                    "width": 1024,
                    "height": 1088,
                    "sha256": digest,
                }
            )
        print("verified playback", scene.stem, flush=True)
    with (RUN / "memory_videos.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
