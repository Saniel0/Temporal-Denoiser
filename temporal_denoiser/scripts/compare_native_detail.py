"""Compare compiled students to DaND on the repository's native 1080p timing clip."""

import argparse
import csv
import json
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from src.metrics.evaluator import hdr_to_srgb
from temporal_denoiser.runs.fp16_speed02.compare_engines import load_clip
from temporal_denoiser.scripts.benchmark_precision import predict
from temporal_denoiser.scripts.tensorrt_stage4 import TensorRTFrame


@torch.inference_mode()
def compare(compact, wide, output, preview):
    models = {
        "DaND": Path("results/cache/fp16_speed01/folded-1080.plan"),
        "Fast02": Path("results/cache/fast02/fast02.plan"),
        "DaND-native-compact": compact,
        "DaND-fast-native": wide,
    }
    frames = load_clip(None)
    screens = {}
    with output.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "model",
                "frames",
                "log_rgb_to_DaND",
                "edge_to_DaND",
                "change_to_DaND",
                "flicker_to_DaND",
            ]
        )
        for name, path in models.items():
            pred = predict(TensorRTFrame(path), frames)
            log = pred.log1p()
            if name == "DaND":
                teacher = log
            err = log - teacher
            edge = (err.diff(dim=-1).abs().mean() + err.diff(dim=-2).abs().mean()) / 2
            writer.writerow(
                [
                    name,
                    len(frames),
                    err.abs().mean().item(),
                    edge.item(),
                    err.diff(dim=0).abs().mean().item(),
                    err.diff(n=2, dim=0).abs().mean().item(),
                ]
            )
            if preview:
                screens[name] = pred.permute(0, 2, 3, 1).cpu().numpy()
    if not preview:
        return
    preview.parent.mkdir(parents=True, exist_ok=True)
    if preview.exists():
        raise FileExistsError(preview)
    exposure = json.loads(
        Path(
            "temporal_denoiser/runs/fast02/16_chromatic_lightwell_fullframe_video.json"
        ).read_text()
    )["exposure"]
    _, h, w, _ = screens["DaND"].shape
    labels = {}
    for name in models:
        strip = Image.new("RGB", (w, 40), "#17202a")
        ImageDraw.Draw(strip).text(
            (12, 4),
            f"{name}   |   Native 1080p   |   4 spp",
            font=ImageFont.load_default(size=24),
            fill="white",
        )
        labels[name] = np.asarray(strip)
    writer = imageio_ffmpeg.write_frames(
        str(preview),
        (2 * w, 2 * (h + 40)),
        fps=24,
        codec="libx264",
        quality=9,
        macro_block_size=1,
        output_params=["-threads", "4", "-preset", "fast"],
    )
    writer.send(None)
    try:
        for t in range(len(frames)):
            tiles = []
            for name in models:
                pixels = np.rint(255 * hdr_to_srgb(screens[name][t], exposure)).astype(
                    "u1"
                )
                tiles.append(np.concatenate((labels[name], pixels)))
            writer.send(
                np.concatenate(
                    (np.concatenate(tiles[:2], 1), np.concatenate(tiles[2:], 1))
                ).tobytes()
            )
    finally:
        writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compact", type=Path, required=True)
    parser.add_argument("--wide", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preview", type=Path)
    args = parser.parse_args()
    compare(args.compact, args.wide, args.output, args.preview)
