"""Render matched 24 fps inspection videos and full-scale stills on the server."""

import argparse
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image

from rill.controls import checked_cache
from rill.evaluate import predict
from rill.model import load
from src.metrics.evaluator import auto_exposure_for_reference, hdr_to_srgb
from temporal_denoiser.runs.hybrid2ms01.comparison_videos import titles, verify


def render(net, path, out):
    with checked_cache(path) as a:
        seq = {k: a[k] for k in a.files}
    y = predict(net, seq).permute(0, 2, 3, 1).cpu().numpy()
    exposure = auto_exposure_for_reference(seq["reference"].astype("f4"))
    heads = titles(("NRD ReLAX", "DLSS RR", "Rill", "Reference   |   1024 spp"), 1)
    filename = out / (path.stem + "_1spp.mp4")
    writer = imageio_ffmpeg.write_frames(
        str(filename),
        (1024, 1088),
        fps=24,
        codec="libx264",
        output_params=["-crf", "15", "-preset", "fast", "-threads", "6"],
        quality=None,
    )
    writer.send(None)
    try:
        for i in range(len(y)):
            panels = [
                np.rint(255 * hdr_to_srgb(x[i].astype("f4"), exposure)).astype("u1")
                for x in (seq["ReLAX"], seq["RR"], y, seq["reference"])
            ]
            frame = np.concatenate(
                (
                    heads[0],
                    np.concatenate(panels[:2], 1),
                    heads[1],
                    np.concatenate(panels[2:], 1),
                )
            )
            if i == 79:
                Image.fromarray(frame).save(filename.with_suffix(".png"))
            writer.send(frame.tobytes())
    finally:
        writer.close()
    verify(filename, heads)
    print("verified", filename, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    net = load(args.weights, "cuda", True)
    for i in (14, 15, 16, 13):
        render(net, next(args.cache.glob(f"{i:02d}_*.npz")), args.out)
