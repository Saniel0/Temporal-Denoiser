"""Short still sequence at a reflection selected by the reference trail mask."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from rill.controls import checked_cache
from rill.evaluate import predict
from rill.model import load
from src.metrics.evaluator import auto_exposure_for_reference, hdr_to_srgb

FRAMES = range(16, 29, 2)
SIDE = 128
X, Y = 272 - SIDE // 2, 224 - SIDE // 2
LEFT, TOP = 100, 24


def build(seq, weights, frames=FRAMES, x=X, y0=Y, side=SIDE):
    # Exposure from the entire clean clip matches the standard preview videos.
    exposure = auto_exposure_for_reference(seq["reference"].astype("f4"))
    seq = {key: value[: frames[-1] + 1] for key, value in seq.items()}
    controls = ("reference", "RR", "ReLAX")
    w, h = LEFT + side * len(frames), TOP + side * (len(weights) + len(controls))
    canvas = Image.new("RGB", (w, h), "#142029")
    title = ImageDraw.Draw(canvas)
    for i, t in enumerate(frames):
        title.text((LEFT + i * side + 6, 5), f"Frame {t}", fill="white")

    def row(j, name, values):
        y = TOP + j * side
        title.text((6, y + side // 2 - 6), name, fill="white")
        for i, t in enumerate(frames):
            crop = values[t, y0 : y0 + side, x : x + side].astype("f4")
            assert crop.shape == (side, side, 3) and np.isfinite(crop).all()
            display = np.rint(255 * hdr_to_srgb(crop, exposure)).astype("u1")
            canvas.paste(Image.fromarray(display), (LEFT + i * side, y))

    for j, key in enumerate(controls):
        row(j, key, seq[key])
    for j, path in enumerate(weights, len(controls)):
        net = load(path, "cuda", True)
        values = predict(net, seq).permute(0, 2, 3, 1).cpu().numpy()
        row(j, path.stem, values)
    return canvas


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("weights", type=Path, nargs="+")
    p.add_argument(
        "--alley",
        action="store_true",
        help="Follow lighting on paving from frames 63 to 93",
    )
    p.add_argument(
        "--rings",
        action="store_true",
        help="Follow moving foreground rings on frames 73–85",
    )
    args = p.parse_args()
    with checked_cache(
        next(args.cache.glob("15_*.npz" if args.alley else "13_*.npz"))
    ) as a:
        seq = {key: a[key] for key in a.files}
    if args.alley:
        image = build(seq, args.weights, range(63, 94, 2), 149, 320, 192)
    elif args.rings:
        image = build(seq, args.weights, range(73, 86), 128, 124, 192)
    else:
        image = build(seq, args.weights)
    image.save(args.output)
