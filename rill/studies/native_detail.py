"""Generate full-resolution matched comparisons for the second Recall study."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from rill.evaluate import predict
from rill.model import load
from rill.studies.pavement import frame, tiles
from rill.studies.regions import blur, dilate, measure, save
from rill.studies.widescreen import SCENES, render_scene
from src.baselines.dlss_rr import DLSSRayReconstruction
from src.baselines.nrd_relax import NRDRelaxDenoiser
from src.metrics.evaluator import auto_exposure_for_reference, hdr_to_srgb
from temporal_denoiser.model.temporal_filter import reprojection


def roster(folder, weights):
    """Use a shared model list for four renders that must agree on every row."""
    path = folder / "roster.json"
    if not path.exists():
        return weights
    names = json.loads(path.read_text())
    if (
        not isinstance(names, list)
        or not weights
        or len(names) % 3
        or len(set(names)) != len(names)
        or not all(isinstance(n, str) and n.isascii() and n.isalnum() for n in names)
    ):
        raise ValueError(f"Bad native roster {path}")
    if names[: len(weights)] != [p.stem for p in weights] or any(
        p.parent != weights[0].parent for p in weights
    ):
        raise ValueError("Supplied checkpoints must match the roster in order")
    full = [weights[0].parent / (n + ".pt") for n in names]
    if not all(p.is_file() for p in full):
        raise ValueError(f"Missing native model in {path}")
    print("Native model order", names, flush=True)
    return full


def dense_crop(mask, side=384):
    # Pick a 384x384 crop on an 8-pixel grid before evaluating any network.
    total = np.pad(mask.astype("i4").cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    mass = (
        total[side:, side:]
        + total[:-side, :-side]
        - total[:-side, side:]
        - total[side:, :-side]
    )
    grid = mass[::8, ::8]
    y, x = np.unravel_index(grid.argmax(), grid.shape)
    return int(8 * x), int(8 * y)


def sheet(path, panels, xy, exposure):
    x, y = xy
    assert len(panels) % 3 == 0
    canvas = Image.new("RGB", (1152, 408 * (len(panels) // 3)), "#142029")
    title = ImageDraw.Draw(canvas)
    for i, (name, rgb) in enumerate(panels.items()):
        panel = hdr_to_srgb(rgb[y : y + 384, x : x + 384], exposure)
        assert np.isfinite(panel).all() and panel.shape == (384, 384, 3)
        u, v = i % 3 * 384, i // 3 * 408
        title.text((u + 8, v + 5), name, fill="white")
        canvas.paste(Image.fromarray(np.rint(255 * panel).astype("u1")), (u, v + 24))
    canvas.save(path)


def native_rings(seq, results, weights, exposure, dst):
    """Estimate the random part of contour jitter without a per-frame reference."""
    alternate = dict(seq, color=seq.pop("second"))
    ring = (torch.from_numpy(seq["roughness"]) - 0.24).abs() < 0.0006
    flow = torch.from_numpy(seq["motion_vectors"]).movedim(-1, 1)
    grid, valid = reprojection(flow[4:])

    def warp_prev(x):
        return F.grid_sample(x[3:-1, None], grid, align_corners=False)[:, 0]

    edge = ring[4:] & dilate(~ring[4:], 2)
    tracks = edge & (warp_prev(ring.float()) > 0.5) & valid[:, 0]
    tracks &= flow[4:].abs().amax(1) > 0.05
    assert int(tracks.sum()) > 1000
    size = 224
    x, y = dense_crop(tracks.float().sum(0).numpy(), size)
    canvas = Image.new("RGB", (100 + 8 * size, 24 + len(results) * size), "#142029")
    title = ImageDraw.Draw(canvas)
    for i in range(8):
        title.text((106 + i * size, 5), f"Frame {72 + i}", fill="white")
    table = []

    def run(name, data):
        if name == "RR":
            return DLSSRayReconstruction().denoise_sequence(data)
        if name == "ReLAX":
            return NRDRelaxDenoiser().denoise_sequence(data)
        return (
            predict(load(weights[name], "cuda", True), data)
            .permute(0, 2, 3, 1)
            .cpu()
            .numpy()
        )

    def light(v):
        return torch.log1p(torch.as_tensor(v).float() * exposure).mean(-1)

    for j, name in enumerate(results):
        first = run(name, seq)
        np.testing.assert_allclose(first[-1], results[name], rtol=2e-4, atol=2e-4)
        top = 24 + j * size
        title.text((6, top + size // 2), name, fill="white")
        for i, rgb in enumerate(first[4:]):
            crop = hdr_to_srgb(rgb[y : y + size, x : x + size], exposure)
            canvas.paste(
                Image.fromarray(np.rint(255 * crop).astype("u1")), (100 + i * size, top)
            )
        delta = light(first) - light(run(name, alternate))
        high = delta - blur(delta, 5)
        unsteady = (high[4:] - warp_prev(high))[tracks]
        table.append(
            {
                "model": name,
                "tracks": int(tracks.sum()),
                "x": x,
                "y": y,
                "seed_mae": float(delta[4:][tracks].abs().mean()),
                "random_rms": float((0.5 * unsteady.square().mean()).sqrt()),
            }
        )
    save(dst / "native_rings.csv", table)
    canvas.save(dst / "native_rings.png")


def main(args):
    dst = args.out
    args.weights = roster(dst, args.weights)
    dst.mkdir(exist_ok=True, parents=True)
    name = args.scene
    num = int(name[:2])
    chunks = 64 if num in (15, 16) else 32
    seq, (a, b) = render_scene(name, chunks, True, paired=num == 13)
    clean = (a + b) * 0.5
    scale = auto_exposure_for_reference(clean[None])
    rough = seq["roughness"][-1]
    crops = {
        f"study{num}": (
            SCENES[name] if num != 13 else dense_crop(abs(rough - 0.24) < 0.0006),
            1,
        )
    }
    if num == 16:
        xy = dense_crop(abs(rough - 0.14) < 0.0006)
        crops.update(body16=(xy, 1), dim16=(xy, 0.25))
    result = {}
    for path in args.weights:
        y = predict(load(path, "cuda", True), seq)
        result[path.stem] = y[-1].permute(1, 2, 0).cpu().numpy().copy()
        del y
    result["ReLAX"] = NRDRelaxDenoiser().denoise_sequence(seq)[-1].copy()
    result["RR"] = DLSSRayReconstruction().denoise_sequence(seq)[-1].copy()
    if num == 13:
        native_rings(seq, result, {p.stem: p for p in args.weights}, scale, dst)
    if num in (15, 16):
        save(
            dst / f"native{num}.csv",
            measure(
                num,
                rough[None],
                a[None],
                {k: v[None] for k, v in result.items()},
                scale,
                b[None],
            ),
        )
    result["reference"] = clean
    if num == 15:
        save(
            dst / "native_blue.csv",
            (frame(k, 79, tiles(v), tiles(clean)) for k, v in result.items()),
        )
    for label, (xy, gain) in crops.items():
        sheet(dst / (label + ".png"), result, xy, scale * gain)
    info = {
        "scene": name,
        "crops": crops,
        "spp": 4 * chunks,
        "exposure": float(scale),
        "models": list(result),
    }
    (dst / f"study{num}.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scene", choices=[*SCENES, "13_kinetic_mirror_gallery"])
    p.add_argument("out", type=Path)
    p.add_argument("weights", nargs="+", type=Path)
    args = p.parse_args()
    if len(args.weights) % 3:
        p.error("Supply complete rows of three models.")
    main(args)
