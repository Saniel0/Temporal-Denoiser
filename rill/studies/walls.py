"""Track Lantern Alley shopfronts on two independent 1-spp paths. Evaluation only."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from rill.studies import signs
from rill.studies.native_detail import dense_crop
from rill.studies.regions import blur, save
from rill.studies.rings import (
    DLSSRayReconstruction,
    NRDRelaxDenoiser,
    frame_scale,
    load,
    predict,
    tensor,
)
from src.data.dataset import load_sequence_npz
from src.metrics.evaluator import auto_exposure_for_reference, hdr_to_srgb
from temporal_denoiser.model.temporal_filter import reprojection

# Match the explicit shop construction in src/rendering/lighting_scenes.py.
FINISHES = (
    ((0.12, 0.052, 0.025), 0.38),
    ((0.22, 0.065, 0.028), 0.26),
    ((0.32, 0.27, 0.20), 0.68),
)
PERIODS = {"hold": (16, 40), "pan": (73, 86)}


def geometry(seq):
    p = seq["position"]
    x, y, z = (p[..., i] for i in range(3))
    box = (
        (abs(x) > 1.9)
        & (abs(x) < 2.43)
        & (y > 0.17)
        & (y < 2.54)
        & (z > -4.58)
        & (z < 10.73)
    )
    guides = seq["roughness"].astype("f4").copy()
    wall = np.zeros_like(box)
    # Restrict the material counterfactual to the same screened geometry.
    a = seq["albedo"].astype("f4")
    for rgb, r in FINISHES:
        mask = box & (np.abs(a - np.asarray(rgb, dtype="f4")).max(-1) < 0.001)
        guides[mask] = np.float16(r)
        wall |= mask
    cols = np.arange(x.shape[-1])[None, None, :]
    sides = {}
    for sign in (-1, 1):
        m = wall & (sign * x > 0)
        if not m.any():
            raise ValueError("Missing wall on one side")
        name = "left" if (cols * m).sum() / m.sum() < x.shape[-1] / 2 else "right"
        sides[name] = torch.from_numpy(m)
    if len(sides) != 2:
        raise ValueError("Ambiguous wall projection")
    return sides, guides


def bands(x):
    low = blur(x, 3)
    return x - low, low - blur(x, 9)


def previous(x, g, mode="bilinear"):
    return F.grid_sample(x[:, None], g, mode=mode, align_corners=False)[:, 0]


def measures(name, raw, target, views, sides):
    flow = tensor(raw["motion_vectors"], "cpu")
    ids = torch.from_numpy(raw["instance_id"].astype("f4"))
    dis = torch.as_tensor(raw["disocclusion"], dtype=torch.bool)
    for period, (a, b) in PERIODS.items():
        now = slice(a, b)
        last = slice(a - 1, b - 1)
        window = slice(a - 1, b)
        g, valid = reprojection(flow[now])
        visible = (
            valid[:, 0] & ~dis[now] & (previous(ids[last], g, "nearest") == ids[now])
        )

        def derivative(x, g=g):
            return x[1:] - previous(x[:-1], g)

        real = target[now]
        hf, mid = bands(real)
        v, w = views
        first, second = v[now], w[now]
        yh, ym = bands(0.5 * (first + second))

        def error(x, window=window, derivative=derivative):
            e = x[window] - target[window]
            return derivative(e - blur(e, 5))

        ea, eb = error(v), error(w)
        change = derivative(0.5 * (v[window] + w[window]) - target[window])
        for side, wall in sides.items():
            mask = wall[now]
            linked = mask & visible & (previous(wall[last].float(), g) > 0.5)
            if int(linked.sum()) < 1000:
                raise ValueError((side, period, "Few visible tracks"))

            def gain(x, y, mask=mask):
                return float(
                    (x[mask] * y[mask]).sum() / x[mask].square().sum().clamp_min(1e-8)
                )

            one, two = ea[linked], eb[linked]
            yield {
                "model": name,
                "period": period,
                "wall": side,
                "pixels": int(mask.sum()),
                "tracks": int(linked.sum()),
                "fine": gain(yh, hf),
                "medium": gain(ym, mid),
                "log_mae": float(
                    0.5 * ((first - real).abs() + (second - real).abs())[mask].mean()
                ),
                "jitter": float(((one.abs() + two.abs()) * 0.5).mean()),
                "random_rms": float((0.5 * (one - two).square().mean()).sqrt()),
                "shared_rms": float((one * two).mean().clamp_min(0).sqrt()),
                "change_error": float(change[linked].abs().mean()),
            }


class WallSheets:
    def __init__(self, out, models, sides, exposure, neon=False):
        self.dir = out
        self.exposure = exposure
        self.frames = range(40, 77, 3) if neon else range(*PERIODS["pan"])
        self.locations = {
            k: dense_crop(
                v[self.frames.start : self.frames.stop].float().sum(0).numpy(), 192
            )
            for k, v in sides.items()
        }
        if neon:
            self.locations = {"near": (0, 66), "middle": (288, 119), "far": (80, 131)}
        self.names = models
        self.canvas = {
            s: Image.new(
                "RGB", (100 + 192 * len(self.frames), 24 + 192 * len(models)), "#142029"
            )
            for s in sides
        }
        for canvas in self.canvas.values():
            labels = ImageDraw.Draw(canvas)
            for i, t in enumerate(self.frames):
                labels.text((106 + i * 192, 5), f"Frame {t}", fill="white")
            for j, name in enumerate(models):
                labels.text((6, 24 + j * 192 + 90), name, fill="white")

    def draw(self, name, color):
        for side, (x, y) in self.locations.items():
            for i, t in enumerate(self.frames):
                rgb = color[t, y : y + 192, x : x + 192].astype("f4")
                img = Image.fromarray(
                    np.rint(hdr_to_srgb(rgb, self.exposure) * 255).astype("u1")
                )
                self.canvas[side].paste(
                    img, (100 + i * 192, 24 + self.names.index(name) * 192)
                )

    def publish(self):
        for side, image in self.canvas.items():
            image.save(self.dir / ("wall_" + side + ".png"))
        (self.dir / "sheets.json").write_text(
            json.dumps(
                {
                    "locations": self.locations,
                    "names": self.names,
                    "frames": list(self.frames),
                    "exposure": float(self.exposure),
                },
                indent=2,
            )
            + "\n"
        )


@torch.inference_mode()
def run(args):
    dst = args.out
    dst.mkdir(exist_ok=True, parents=True)
    raw = load_sequence_npz(next(Path("data/test").glob("15_*.npz")), spp=1)
    n = 86
    exposure = auto_exposure_for_reference(raw["reference"].astype("f4"))
    seq = {
        k: (
            v[:n].copy()
            if isinstance(v, np.ndarray) and v.ndim and len(v) == 120
            else v
        )
        for k, v in raw.items()
        if k != "samples_4spp"
    }
    second = raw["samples_4spp"][:n, 1].astype("f4")
    del raw
    sides, exact = geometry(seq)
    if args.material:
        seq["roughness"] = exact
    ref = tensor(seq["reference"], "cpu")
    scale = frame_scale(ref[:1])
    target = torch.log1p(ref / scale).mean(1)
    clean = signs.cyan(ref)
    enamel = signs.masks(seq)
    del ref
    methods = {p.stem: p for p in args.weights}
    if len(methods) != len(args.weights):
        raise ValueError("Duplicate model")
    names = ["reference", "RR", "ReLAX", *methods]
    sheets = WallSheets(dst, names, sides, exposure)
    sheets.draw("reference", seq["reference"])
    neon = WallSheets(dst / "signs", names, enamel, exposure, neon=True)
    neon.dir.mkdir(exist_ok=True)
    neon.draw("reference", seq["reference"])
    lines = list(signs.measure("reference", clean, [clean, clean], enamel))
    lines.extend(
        signs.measure(
            "input",
            clean,
            [signs.cyan(tensor(x, "cpu")) for x in (seq["color"], second)],
            enamel,
        )
    )
    rows = list(measures("reference", seq, target, [target, target], sides))
    for name in names[1:]:
        if name in methods:
            net = load(methods[name], "cuda", True)
        else:
            denoiser = DLSSRayReconstruction() if name == "RR" else NRDRelaxDenoiser()
        values = []
        sign_values = []
        for i, path in enumerate((seq["color"], second)):
            clip = dict(seq, color=path)
            if name in methods:
                output = predict(net, clip).cpu()
            else:
                output = tensor(denoiser.denoise_sequence(clip), "cpu")
            if i == 0:
                sheets.draw(name, output.permute(0, 2, 3, 1).numpy())
                neon.draw(name, output.permute(0, 2, 3, 1).numpy())
            sign_values.append(signs.cyan(output))
            values.append(torch.log1p(output / scale).mean(1))
            del output
        rows.extend(measures(name, seq, target, values, sides))
        lines.extend(signs.measure(name, clean, sign_values, enamel))
        print(
            name,
            *[
                round(rows[-1][k], 4)
                for k in ("fine", "medium", "jitter", "random_rms")
            ],
            flush=True,
        )
    save(dst / "walls.csv", rows)
    sheets.publish()
    save(neon.dir / "signs.csv", lines)
    neon.publish()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("weights", type=Path, nargs="+")
    p.add_argument(
        "--material",
        action="store_true",
        help="Counterfactual only. Supply the actual wall finish roughness to all models.",
    )
    run(p.parse_args())
