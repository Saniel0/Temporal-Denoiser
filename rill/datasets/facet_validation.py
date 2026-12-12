"""Evaluate the extra four glass sequences only after checkpoint selection."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from rill.datasets.facets import COUNTS, LENGTH, SIZE, clips
from rill.evaluate import predict
from rill.model import load
from rill.studies.glass import glass_metrics
from rill.studies.regions import save
from src.metrics.evaluator import auto_exposure_for_reference, hdr_to_srgb


def main(args):
    dst = args.out
    dst.mkdir(parents=True, exist_ok=True)
    nets = {p.stem: load(p, "cuda", True) for p in args.weights}
    results = []
    cols = len(nets) + 2
    canvas = Image.new(
        "RGB", (cols * SIZE, (SIZE + 24) * COUNTS["validation"]), "#142029"
    )
    title = ImageDraw.Draw(canvas)
    for i, (path, meta) in enumerate(clips("validation")):
        with np.load(path) as a:
            seq = {
                k: a[k]
                for k in a.files
                if k not in ("info", "replicate", "albedo_guide_version")
            }
        exposure = auto_exposure_for_reference(seq["reference"].astype("f4"))
        for ray in (0, 4):
            seq["color"] = seq["samples_8spp"][:, ray].astype("f4")
            out = {
                k: predict(m, seq).permute(0, 2, 3, 1).cpu().numpy()
                for k, m in nets.items()
            }
            rows = glass_metrics(
                seq,
                out,
                exposure,
                material=meta["roughness"],
                windows=[(meta["mode"], 8, LENGTH)],
            )
            for row in rows:
                results.append({"clip": meta["name"], "ray": ray, **row})
            if ray == 0:
                for j, (label, frames) in enumerate(
                    [
                        ("1 spp", seq["color"]),
                        *out.items(),
                        ("1024 spp", seq["reference"]),
                    ]
                ):
                    x, y = j * SIZE, i * (SIZE + 24)
                    title.text(
                        (x + 4, y + 4), meta["mode"] + " / " + label, fill="white"
                    )
                    rgb = hdr_to_srgb(frames[23].astype("f4"), exposure)
                    canvas.paste(
                        Image.fromarray(np.rint(rgb * 255).astype("u1")), (x, y + 24)
                    )
    save(dst / "held.csv", results)
    canvas.save(dst / "held.png")
    for model in nets:
        rows = [r for r in results if r["region"] == "outline" and r["model"] == model]
        if len(rows) != 2 * COUNTS["validation"]:
            raise ValueError("Missing validation renders")
        print(
            model,
            {
                k: round(float(np.mean([r[k] for r in rows])), 5)
                for k in ("fine", "medium", "mae", "jitter", "light_error")
            },
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("weights", nargs="+", type=Path)
    main(p.parse_args())
