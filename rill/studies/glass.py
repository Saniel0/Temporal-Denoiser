"""Lightwell glass boundary and clean illumination change, evaluated separately."""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from rill.controls import checked_cache
from rill.evaluate import predict
from rill.model import load
from rill.reports.trail_sheet import build
from rill.studies.regions import blur, dilate, save
from src.baselines.dlss_rr import DLSSRayReconstruction
from src.baselines.nrd_relax import NRDRelaxDenoiser
from src.metrics.evaluator import auto_exposure_for_reference
from temporal_denoiser.model.temporal_filter import reprojection


def glass_masks(roughness, material=0.105):
    glass = (roughness - material).abs() < 0.0006
    return {
        "outline": dilate(glass, 2) & dilate(~glass, 2),
        "rim": glass & dilate(~glass, 6),
        "interior": ~dilate(~glass, 9),
    }


def glass_metrics(
    seq, predictions, exposure, second=None, *, material=0.105, windows=None
):
    def light(x):
        return torch.log1p(torch.as_tensor(x).float() * exposure).mean(-1)

    def bands(x):
        return x - blur(x, 5), blur(x, 3) - blur(x, 11)

    a = light(seq["reference"])
    b = a if second is None else light(second)
    target = (a + b) * 0.5
    aa, bb = bands(a), bands(b)
    masks = glass_masks(torch.as_tensor(seq["roughness"]).float(), material)
    intervals = [("native", 0, 1)]
    if len(target) > 1:
        intervals = windows or [("hold", 16, 56), ("pan", 64, 104)]
        if any(not 1 <= lo < hi <= len(target) for _, lo, hi in intervals):
            raise ValueError("Invalid temporal window for the supplied clip")
        grid, valid = reprojection(
            torch.as_tensor(seq["motion_vectors"]).movedim(-1, 1).float()[1:]
        )

        def diff(x):
            return x[1:] - F.grid_sample(x[:-1, None], grid, align_corners=False)[:, 0]

    for model, rgb in predictions.items():
        p = light(rgb)
        err = p - target
        hi, mid = bands(p)
        if len(target) > 1:
            jitter = diff(err - blur(err, 5)).abs()
            change = diff(blur(err, 9)).abs()
        for period, lo, hi_t in intervals:
            s = slice(lo, hi_t)
            for name, all_pixels in masks.items():
                m = all_pixels[s]
                if int(m.sum()) < 100:
                    raise ValueError(f"No {name} in the glass guide")

                def transfer(pred, k, s=s, m=m):
                    u = aa[k][s][m]
                    v = bb[k][s][m]
                    return (
                        float((pred[s][m] * (u + v) * 0.5).sum() / (u * v).sum())
                        if (u * v).mean() > 1e-5
                        else None
                    )

                row = {
                    "model": model,
                    "period": period,
                    "region": name,
                    "pixels": int(m.sum()),
                    "fine": transfer(hi, 0),
                    "medium": transfer(mid, 1),
                    "bias": float(err[s][m].mean()),
                    "mae": float(err[s][m].abs().mean()),
                }
                if len(target) > 1:
                    prev = slice(lo - 1, hi_t - 1)
                    tracks = m & valid[prev, 0]
                    row.update(
                        jitter=float(jitter[prev][tracks].mean()),
                        light_error=float(change[prev][tracks].mean()),
                    )
                yield row


def native(dst, weights):
    from rill.studies.native_detail import sheet
    from rill.studies.widescreen import render_scene

    seq, (a, b) = render_scene("14_chromatic_lightwell", 32, True)
    clean = (a + b) * 0.5
    exposure = auto_exposure_for_reference(clean[None])
    glass = np.abs(seq["roughness"][-1] - 0.105) < 0.0006
    # Keep the whole crest and some background. Choose solely from the guide.
    ys, xs = np.where(glass)
    x = int(np.clip((xs.min() + xs.max()) // 2 - 192, 0, 1920 - 384))
    y = int(np.clip(ys.min() - 48, 0, 1080 - 384))
    results = {}
    for path in weights:
        results[path.stem] = (
            predict(load(path, "cuda", True), seq)[-1]
            .permute(1, 2, 0)
            .cpu()
            .numpy()
            .copy()
        )
    results["ReLAX"] = NRDRelaxDenoiser().denoise_sequence(seq)[-1].copy()
    results["RR"] = DLSSRayReconstruction().denoise_sequence(seq)[-1].copy()
    frame = {"roughness": seq["roughness"][-1:], "reference": a[None]}
    save(
        dst / "native14.csv",
        glass_metrics(
            frame, {k: v[None] for k, v in results.items()}, exposure, b[None]
        ),
    )
    results["reference"] = clean
    sheet(dst / "study14.png", results, (x, y), exposure)
    print("Glass crest, 128 spp", x, y, exposure, list(results), flush=True)


def main(args):
    dst = args.out
    dst.mkdir(exist_ok=True, parents=True)
    if args.native:
        from rill.studies.native_detail import roster

        native(dst, roster(dst, args.weights))
        return
    with checked_cache(next(args.cache.glob("14_*.npz"))) as z:
        seq = {k: z[k] for k in z.files}
    exposure = auto_exposure_for_reference(seq["reference"].astype("f4"))
    predictions = {n: seq[n] for n in ("RR", "ReLAX")}
    for p in args.weights:
        predictions[p.stem] = (
            predict(load(p, "cuda", True), seq).permute(0, 2, 3, 1).cpu().numpy()
        )
    save(dst / "glass.csv", glass_metrics(seq, predictions, exposure))
    for tag, frames in [("hold", range(19, 53, 3)), ("pan", range(73, 86))]:
        build(seq, args.weights, frames, 72, 48, 192).save(dst / (tag + ".png"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("weights", type=Path, nargs="+")
    p.add_argument("--native", action="store_true")
    args = p.parse_args()
    if args.native and len(args.weights) % 3:
        p.error("Supply complete rows of three models for the native sheet.")
    main(args)
